// L, follow-up: what does changing a BO argument of a GEMM ELF cost? In the L1 trace (12-25) every GEMM call spends
// 2-5 ms before its first launch (fc1 4.9, fc2 2.4 ms; addrmsnorm 0.01 ms), where nn_npu only calls set_arg (weights,
// then gemm_bind_host's A / C) - suspected: re-patching the ELF's control code for each changed BO address.
//
// XRT only (host BOs, no HIP). Times, in us (median of R repeats):
//   set_same     set_arg(i, the BO it already has)
//   set_alt      set_arg(i, another BO), alternating
//   run_same     start + wait with no argument changed since the last run
//   run_after    start + wait right after set_arg(i, another BO)  (minus run_same = patch cost paid at start)
//   subbo        creating an XRT sub-buffer of a BO
//   run2         a second xrt::run of the same kernel, each with its own fixed BOs, alternating: start + wait
//
//   g++ -O2 -std=c++17 setarg_cost_test.cpp -lxrt_coreutil -o setarg_cost_test
//   flock -x -w 600 $HOME/.npu.lock setarg_cost_test <elf> <kernel_name> <arg0_bytes> <arg1_bytes> <arg2_bytes> [R]

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;
static double us(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <elf> <kernel_name> <arg0_bytes> <arg1_bytes> <arg2_bytes> [repeats]\n", argv[0]);
        return 2;
    }
    const int R = argc > 6 ? std::stoi(argv[6]) : 10;
    xrt::device dev(0);
    xrt::elf elf(argv[1]);
    xrt::hw_context ctx(dev, elf);
    xrt::ext::kernel kernel(ctx, argv[2]);
    const uint64_t bytes[3] = {std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5])};
    xrt::bo a[3], b[3];
    for (int i = 0; i < 3; ++i) {
        a[i] = xrt::ext::bo(dev, bytes[i]);
        b[i] = xrt::ext::bo(dev, bytes[i]);
        std::memset(a[i].map<uint8_t *>(), 0, bytes[i]);
        std::memset(b[i].map<uint8_t *>(), 0, bytes[i]);
        a[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        b[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    xrt::run run(kernel);
    for (int i = 0; i < 3; ++i) run.set_arg(i, a[i]);
    run.start();
    run.wait();  // first run (one-time setup) not timed

    std::vector<double> run_same;
    for (int r = 0; r < R; ++r) {
        auto t0 = clock_type::now();
        run.start();
        run.wait();
        run_same.push_back(us(t0, clock_type::now()));
    }
    printf("run_same %.1f us\n", median(run_same));
    for (int i = 0; i < 3; ++i) {
        std::vector<double> same, alt, after;
        for (int r = 0; r < R; ++r) {
            auto t0 = clock_type::now();
            run.set_arg(i, (r % 2) ? b[i] : a[i]);
            auto t1 = clock_type::now();
            run.set_arg(i, (r % 2) ? b[i] : a[i]);
            auto t2 = clock_type::now();
            run.start();
            run.wait();
            auto t3 = clock_type::now();
            alt.push_back(us(t0, t1));
            same.push_back(us(t1, t2));
            after.push_back(us(t2, t3));
        }
        run.set_arg(i, a[i]);
        printf("arg %d (%lu bytes): set_same %.1f us, set_alt %.1f us, run_after %.1f us (run_after - run_same %.1f us)\n", i,
               (unsigned long)bytes[i], median(same), median(alt), median(after), median(after) - median(run_same));
    }
    std::vector<double> sub;
    for (int r = 0; r < R; ++r) {
        auto t0 = clock_type::now();
        xrt::bo s(a[0], bytes[0] / 2, (r % 2) * 4096);
        sub.push_back(us(t0, clock_type::now()));
    }
    printf("subbo %.1f us\n", median(sub));
    // two run objects, each with fixed arguments (a / b), alternating
    xrt::run run2(kernel);
    for (int i = 0; i < 3; ++i) run2.set_arg(i, b[i]);
    run2.start();
    run2.wait();
    std::vector<double> two;
    for (int r = 0; r < R; ++r) {
        xrt::run &x = (r % 2) ? run2 : run;
        auto t0 = clock_type::now();
        x.start();
        x.wait();
        two.push_back(us(t0, clock_type::now()));
    }
    printf("run2 (two runs, fixed args, alternating) %.1f us\n", median(two));
    return 0;
}
