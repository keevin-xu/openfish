// L (chain NPU buffers), step 0: can an NPU kernel read and write a sub-range of one iGPU allocation, exported as its own
// dma-buf and imported as an XRT BO? nn_npu would then run kernels directly on tensors that live in shared memory
// (one BO per launch chunk) instead of copying them into per-op staging buffers.
//
// Kernel: artifacts/silu.elf (x, out; n bf16 values). Per case: input data at byte offset in_off of a 4-chunk uncached
// iGPU allocation, output at out_off of another; the same input copied into a whole, separately exported buffer runs as
// the reference (nn_npu's current path). Pass = sub-range output bit-identical to the reference and every output byte
// outside the written range still the 0xFF fill. Earlier cases' BOs stay alive (overlapping imports of the same pages).
//
//   /opt/rocm/bin/hipcc -x hip --offload-arch=gfx1151 -O2 -std=c++17 subrange_bo_test.cpp -lxrt_coreutil -o subrange_bo_test
//   flock -x -w 600 $HOME/.npu.lock subrange_bo_test <artifacts>/silu.elf main:silu 4194304
// (a shell without ~/npu-env.sh: ROCm). Exit 0 if every case passes.
// SUBRANGE_MODE=export (default): each range exported as its own dma-buf (hipMemGetHandleForAddressRange at p + off).
//   Result 12-25: only offset 0 works; HIP exports the whole allocation, so the kernel reads / writes its start.
// SUBRANGE_MODE=subbo: the whole allocation imported once, ranges as XRT sub-buffers xrt::bo(parent, size, offset).

#include <hip/hip_runtime.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define HIPC(x)                                                                                   \
    do {                                                                                          \
        hipError_t e_ = (x);                                                                      \
        if (e_ != hipSuccess) {                                                                   \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));     \
            exit(2);                                                                              \
        }                                                                                         \
    } while (0)

using clock_type = std::chrono::steady_clock;
static double ms_since(clock_type::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

static void *alloc_uncached(uint64_t bytes) {
    void *p = nullptr;
    HIPC(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
    return p;
}

// [p, p + bytes) of an iGPU allocation as an XRT BO (dma-buf export of just that range)
static xrt::bo import_range(xrt::device &dev, void *p, uint64_t bytes, double *ms) {
    auto t0 = clock_type::now();
    int fd = -1;
    HIPC(hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t)p, bytes, hipMemRangeHandleTypeDmaBufFd, 0));
    xrt::bo bo(dev, xrt::pid_type{getpid()}, static_cast<xrt::bo::export_handle>(fd));
    if (ms) *ms = ms_since(t0);
    return bo;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <elf> <kernel_name> <n>\n", argv[0]);
        return 2;
    }
    const uint64_t n = std::stoull(argv[3]), chunk = n * 2, total = 4 * chunk;
    xrt::device dev(0);
    xrt::elf elf(argv[1]);
    xrt::hw_context ctx(dev, elf);
    xrt::ext::kernel kernel(ctx, argv[2]);
    xrt::run run(kernel);

    // host input data for all 4 chunks
    std::vector<uint16_t> host(total / 2);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-4.f, 4.f);
    for (auto &v : host) {
        float f = dist(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = (uint16_t)(u >> 16);
    }
    uint8_t *in = (uint8_t *)alloc_uncached(total), *out = (uint8_t *)alloc_uncached(total);
    uint8_t *ref_in = (uint8_t *)alloc_uncached(chunk), *ref_out = (uint8_t *)alloc_uncached(chunk);
    HIPC(hipMemcpy(in, host.data(), total, hipMemcpyHostToDevice));
    xrt::bo ref_in_bo = import_range(dev, ref_in, chunk, nullptr), ref_out_bo = import_range(dev, ref_out, chunk, nullptr);

    struct case_t {
        uint64_t in_off, out_off;
        const char *what;
    };
    const uint64_t page = 4096;
    const case_t cases[] = {{chunk, 2 * chunk, "chunk-aligned (in chunk 1 -> out chunk 2)"},
                            {0, 0, "offset 0 (overlaps nothing above)"},
                            {chunk / 2, chunk + chunk / 2, "half-chunk offsets (overlap the first case's ranges)"},
                            {2 << 20, 3 * chunk - (2 << 20), "2 MiB-aligned offsets"},
                            {page, chunk + page, "4 KiB-aligned offsets"}};
    const char *mode_env = std::getenv("SUBRANGE_MODE");
    const bool subbo = mode_env && std::string(mode_env) == "subbo";
    printf("mode %s\n", subbo ? "subbo (XRT sub-buffers of one import)" : "export (one dma-buf per range)");
    xrt::bo in_parent, out_parent;
    if (subbo) {
        in_parent = import_range(dev, in, total, nullptr);
        out_parent = import_range(dev, out, total, nullptr);
    }
    std::vector<xrt::bo> keep;
    std::vector<uint8_t> got(total), want(chunk);
    int failed = 0;
    for (const auto &c : cases) {
        // reference: same input in a whole buffer
        HIPC(hipMemcpy(ref_in, in + c.in_off, chunk, hipMemcpyDeviceToDevice));
        HIPC(hipMemset(ref_out, 0xFF, chunk));
        HIPC(hipDeviceSynchronize());
        ref_in_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        run.set_arg(0, ref_in_bo);
        run.set_arg(1, ref_out_bo);
        run.start();
        run.wait();
        ref_out_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        HIPC(hipMemcpy(want.data(), ref_out, chunk, hipMemcpyDeviceToHost));

        // sub-ranges of the 4-chunk allocations
        HIPC(hipMemset(out, 0xFF, total));
        HIPC(hipDeviceSynchronize());
        double ms_in = 0, ms_out = 0;
        xrt::bo bi, bo;
        if (subbo) {
            auto t1 = clock_type::now();
            bi = xrt::bo(in_parent, chunk, c.in_off);
            ms_in = ms_since(t1);
            t1 = clock_type::now();
            bo = xrt::bo(out_parent, chunk, c.out_off);
            ms_out = ms_since(t1);
        } else {
            bi = import_range(dev, in + c.in_off, chunk, &ms_in);
            bo = import_range(dev, out + c.out_off, chunk, &ms_out);
        }
        bi.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        run.set_arg(0, bi);
        run.set_arg(1, bo);
        auto t0 = clock_type::now();
        run.start();
        run.wait();
        const double ms_run = ms_since(t0);
        bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        HIPC(hipMemcpy(got.data(), out, total, hipMemcpyDeviceToHost));
        keep.push_back(bi);
        keep.push_back(bo);

        uint64_t diff = 0, outside = 0, unwritten = 0;
        for (uint64_t i = 0; i < chunk; ++i) diff += got[c.out_off + i] != want[i];
        for (uint64_t i = 0; i < total; ++i) {
            if (i >= c.out_off && i < c.out_off + chunk) continue;
            outside += got[i] != 0xFF;
        }
        for (uint64_t i = 0; i + 1 < chunk; i += 2) unwritten += got[c.out_off + i] == 0xFF && got[c.out_off + i + 1] == 0xFF;
        const bool ok = diff == 0 && outside == 0 && unwritten == 0;
        failed += !ok;
        printf("%s  %-52s in_off %10lu out_off %10lu: %lu bytes differ from the reference, %lu bytes written outside, "
               "%lu values unwritten; import %.2f + %.2f ms, run %.2f ms\n",
               ok ? "PASS" : "FAIL", c.what, (unsigned long)c.in_off, (unsigned long)c.out_off, (unsigned long)diff,
               (unsigned long)outside, (unsigned long)unwritten, ms_in, ms_out, ms_run);
    }
    printf("%s (%d of %zu cases failed)\n", failed ? "FAIL" : "PASS", failed, sizeof(cases) / sizeof(cases[0]));
    return failed ? 1 : 0;
}
