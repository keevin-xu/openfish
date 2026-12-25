// launch_overhead, step 1 (README.md "Suggested order"): how much of the per-launch host round trip can go, and
// does the output stay right without it? One call's worth of launches over pool-style buffers (one uncached iGPU
// allocation per tensor, imported once, an XRT sub-buffer per launch: nn_npu's L1 path, no copies).
//
// Part 1, the fused norm (addrmsnorm_n512: XY [m, 2N], W, O; 131,072 rows = 16 launches of m 8,192):
//   a   today: per launch set_arg(in, out), guard marker, hip sync, sync TO_DEVICE, start + wait2, sync FROM_DEVICE,
//       guard check (nn_npu run_rows_dev without the copies). The reference output.
//   b   per launch set_arg + start + wait2; no syncs, no guard
//   c0  one cached run per launch (arguments set once): start + wait2 each
//   c   cached runs, all started, then all waited (several in flight on one hw_context)
//   d   xrt::runlist of the cached runs: execute + wait
// b-d sync the whole input once before the call and the whole output once after it (one sync per call).
//
// Part 2 (with --gemm fc1.elf fc2.elf): fc1 (packed bfp16 out) -> fc2 (packed in), 4 + 4 launches of m 32,768
// (random activations and weights; only bit-identity between modes matters):
//   e1  today, per launch (as a), separate hw_contexts. The reference.
//   e2  cached runs, each op's launches all in flight, then the next op (separate contexts)
//   e3  one runlist per op (separate contexts)
//   e4  one hw_context holding both ELFs (add_config), one runlist of all 8 runs. Skipped if XRT refuses.
//
// Per mode: median / min ms per call over R calls, output bit-identical to the reference, unwritten (0xFFFF)
// values, and stale tails: for b-e, every launch's last 4 KiB is set to the 0xFF marker before the call and read by
// the iGPU right after the last wait, before any sync (what skipping the guard and syncs would see).
//
//   /opt/rocm/bin/hipcc -x hip --offload-arch=gfx1151 -O2 -std=c++17 launch_queue_test.cpp -lxrt_coreutil -o launch_queue_test
//   flock -x -w 600 $HOME/.npu.lock ./launch_queue_test <artifacts>/addrmsnorm_n512.elf [R] \
//       [--gemm <fc1 pack elf> <fc2 abfp16 elf>] [--stress <norm calls> <gemm calls>]
//
// --stress (approach 5): in-flight calls (as c / e2) with no BO syncs and no guard, every output wiped to 0xFF before
// each call; right after the last wait the iGPU reads every launch's tail (stale = still 0xFF), then the whole output
// is compared with the reference. Run twice: iGPU idle, then with a concurrent iGPU load (a read-modify-write kernel
// over 512 MB, relaunched back to back on its own non-blocking stream).
// (a shell without ~/npu-env.sh: ROCm). Exit 0 if every mode that ran is bit-identical with no unwritten values.

#include <hip/hip_runtime.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_module.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define HIPC(x)                                                                               \
    do {                                                                                      \
        hipError_t e_ = (x);                                                                  \
        if (e_ != hipSuccess) {                                                               \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            exit(2);                                                                          \
        }                                                                                     \
    } while (0)

using clock_type = std::chrono::steady_clock;
static double ms_since(clock_type::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}
constexpr uint64_t kGuard = 4096;

static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One tensor: uncached iGPU memory (2 MiB granule, as hip_shared_alloc), exported once, imported as one XRT BO.
struct tensor_t {
    uint8_t *d = nullptr;
    uint64_t bytes = 0;
    xrt::bo bo;
    tensor_t(xrt::device &dev, uint64_t n) : bytes(n) {
        const uint64_t g = 2ull << 20, size = (n + g - 1) / g * g;
        HIPC(hipExtMallocWithFlags((void **)&d, size, hipDeviceMallocUncached));
        int fd = -1;
        HIPC(hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t)d, size, hipMemRangeHandleTypeDmaBufFd, 0));
        bo = xrt::bo(dev, xrt::pid_type{getpid()}, static_cast<xrt::bo::export_handle>(fd));
    }
    xrt::bo view(uint64_t off, uint64_t n) { return xrt::bo(bo, n, off); }
};

static void wait_run(xrt::run &r) {
    if (r.wait2(std::chrono::milliseconds(60000)) == std::cv_status::timeout) {
        fprintf(stderr, "launch timed out\n");
        exit(3);
    }
}

static bool marked(const uint8_t *p, uint64_t n, bool packed) {
    if (packed) {  // packed bfp16 bytes: only an all-marker tail counts as stale
        for (uint64_t i = 0; i < n; ++i)
            if (p[i] != 0xFF) return false;
        return true;
    }
    const uint16_t *q = (const uint16_t *)p;
    for (uint64_t i = 0; i < n / 2; ++i)
        if (q[i] == 0xFFFF) return true;
    return false;
}

// Today's per-launch protocol (nn_npu linear_dev_impl / run_rows_dev with both tensors bound in place).
struct guard_stats_t {
    uint64_t waited = 0, polls = 0;
};
static void launch_today(xrt::run &run, int in_arg, xrt::bo in, int out_arg, xrt::bo out, uint8_t *out_d, uint64_t out_bytes,
                         bool packed, guard_stats_t &gs) {
    run.set_arg(in_arg, in);
    run.set_arg(out_arg, out);
    const uint64_t g = std::min(out_bytes, kGuard), off = out_bytes - g;
    HIPC(hipMemsetAsync(out_d + off, 0xFF, g));
    HIPC(hipDeviceSynchronize());
    in.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    run.start();
    wait_run(run);
    out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    static std::vector<uint8_t> tail(kGuard);
    HIPC(hipMemcpy(tail.data(), out_d + off, g, hipMemcpyDeviceToHost));
    if (!marked(tail.data(), g, packed)) return;
    gs.waited += 1;
    auto t0 = clock_type::now();
    while (marked(tail.data(), g, packed) && ms_since(t0) < 50) {
        out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, g, off);
        HIPC(hipMemcpy(tail.data(), out_d + off, g, hipMemcpyDeviceToHost));
        gs.polls += 1;
    }
}

struct result_t {
    std::string mode;
    double med = 0, min = 0;
    bool ran = false, identical = false;
    uint64_t unwritten = 0, stale_last = 0, stale_any = 0, calls = 0;
    guard_stats_t gs;
};
static std::vector<result_t> g_results;

// Arm the 0xFF marker on each launch's output tail (outside the timing).
static void arm_tails(tensor_t &out, uint64_t launches, uint64_t per_launch) {
    for (uint64_t l = 0; l < launches; ++l) HIPC(hipMemsetAsync(out.d + (l + 1) * per_launch - kGuard, 0xFF, kGuard));
    HIPC(hipDeviceSynchronize());
}
// Right after the last wait, before any sync: which launches' tails does the iGPU still read as the marker?
static void count_stale(tensor_t &out, uint64_t launches, uint64_t per_launch, bool packed, result_t &r) {
    std::vector<uint8_t> tail(kGuard);
    for (uint64_t l = 0; l < launches; ++l) {
        HIPC(hipMemcpy(tail.data(), out.d + (l + 1) * per_launch - kGuard, kGuard, hipMemcpyDeviceToHost));
        if (marked(tail.data(), kGuard, packed)) {
            r.stale_any += 1;
            r.stale_last += l + 1 == launches;
        }
    }
}

static uint64_t count_ffff(const std::vector<uint8_t> &v, bool packed) {
    uint64_t n = 0;
    if (packed) {  // a whole 9-byte record of 0xFF
        for (uint64_t i = 0; i + 9 <= v.size(); i += 9) {
            bool all = true;
            for (int j = 0; j < 9 && all; ++j) all = v[i + j] == 0xFF;
            n += all;
        }
        return n;
    }
    for (uint64_t i = 0; i + 1 < v.size(); i += 2) n += v[i] == 0xFF && v[i + 1] == 0xFF;
    return n;
}

// Run one mode R times (call = fn(stale-probe?)), then check the outputs against the references.
static void run_mode(const std::string &name, int R, const std::function<void()> &before, const std::function<void()> &call,
                     const std::function<void(result_t &)> &after_last, std::vector<tensor_t *> outs,
                     std::vector<const std::vector<uint8_t> *> refs, std::vector<bool> packed, result_t &r) {
    r.mode = name;
    for (tensor_t *o : outs) HIPC(hipMemset(o->d, 0xFF, o->bytes));
    HIPC(hipDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < R; ++i) {
        if (before) before();
        auto t0 = clock_type::now();
        call();
        t.push_back(ms_since(t0));
        if (after_last) after_last(r);
    }
    r.calls = R;
    std::sort(t.begin(), t.end());
    r.med = t[t.size() / 2];
    r.min = t[0];
    r.ran = true;
    r.identical = true;
    for (size_t i = 0; i < outs.size(); ++i) {
        std::vector<uint8_t> got(outs[i]->bytes);
        outs[i]->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        HIPC(hipMemcpy(got.data(), outs[i]->d, got.size(), hipMemcpyDeviceToHost));
        r.unwritten += count_ffff(got, packed[i]);
        if (refs[i] && std::memcmp(got.data(), refs[i]->data(), got.size()) != 0) r.identical = false;
    }
    printf("%-4s %8.2f ms/call median (min %.2f) over %d calls; %s; unwritten %lu; stale tails right after the last wait: "
           "last launch %lu / %d calls, any launch %lu; guard waited %lu (polls %lu)\n",
           name.c_str(), r.med, r.min, R, refs[0] ? (r.identical ? "bit-identical" : "DIFFERS") : "reference",
           (unsigned long)r.unwritten, (unsigned long)r.stale_last, R, (unsigned long)r.stale_any, (unsigned long)r.gs.waited,
           (unsigned long)r.gs.polls);
    fflush(stdout);
}

// ---- stress (approach 5) ----
__global__ void load_kernel(float *p, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        p[i] = p[i] * 0.999f + 1.0f;
    }
}
struct igpu_load_t {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> kernels{0};
    std::thread th;
    float *buf = nullptr;
    hipStream_t st = nullptr;
    void start() {
        const uint64_t n = 128ull << 20;  // 512 MB of floats
        if (!buf) {
            HIPC(hipMalloc((void **)&buf, n * sizeof(float)));
            HIPC(hipMemset(buf, 0, n * sizeof(float)));
            HIPC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
            HIPC(hipDeviceSynchronize());
        }
        stop = false;
        kernels = 0;
        th = std::thread([this, n] {
            while (!stop) {
                hipLaunchKernelGGL(load_kernel, dim3(1024), dim3(256), 0, st, buf, n);
                HIPC(hipStreamSynchronize(st));
                kernels += 1;
            }
        });
    }
    void finish() {
        stop = true;
        th.join();
    }
};

struct stress_out_t {
    tensor_t *t;
    const std::vector<uint8_t> *ref;
    uint64_t per_launch;  // bytes per launch (tails at the end of each)
    bool packed;
    bool tails;           // check tails (false: only the full compare, e.g. a hand-off only the NPU reads)
};
// calls x (wipe outputs; call(); stale tails right after the last wait; full compare). No BO sync anywhere.
static bool stress(const char *name, uint64_t calls, uint64_t launches, const std::function<void()> &call,
                   std::vector<stress_out_t> outs, igpu_load_t *load) {
    uint64_t stale_calls = 0, stale_tails = 0, bad_calls = 0, bad_bytes = 0;
    size_t biggest = 0;
    for (auto &o : outs) biggest = std::max<size_t>(biggest, o.t->bytes);
    uint8_t *host = nullptr;
    HIPC(hipHostMalloc((void **)&host, biggest));
    std::vector<uint8_t> tail(kGuard);
    if (load) load->start();
    auto t0 = clock_type::now();
    for (uint64_t c = 0; c < calls; ++c) {
        for (auto &o : outs) HIPC(hipMemsetAsync(o.t->d, 0xFF, o.t->bytes, 0));
        HIPC(hipStreamSynchronize(0));
        call();
        uint64_t st = 0;
        for (auto &o : outs) {
            if (!o.tails) continue;
            for (uint64_t l = 0; l < launches; ++l) {
                HIPC(hipMemcpy(tail.data(), o.t->d + (l + 1) * o.per_launch - kGuard, kGuard, hipMemcpyDeviceToHost));
                st += marked(tail.data(), kGuard, o.packed);
            }
        }
        stale_tails += st;
        stale_calls += st > 0;
        bool bad = false;
        for (auto &o : outs) {
            HIPC(hipMemcpy(host, o.t->d, o.t->bytes, hipMemcpyDeviceToHost));
            if (std::memcmp(host, o.ref->data(), o.t->bytes) != 0) {
                bad = true;
                for (uint64_t i = 0; i < o.t->bytes; ++i) bad_bytes += host[i] != (*o.ref)[i];
            }
        }
        bad_calls += bad;
    }
    const double s = ms_since(t0) / 1e3;
    uint64_t kernels = 0;
    if (load) {
        load->finish();
        kernels = load->kernels;
    }
    HIPC(hipHostFree(host));
    const bool ok = bad_calls == 0 && stale_tails == 0;
    printf("stress %-5s %-9s %lu calls in %.1f s (iGPU load kernels %lu): calls with stale tails %lu (%lu tails), calls "
           "with output != reference %lu (%lu bytes) -> %s\n",
           name, load ? "iGPU load" : "iGPU idle", (unsigned long)calls, s, (unsigned long)kernels, (unsigned long)stale_calls,
           (unsigned long)stale_tails, (unsigned long)bad_calls, (unsigned long)bad_bytes, ok ? "ok" : "FAIL");
    fflush(stdout);
    return ok;
}

static std::vector<uint8_t> read_all(tensor_t &t) {
    std::vector<uint8_t> v(t.bytes);
    t.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    HIPC(hipMemcpy(v.data(), t.d, v.size(), hipMemcpyDeviceToHost));
    return v;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <addrmsnorm_n512.elf> [R] [--gemm <fc1.elf> <fc2.elf>]\n", argv[0]);
        return 2;
    }
    int R = 20;
    std::string fc1_path, fc2_path;
    uint64_t stress_norm = 0, stress_gemm = 0;
    igpu_load_t load;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--gemm" && i + 2 < argc) {
            fc1_path = argv[i + 1];
            fc2_path = argv[i + 2];
            i += 2;
        } else if (std::string(argv[i]) == "--stress" && i + 2 < argc) {
            stress_norm = std::stoull(argv[i + 1]);
            stress_gemm = std::stoull(argv[i + 2]);
            i += 2;
        } else {
            R = std::stoi(argv[i]);
        }
    }
    xrt::device dev(0);
    std::mt19937 rng(11);
    int failed = 0;

    // ---------------- part 1: addrmsnorm, 131,072 rows ----------------
    {
        const uint64_t N = 512, M = 8192, ROWS = 131072, L = ROWS / M;
        const uint64_t a_l = M * 2 * N * 2, c_l = M * N * 2;  // bytes per launch
        xrt::elf elf(argv[1]);
        xrt::hw_context ctx(dev, elf);
        xrt::ext::kernel kern(ctx, "main:add_rmsnorm_cc");
        tensor_t xy(dev, ROWS * 2 * N * 2), out(dev, ROWS * N * 2);
        std::vector<uint16_t> hx(ROWS * 2 * N);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto &v : hx) v = f2bf(nd(rng));
        HIPC(hipMemcpy(xy.d, hx.data(), xy.bytes, hipMemcpyHostToDevice));
        xrt::bo w = xrt::ext::bo(dev, N * 2);
        std::vector<float> wf(N);
        for (uint64_t j = 0; j < N; ++j) {
            wf[j] = bf2f(f2bf(0.5f + 0.001f * (float)j));
            w.map<uint16_t *>()[j] = f2bf(wf[j]);
        }
        w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        std::vector<xrt::bo> vin, vout;
        for (uint64_t l = 0; l < L; ++l) {
            vin.push_back(xy.view(l * a_l, a_l));
            vout.push_back(out.view(l * c_l, c_l));
        }
        printf("part 1: addrmsnorm_n512, %lu rows = %lu launches of %lu rows; xy %.0f MB, out %.0f MB\n", (unsigned long)ROWS,
               (unsigned long)L, (unsigned long)M, xy.bytes / 1e6, out.bytes / 1e6);

        // a: today (reference)
        xrt::run run(kern);
        run.set_arg(1, w);
        result_t ra;
        HIPC(hipMemset(out.d, 0xFF, out.bytes));
        HIPC(hipDeviceSynchronize());
        for (uint64_t l = 0; l < L; ++l) launch_today(run, 0, vin[l], 2, vout[l], out.d + l * c_l, c_l, false, ra.gs);
        const std::vector<uint8_t> ref = read_all(out);
        {  // sanity vs a CPU rmsnorm(alpha x + y) * w on the first and last rows
            const float alpha = 2.4494897f;
            double worst = 0;
            for (uint64_t r : {0ul, 1ul, 2ul, ROWS / 2, ROWS - 1}) {
                std::vector<float> s(N);
                double ss = 0;
                for (uint64_t j = 0; j < N; ++j) {
                    s[j] = alpha * bf2f(hx[r * 2 * N + j]) + bf2f(hx[r * 2 * N + N + j]);
                    ss += (double)s[j] * s[j];
                }
                const double inv = 1.0 / std::sqrt(ss / N + 1e-5);
                for (uint64_t j = 0; j < N; ++j) {
                    const double want = s[j] * inv * wf[j], got = bf2f(((const uint16_t *)ref.data())[r * N + j]);
                    worst = std::max(worst, std::fabs(got - want) / (std::fabs(want) + 0.05));
                }
            }
            printf("reference sanity vs CPU (5 rows): worst relative error %.4f (%s)\n", worst, worst < 0.05 ? "ok" : "BAD");
            if (worst >= 0.05) failed += 1;
        }
        run_mode("a", R, nullptr, [&] {
            for (uint64_t l = 0; l < L; ++l) launch_today(run, 0, vin[l], 2, vout[l], out.d + l * c_l, c_l, false, ra.gs);
        }, nullptr, {&out}, {&ref}, {false}, ra);
        g_results.push_back(ra);

        auto arm = [&] { arm_tails(out, L, c_l); };
        auto stale = [&](result_t &r) { count_stale(out, L, c_l, false, r); };

        result_t rb;
        run_mode("b", R, arm, [&] {
            xy.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (uint64_t l = 0; l < L; ++l) {
                run.set_arg(0, vin[l]);
                run.set_arg(2, vout[l]);
                run.start();
                wait_run(run);
            }
        }, [&](result_t &r) { stale(r); out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }, {&out}, {&ref}, {false}, rb);
        g_results.push_back(rb);

        std::vector<xrt::run> runs, lruns;
        for (uint64_t l = 0; l < L; ++l) {
            runs.emplace_back(kern);
            lruns.emplace_back(kern);
            for (xrt::run *r : {&runs.back(), &lruns.back()}) {
                r->set_arg(0, vin[l]);
                r->set_arg(1, w);
                r->set_arg(2, vout[l]);
            }
        }
        result_t rc0;
        run_mode("c0", R, arm, [&] {
            xy.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (auto &r : runs) {
                r.start();
                wait_run(r);
            }
        }, [&](result_t &r) { stale(r); out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }, {&out}, {&ref}, {false}, rc0);
        g_results.push_back(rc0);

        result_t rc;
        run_mode("c", R, arm, [&] {
            xy.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (auto &r : runs) r.start();
            for (auto &r : runs) wait_run(r);
        }, [&](result_t &r) { stale(r); out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }, {&out}, {&ref}, {false}, rc);
        g_results.push_back(rc);

        result_t rd;
        rd.mode = "d";
        try {
            xrt::runlist rl(ctx);
            for (auto &r : lruns) rl.add(r);
            run_mode("d", R, arm, [&] {
                xy.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                rl.execute();
                if (rl.wait(std::chrono::milliseconds(60000)) == std::cv_status::timeout) {
                    fprintf(stderr, "runlist timed out\n");
                    exit(3);
                }
            }, [&](result_t &r) { stale(r); out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }, {&out}, {&ref}, {false}, rd);
        } catch (const std::exception &e) {
            printf("d    runlist failed: %s\n", e.what());
        }
        g_results.push_back(rd);

        if (stress_norm) {
            auto call = [&] {
                for (auto &r : runs) r.start();
                for (auto &r : runs) wait_run(r);
            };
            for (igpu_load_t *ld : {(igpu_load_t *)nullptr, &load}) {
                failed += !stress("norm", stress_norm, L, call, {{&out, &ref, c_l, false, true}}, ld);
            }
        }
    }

    // ---------------- part 2: fc1 -> fc2, 131,072 rows ----------------
    if (!fc1_path.empty()) {
        const uint64_t M = 32768, ROWS = 131072, L = ROWS / M;
        const uint64_t a1 = M * 512 * 2, c1 = M * 2048 * 9 / 8, a2 = c1, c2 = M * 512 * 2;  // bytes per launch
        const uint64_t b1 = 512ull * 4096 * 9 / 8, b2 = 2048ull * 512 * 9 / 8;
        const std::string kname = "main:matmul_bf16_x_bfp16";
        xrt::elf e1(fc1_path), e2(fc2_path);
        xrt::hw_context ctx1(dev, e1), ctx2(dev, e2);
        xrt::ext::kernel k1(ctx1, kname), k2(ctx2, kname);
        tensor_t x(dev, ROWS * 512 * 2), packed(dev, ROWS * 2048 * 9 / 8), y(dev, ROWS * 512 * 2);
        {
            std::vector<uint16_t> hx(ROWS * 512);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto &v : hx) v = f2bf(nd(rng));
            HIPC(hipMemcpy(x.d, hx.data(), x.bytes, hipMemcpyHostToDevice));
        }
        auto fill_w = [&](xrt::bo &b, uint64_t n) {  // records [e, 8 x int8]: e 124 (q * 2^-9), q in [-64, 64]
            uint8_t *p = b.map<uint8_t *>();
            std::uniform_int_distribution<int> q(-64, 64);
            for (uint64_t i = 0; i < n; ++i) p[i] = i % 9 == 0 ? 124 : (uint8_t)(int8_t)q(rng);
            b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };
        xrt::bo w1 = xrt::ext::bo(dev, b1), w2 = xrt::ext::bo(dev, b2);
        fill_w(w1, b1);
        fill_w(w2, b2);
        std::vector<xrt::bo> vx, vp, vy;
        for (uint64_t l = 0; l < L; ++l) {
            vx.push_back(x.view(l * a1, a1));
            vp.push_back(packed.view(l * c1, c1));
            vy.push_back(y.view(l * c2, c2));
        }
        printf("part 2: fc1 (pack) -> fc2 (abfp16), %lu rows = %lu + %lu launches of %lu rows\n", (unsigned long)ROWS,
               (unsigned long)L, (unsigned long)L, (unsigned long)M);

        xrt::run r1(k1), r2(k2);
        r1.set_arg(1, w1);
        r2.set_arg(1, w2);
        result_t re1;
        auto today = [&] {
            for (uint64_t l = 0; l < L; ++l) launch_today(r1, 0, vx[l], 2, vp[l], packed.d + l * c1, c1, true, re1.gs);
            for (uint64_t l = 0; l < L; ++l) launch_today(r2, 0, vp[l], 2, vy[l], y.d + l * c2, c2, false, re1.gs);
        };
        HIPC(hipMemset(packed.d, 0xFF, packed.bytes));
        HIPC(hipMemset(y.d, 0xFF, y.bytes));
        HIPC(hipDeviceSynchronize());
        today();
        const std::vector<uint8_t> ref_p = read_all(packed), ref_y = read_all(y);
        {
            uint64_t nonzero = 0;
            for (uint64_t i = 0; i < ref_y.size(); i += 2) nonzero += ref_y[i] || ref_y[i + 1];
            printf("reference: fc2 output %.1f%% nonzero values, %lu unwritten\n", 100.0 * nonzero / (ref_y.size() / 2),
                   (unsigned long)count_ffff(ref_y, false));
        }
        run_mode("e1", R, nullptr, today, nullptr, {&packed, &y}, {&ref_p, &ref_y}, {true, false}, re1);
        g_results.push_back(re1);

        auto arm = [&] {
            arm_tails(packed, L, c1);
            arm_tails(y, L, c2);
        };
        auto stale = [&](result_t &r) {
            count_stale(y, L, c2, false, r);
            y.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        };
        auto make_runs = [&](std::vector<xrt::run> &a, std::vector<xrt::run> &b, xrt::ext::kernel &ka, xrt::ext::kernel &kb) {
            for (uint64_t l = 0; l < L; ++l) {
                a.emplace_back(ka);
                a.back().set_arg(0, vx[l]);
                a.back().set_arg(1, w1);
                a.back().set_arg(2, vp[l]);
                b.emplace_back(kb);
                b.back().set_arg(0, vp[l]);
                b.back().set_arg(1, w2);
                b.back().set_arg(2, vy[l]);
            }
        };
        std::vector<xrt::run> f1, f2, g1, g2;
        make_runs(f1, f2, k1, k2);
        make_runs(g1, g2, k1, k2);

        result_t re2;
        run_mode("e2", R, arm, [&] {
            x.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (auto &r : f1) r.start();
            for (auto &r : f1) wait_run(r);
            for (auto &r : f2) r.start();
            for (auto &r : f2) wait_run(r);
        }, stale, {&packed, &y}, {&ref_p, &ref_y}, {true, false}, re2);
        g_results.push_back(re2);

        result_t re3;
        re3.mode = "e3";
        try {
            xrt::runlist l1(ctx1), l2(ctx2);
            for (auto &r : g1) l1.add(r);
            for (auto &r : g2) l2.add(r);
            run_mode("e3", R, arm, [&] {
                x.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                l1.execute();
                l1.wait();
                l2.execute();
                l2.wait();
            }, stale, {&packed, &y}, {&ref_p, &ref_y}, {true, false}, re3);
        } catch (const std::exception &e) {
            printf("e3   per-op runlists failed: %s\n", e.what());
        }
        g_results.push_back(re3);

        result_t re4;
        re4.mode = "e4";
        try {
            xrt::hw_context ctx(dev, e1);
            ctx.add_config(e2);
            xrt::ext::kernel h1(ctx, xrt::module(e1), kname), h2(ctx, xrt::module(e2), kname);
            std::vector<xrt::run> s1, s2;
            make_runs(s1, s2, h1, h2);
            xrt::runlist rl(ctx);
            for (auto &r : s1) rl.add(r);
            for (auto &r : s2) rl.add(r);
            printf("e4   one hw_context with both ELFs: accepted\n");
            run_mode("e4", R, arm, [&] {
                x.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                rl.execute();
                if (rl.wait(std::chrono::milliseconds(60000)) == std::cv_status::timeout) {
                    fprintf(stderr, "runlist timed out\n");
                    exit(3);
                }
            }, stale, {&packed, &y}, {&ref_p, &ref_y}, {true, false}, re4);
        } catch (const std::exception &e) {
            printf("e4   one hw_context with both ELFs / mixed runlist failed: %s\n", e.what());
        }
        g_results.push_back(re4);

        if (stress_gemm) {
            auto call = [&] {
                for (auto &r : f1) r.start();
                for (auto &r : f1) wait_run(r);
                for (auto &r : f2) r.start();
                for (auto &r : f2) wait_run(r);
            };
            for (igpu_load_t *ld : {(igpu_load_t *)nullptr, &load}) {
                failed += !stress("fc1>2", stress_gemm, L, call, {{&packed, &ref_p, c1, true, false}, {&y, &ref_y, c2, false, true}}, ld);
            }
        }
    }

    printf("\nsummary (ms per call; stale = tails still the marker right after the last wait, before any sync)\n");
    for (const auto &r : g_results) {
        if (!r.ran) {
            printf("  %-4s not run\n", r.mode.c_str());
            continue;
        }
        const bool ok = (r.mode == "a" || r.mode == "e1" || r.identical) && r.unwritten == 0;
        failed += !ok;
        printf("  %-4s %8.2f (min %8.2f)  %s  unwritten %lu  stale last/any %lu/%lu\n", r.mode.c_str(), r.med, r.min,
               ok ? "ok  " : "FAIL", (unsigned long)r.unwritten, (unsigned long)r.stale_last, (unsigned long)r.stale_any);
    }
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
