// openfish NPU backend: AMD XDNA2 (NPU2) kernels compiled with mlir-air, invoked
// through the XRT full-ELF protocol (xrt::elf -> hw_context -> ext::kernel/ext::bo,
// see mlir-air python/air/backend/xrt.py:load). Host tensors are float32; the
// kernels take bf16, so values are converted on the way in and out.
//
// Environment:
//   OPENFISH_NPU_OPS        comma list of ops to run on the NPU (default: none);
//                           known: silu_mul, fc1, fc2, wqkv, out_proj, upsample, crf, rmsnorm, rope, conv,
//                           residual (axpy), swish (silu), rms_qkv_rope (fused norm2 + next layer's wqkv + RoPE)
//                           (GEMM ops share one loaded ELF per folder and K x N shape, e.g. fc1 and crf)
//   OPENFISH_NPU_ARTIFACTS  directory with silu_mul.json + its ELF
//   OPENFISH_NPU_GEMM_ARTIFACTS  directory with gemm_k<K>_n<N>.json + ELFs (all GEMM ops)
//   OPENFISH_NPU_GEMM_ARTIFACTS_<OP>  the same for one GEMM op, overriding the above (op upper-cased: _FC1, _CONV,
//                           _OUT_PROJ, ...), e.g. conv on native bf16 while the rest run bfp16w; pair it with
//                           OPENFISH_NPU_GEMM_OUT_<OP> in slorado when the two folders' outputs differ (f32 / bf16)
//   OPENFISH_NPU_THREADS    host threads for layout/bf16 conversion (default 8)
//   NPU_LOCK                lock file taken with flock(LOCK_EX) for the process lifetime
//                           (unless OPENFISH_NPU_NO_FLOCK=1); do not also wrap the
//                           process in `flock $NPU_LOCK`, that would deadlock.

#include "nn_npu.h"
#include "npu_bfp16_pack.h"
#ifdef HAVE_ROCM
#include "nn_hip_shared.h"
#endif

#include <openfish/openfish_error.h>
#include <openfish/trace.h>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// IEEE float32 -> bfloat16 (1 sign, 8 exponent, 7 mantissa bits): round the
// mantissa to nearest-even, carry into the exponent, overflow to inf. Bit-exact
// with ml_dtypes.bfloat16 (verified on 10M values incl. denormals, inf, nan).
inline uint16_t f32_to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    uint32_t sign = b >> 31;
    uint32_t ex = (b >> 23) & 0xff;
    uint32_t man = b & 0x7fffff;
    uint32_t q = man >> 16;
    if (ex == 0xff) {
        q = man ? std::max<uint32_t>(q, 1) : 0;  // nan keeps a nonzero mantissa
    } else {
        uint32_t rem = man & 0xffff;
        if (rem > 0x8000 || (rem == 0x8000 && (q & 1))) {
            ++q;
        }
        if (q == 0x80) {
            q = 0;
            ++ex;
        }
        if (ex >= 0xff) {
            ex = 0xff;
            q = 0;
        }
    }
    return (uint16_t)((sign << 15) | (ex << 7) | q);
}

inline uint16_t to_bf16(float v) { return f32_to_bf16(v); }
inline uint16_t to_bf16(uint16_t v) { return v; }

inline float bf16_to_f32(uint16_t h);
inline void store_bf16(float &d, uint16_t h) { d = bf16_to_f32(h); }
inline void store_bf16(uint16_t &d, uint16_t h) { d = h; }

inline float bf16_to_f32(uint16_t h) {
    uint32_t b = ((uint32_t)(h >> 15) << 31) | ((uint32_t)((h >> 7) & 0xff) << 23) | ((uint32_t)(h & 0x7f) << 16);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

void parallel_for(uint64_t n, int n_threads, const std::function<void(uint64_t, uint64_t)> &fn) {
    if (n_threads <= 1 || n < (1u << 16)) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> threads;
    uint64_t step = (n + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        uint64_t a = t * step;
        uint64_t b = std::min(n, a + step);
        if (a >= b) {
            break;
        }
        threads.emplace_back(fn, a, b);
    }
    for (auto &th : threads) {
        th.join();
    }
}

std::string manifest_field(const std::string &json, const std::string &key) {
    std::smatch m;
    std::regex re("\"" + key + "\"\\s*:\\s*\"?([^\",}]*)\"?");
    if (!std::regex_search(json, m, re)) {
        throw std::runtime_error("manifest missing field '" + key + "'");
    }
    return m[1];
}

struct npu_stats_t {
    uint64_t calls = 0;
    uint64_t launches = 0;
    uint64_t elements = 0;
    double t_in = 0;      // layout split + f32->bf16 + sync to device
    double t_kernel = 0;  // run.start() .. wait2()
    double t_out = 0;     // sync from device + bf16->f32
    uint64_t guard_retried = 0, guard_polls = 0, guard_timeouts = 0;  // stale-output guard (below)
    double guard_wait = 0;
    uint64_t zc_launches = 0;  // launches that took the zero-copy path
    uint64_t chain_in = 0, chain_out = 0;  // launches that read / wrote a pool tensor in place (L: no copy)
    uint64_t inflight = 0, inflight_new = 0;  // launches run in flight; cached runs created (OPENFISH_NPU_INFLIGHT)
};

// Stale-output guard (development_progress/debug_log.md 2026-10-24): after run.wait() + bo.sync(FROM_DEVICE), the
// last few hundred elements of an output BO can still read as the previous launch's values for up to ~1 ms (rare
// with XRT alone, frequent with HIP active in the process). Before a launch, guard_arm() fills the output's last
// kGuardBytes with 0xFF (NaN in bf16 and f32) and syncs that range; after the launch and sync, guard_wait() re-syncs
// that range until no all-0xFF element is left. The CPU's last write there is the marker, so any other value read is
// the NPU's new data. OPENFISH_NPU_GUARD=0 turns it off.
constexpr uint64_t kGuardBytes = 4096;
constexpr double kGuardTimeout = 0.05;  // s; a kernel that really outputs all-0xFF NaNs there would otherwise spin

bool guard_on() {
    static const bool on = [] {
        const char *e = std::getenv("OPENFISH_NPU_GUARD");
        const bool v = !(e && std::string(e) == "0");
        fprintf(stderr, "[nn_npu] stale-output guard %s\n", v ? "on" : "off (OPENFISH_NPU_GUARD=0)");
        return v;
    }();
    return on;
}

void guard_arm(xrt::bo &bo, void *map, uint64_t bytes) {
    if (!guard_on()) return;
    TRACE_SCOPE("ph:guard_arm");
    const uint64_t g = std::min(bytes, kGuardBytes), off = bytes - g;
    std::memset(static_cast<uint8_t *>(map) + off, 0xFF, g);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, g, off);
}

bool guard_marked(const void *p, uint64_t g, uint64_t elem_bytes) {
    if (elem_bytes == 1) {  // packed bfp16 bytes: any 0xFF pair can be real data, so only an all-marker tail is stale
        const uint8_t *q = static_cast<const uint8_t *>(p);
        for (uint64_t i = 0; i < g; ++i) {
            if (q[i] != 0xFFu) return false;
        }
        return true;
    }
    if (elem_bytes == 4) {
        const uint32_t *q = static_cast<const uint32_t *>(p);
        for (uint64_t i = 0; i < g / 4; ++i) {
            if (q[i] == 0xFFFFFFFFu) return true;
        }
        return false;
    }
    const uint16_t *q = static_cast<const uint16_t *>(p);
    for (uint64_t i = 0; i < g / 2; ++i) {
        if (q[i] == 0xFFFFu) return true;
    }
    return false;
}

// Call after the output BO's bo.sync(FROM_DEVICE), before reading it.
void guard_wait(xrt::bo &bo, const void *map, uint64_t bytes, uint64_t elem_bytes, npu_stats_t &stats) {
    if (!guard_on()) return;
    TRACE_SCOPE("ph:guard");
    const uint64_t g = std::min(bytes, kGuardBytes), off = bytes - g;
    const uint8_t *tail = static_cast<const uint8_t *>(map) + off;
    if (!guard_marked(tail, g, elem_bytes)) return;
    auto t0 = clock_type::now();
    stats.guard_retried += 1;
    while (guard_marked(tail, g, elem_bytes)) {
        if (seconds_since(t0) > kGuardTimeout) {
            stats.guard_timeouts += 1;
            break;
        }
        bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, g, off);
        stats.guard_polls += 1;
    }
    stats.guard_wait += seconds_since(t0);
}

// Start one NPU launch and wait for it. Its profiler range ("ph:npu_run") is the NPU's busy time as the host sees it,
// submission and completion latency included.
void launch_wait(xrt::run &run, const std::string &what) {
    TRACE_SCOPE("ph:npu_run");
    run.start();
    if (run.wait2(std::chrono::milliseconds(60000)) == std::cv_status::timeout) {
        throw std::runtime_error(what + " launch timed out after 60 s");
    }
}

#ifdef OPENFISH_TRACE
// Profiler range name "npu:<op>" for an op's whole NPU call, one stable string per op.
const char *npu_trace_name(const std::string &op) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::string> names;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = names.find(op);
    if (it == names.end()) it = names.emplace(op, "npu:" + op).first;
    return it->second.c_str();
}
#endif

// Zero-copy iGPU <-> NPU buffer (porting_targets.md B1; npu/test/zero_copy_test.cpp method D): iGPU memory
// (hipMalloc in nn_hip.c) exported as a dma-buf and imported into XRT, so iGPU copies and the NPU kernel use the same
// physical pages and nothing passes through host memory. One per (kernel, role), allocated on first use, kept.
struct shared_buf_t {
    void *dptr = nullptr;  // iGPU address
    uint64_t bytes = 0;
    xrt::bo bo;            // the same pages as an NPU buffer object
};

// In-flight launches (experimental/launch_overhead, OPENFISH_NPU_INFLIGHT=1): every launch of a call has its own run
// object with its arguments already set, all are started, then all are waited (launch_queue_test, R61). Runs are cached
// per (input range, output range) in pool memory; inputs / outputs that are not pool tensors go through a call-sized
// staging tensor from the pool (one slot per launch).
struct inflight_run_t {
    shared_buf_t a, c;              // the launch's input / output ranges (XRT sub-buffers of pool entries)
    xrt::run run;
    const void *w_key = nullptr;    // GEMMs: the weight currently bound as arg 1
    shared_buf_t p;                 // addrmsnorm_pack (I part 2): the packed second output (arg 3), bound for p_key
    const void *p_key = nullptr;
};
struct inflight_t {
    std::map<std::pair<const void *, const void *>, std::unique_ptr<inflight_run_t>> runs;
    void *st_a = nullptr, *st_c = nullptr;  // staging (pool memory)
    uint64_t st_a_bytes = 0, st_c_bytes = 0;
};

// One compiled 3-tensor elementwise kernel (in0, in1, out), resident for the process lifetime.
struct elementwise_kernel_t {
    std::string name;
    std::string path;
    uint64_t n = 0;
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context ctx;
    xrt::ext::kernel kernel;
    // Held as xrt::bo: passing an xrt::ext::bo to run.set_arg() picks the scalar
    // template overload and fails with "patch_value() only supports 64-bit values".
    xrt::bo bo_in0, bo_in1, bo_out;
    uint16_t *in0 = nullptr, *in1 = nullptr, *out = nullptr;
    shared_buf_t zc_in[2], zc_out;  // zero-copy path
    xrt::run run;
    npu_stats_t stats;

    elementwise_kernel_t(const std::string &kernel_id, const std::string &dir, const std::string &json)
        : name(kernel_id),
          path(dir + "/" + manifest_field(json, "file")),
          n(std::stoull(manifest_field(json, "n"))),
          device(0),
          elf(path),
          ctx(device, elf),
          kernel(ctx, manifest_field(json, "kernel_name")),
          bo_in0(xrt::ext::bo(device, n * sizeof(uint16_t))),
          bo_in1(xrt::ext::bo(device, n * sizeof(uint16_t))),
          bo_out(xrt::ext::bo(device, n * sizeof(uint16_t))),
          in0(bo_in0.map<uint16_t *>()),
          in1(bo_in1.map<uint16_t *>()),
          out(bo_out.map<uint16_t *>()),
          run(kernel) {
        run.set_arg(0, bo_in0);
        run.set_arg(1, bo_in1);
        run.set_arg(2, bo_out);
    }
};

// GEMM C[m,n] = A[m,k] @ B[k,n], one of two ELF kinds (manifest "method"):
//   fused-cast: registry bf16_in_bf16_out GEMM + cast launch, args (A_bf16, B_bf16, C_f32, C_bf16)
//   f32-out:    bf16_in_fp32_out GEMM, one launch, args (A_bf16, B_bf16, C_f32); no bf16 output exists
//   bfp16w:     bf16_x_bfp16 GEMM, one launch, args (A_bf16, B_bfp16ebs8 packed, C_bf16); no f32 output exists
// The f32 C is read back for an f32 result (full-precision accumulator, no bf16 round trip).
// B = weight.T is converted (bf16, or bf16 then bfp16ebs8-packed) once per weight tensor and kept resident.
struct gemm_kernel_t {
    std::string name;
    std::string path;
    std::string method;
    uint64_t m = 0, k = 0, n = 0;
    uint64_t out_n = 0;                  // output columns: n, or fewer with a fused epilogue (manifest "out_n")
    std::string epilogue;                // manifest "epilogue": "", "silu_mul", "rope_a"
    // rope_a (wqkv + rope, rope table carried in A): A' = [x (k) | table row | zeros] has k_ext columns; the table row
    // of A' row r is r % lut_rows (launches are lut_rows-aligned); column tiles below rope_cols are rotated
    uint64_t k_ext = 0, lut_rows = 0, rope_cols = 0;
    bool zc_a_table = false;             // rope_a: the table columns are in zc_a
    uint64_t tile_n = 0, tile_k_l1 = 0;  // bfp16w weight packing
    // packed activations between fc1 and fc2 (experimental/gemm_bfp16w_pa): pack_out = C is bfp16 A tiles for the next
    // GEMM ((out_n * 9 / 8) bytes per row, 64-row groups); a_bfp16 = A is such tiles (k * 9 / 8 bytes per row);
    // b_pairs = B blocks in column-block pairs [n_b / 2][k_b][2] within each tile
    bool pack_out = false, a_bfp16 = false, b_pairs = false;
    // I part 2 (experimental/norm_pack): a_bfp16 with A in row-group order, [rows / 8, a_rg, 72] bytes (a_rg * 9 bytes
    // per row), written by addrmsnorm_pack; rope_a then carries its table tile bytes in blocks k / 8 .. a_rg - 1
    uint64_t a_rg = 0;
    // J (experimental/conv_win): A is the padded time-major conv input X [chunks, tpad, c] and the kernel reads each
    // output row's window from it (manifest conv_x "<tpad>x<c>x<s>x<tout>"); a launch covers m / tout whole chunks
    uint64_t cx_tpad = 0, cx_c = 0, cx_s = 0, cx_tout = 0;
    uint64_t tile_m = 0;
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context ctx;
    xrt::ext::kernel kernel;
    xrt::bo bo_a, bo_c32, bo_c16;
    uint16_t *a = nullptr;
    float *c32 = nullptr;
    uint16_t *c16 = nullptr;
    shared_buf_t zc_a, zc_c32, zc_c16;  // zero-copy path
    xrt::run run;
    std::unordered_map<const float *, xrt::bo> weights;
    npu_stats_t stats;
    inflight_t inf;

    gemm_kernel_t(const std::string &op, const std::string &dir, const std::string &json)
        : name(op),
          path(dir + "/" + manifest_field(json, "file")),
          method(manifest_field(json, "method")),
          m(std::stoull(manifest_field(json, "m"))),
          k(std::stoull(manifest_field(json, "k"))),
          n(std::stoull(manifest_field(json, "n"))),
          out_n(json.find("\"out_n\"") == std::string::npos ? n : std::stoull(manifest_field(json, "out_n"))),
          epilogue(json.find("\"epilogue\"") == std::string::npos ? "" : manifest_field(json, "epilogue")),
          k_ext(json.find("\"k_ext\"") == std::string::npos ? k : std::stoull(manifest_field(json, "k_ext"))),
          lut_rows(json.find("\"lut_rows\"") == std::string::npos ? 0 : std::stoull(manifest_field(json, "lut_rows"))),
          rope_cols(json.find("\"rope_cols\"") == std::string::npos ? 0 : std::stoull(manifest_field(json, "rope_cols"))),
          device(0),
          elf(path),
          ctx(device, elf),
          kernel(ctx, manifest_field(json, "kernel_name")),
          bo_a(xrt::ext::bo(device, m * k_ext * sizeof(uint16_t))),
          a(bo_a.map<uint16_t *>()),
          run(kernel) {
        run.set_arg(0, bo_a);
        pack_out = json.find("\"pack_out\"") != std::string::npos;
        a_bfp16 = json.find("\"a_bfp16\"") != std::string::npos;
        b_pairs = json.find("\"b_pairs\"") != std::string::npos;
        if (json.find("\"a_rg_blocks\"") != std::string::npos) a_rg = std::stoull(manifest_field(json, "a_rg_blocks"));
        if (json.find("\"conv_x\"") != std::string::npos) {
            if (std::sscanf(manifest_field(json, "conv_x").c_str(), "%lux%lux%lux%lu", (unsigned long *)&cx_tpad,
                            (unsigned long *)&cx_c, (unsigned long *)&cx_s, (unsigned long *)&cx_tout) != 4 ||
                !cx_tout || m % cx_tout) {
                throw std::runtime_error("manifest conv_x: \"tpadxcxsxtout\" with m a multiple of tout");
            }
        }
        if (json.find("\"tile_m\"") != std::string::npos) tile_m = std::stoull(manifest_field(json, "tile_m"));
        if (method == "bfp16w") {
            tile_n = std::stoull(manifest_field(json, "tile_n"));
            tile_k_l1 = std::stoull(manifest_field(json, "tile_k_l1"));
            bo_c16 = xrt::ext::bo(device, m * out_n * sizeof(uint16_t));
            c16 = bo_c16.map<uint16_t *>();
            run.set_arg(2, bo_c16);
            return;
        }
        bo_c32 = xrt::ext::bo(device, m * n * sizeof(float));
        c32 = bo_c32.map<float *>();
        run.set_arg(2, bo_c32);
        if (method == "fused-cast") {
            bo_c16 = xrt::ext::bo(device, m * n * sizeof(uint16_t));
            c16 = bo_c16.map<uint16_t *>();
            run.set_arg(3, bo_c16);
        }
    }
};

std::mutex g_mutex;
// Kernels are intentionally never freed: avoids XRT static-destruction order at exit.
elementwise_kernel_t *g_silu_mul = nullptr;
std::unordered_map<std::string, gemm_kernel_t *> g_gemm;  // keyed by "<artifact folder>|<K>x<N>"
std::unordered_map<std::string, npu_stats_t> g_op_stats;   // per op name (node addresses are stable)
std::vector<std::pair<std::string, const npu_stats_t *>> g_stats;
int g_lock_fd = -1;
int g_threads = 8;
bool g_common_ready = false;

void print_stats() {
    for (const auto &it : g_stats) {
        const npu_stats_t &s = *it.second;
        if (!s.calls) {
            continue;
        }
        fprintf(stderr,
                "[nn_npu] %s: %lu calls, %lu launches, %lu elements; host in %.3f s, kernel %.3f s (%.1f ms/launch), host out %.3f s; "
                "stale-output guard: %lu launches waited (%lu re-syncs, %.4f s, %lu timeouts); zero-copy launches %lu; "
                "chained in / out %lu / %lu; in flight %lu (%lu runs created)\n",
                it.first.c_str(), (unsigned long)s.calls, (unsigned long)s.launches, (unsigned long)s.elements, s.t_in,
                s.t_kernel, 1e3 * s.t_kernel / std::max<uint64_t>(s.launches, 1), s.t_out, (unsigned long)s.guard_retried,
                (unsigned long)s.guard_polls, s.guard_wait, (unsigned long)s.guard_timeouts, (unsigned long)s.zc_launches,
                (unsigned long)s.chain_in, (unsigned long)s.chain_out, (unsigned long)s.inflight,
                (unsigned long)s.inflight_new);
    }
}

std::string read_file(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void take_process_lock() {
    const char *lock = std::getenv("NPU_LOCK");
    const char *skip = std::getenv("OPENFISH_NPU_NO_FLOCK");
    if (!lock || (skip && std::strcmp(skip, "1") == 0)) {
        fprintf(stderr, "[nn_npu] not taking an NPU lock (NPU_LOCK unset or OPENFISH_NPU_NO_FLOCK=1)\n");
        return;
    }
    g_lock_fd = open(lock, O_RDWR | O_CREAT, 0644);
    if (g_lock_fd < 0) {
        throw std::runtime_error(std::string("cannot open NPU_LOCK ") + lock + ": " + strerror(errno));
    }
    fprintf(stderr, "[nn_npu] waiting for lock %s\n", lock);
    if (flock(g_lock_fd, LOCK_EX) != 0) {
        throw std::runtime_error(std::string("flock failed on ") + lock + ": " + strerror(errno));
    }
    fprintf(stderr, "[nn_npu] holding lock %s for the process lifetime\n", lock);
}

void init_common() {
    if (g_common_ready) {
        return;
    }
    if (const char *t = std::getenv("OPENFISH_NPU_THREADS")) {
        g_threads = std::max(1, std::atoi(t));
    }
    take_process_lock();
    std::atexit(print_stats);
    g_common_ready = true;
}

elementwise_kernel_t *load_silu_mul() {
    TRACE_SCOPE("setup:load");
    const char *dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
    if (!dir) {
        throw std::runtime_error("OPENFISH_NPU_ARTIFACTS is not set");
    }
    const std::string manifest = std::string(dir) + "/silu_mul.json";
    const std::string json = read_file(manifest);
    if (manifest_field(json, "format") != "elf" || manifest_field(json, "dtype") != "bf16") {
        throw std::runtime_error(manifest + ": expected format elf, dtype bf16");
    }
    init_common();
    auto t0 = clock_type::now();
    auto *k = new elementwise_kernel_t("silu_mul", dir, json);
    struct stat st;
    stat(k->path.c_str(), &st);
    fprintf(stderr,
            "[nn_npu] loaded silu_mul: %s (%ld bytes, sha256 %s), kernel %s, N=%lu, tile_n %s, herd %s, %d host threads, %.3f s\n",
            k->path.c_str(), (long)st.st_size, manifest_field(json, "sha256").c_str(),
            manifest_field(json, "kernel_name").c_str(), (unsigned long)k->n, manifest_field(json, "tile_n").c_str(),
            manifest_field(json, "herd").c_str(), g_threads, seconds_since(t0));
    g_stats.emplace_back(k->name, &k->stats);
    return k;
}

// The GEMM artifact folder for an op: OPENFISH_NPU_GEMM_ARTIFACTS_<OP> if set, else OPENFISH_NPU_GEMM_ARTIFACTS
// (caller holds g_mutex).
std::string gemm_dir(const std::string &op) {
    std::string var = "OPENFISH_NPU_GEMM_ARTIFACTS_";
    for (char c : op) var += (char)std::toupper((unsigned char)c);
    if (const char *e = std::getenv(var.c_str())) {
        static std::unordered_map<std::string, bool> told;
        if (!told[op]) {
            fprintf(stderr, "[nn_npu] %s GEMMs from %s (%s)\n", op.c_str(), e, var.c_str());
            told[op] = true;
        }
        return e;
    }
    const char *dir = std::getenv("OPENFISH_NPU_GEMM_ARTIFACTS");
    if (!dir) {
        throw std::runtime_error("OPENFISH_NPU_GEMM_ARTIFACTS is not set");
    }
    return dir;
}

gemm_kernel_t *load_gemm(const std::string &op, const std::string &dir, uint64_t K, uint64_t N) {
    TRACE_SCOPE("setup:load");
    const std::string manifest = dir + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json";
    const std::string json = read_file(manifest);
    const std::string method = manifest_field(json, "method");
    if (manifest_field(json, "format") != "elf" || (method != "fused-cast" && method != "f32-out" && method != "bfp16w")) {
        throw std::runtime_error(manifest + ": expected format elf, method fused-cast, f32-out or bfp16w");
    }
    init_common();
    auto t0 = clock_type::now();
    auto *g = new gemm_kernel_t(op, dir, json);
    if (g->k != K || g->n != N) {
        throw std::runtime_error(manifest + ": shape mismatch");
    }
    fprintf(stderr,
            "[nn_npu] loaded gemm %lux%lu for %s: %s (%s, sha256 %s), kernel %s, M=%lu, mmul %s, tiles m/kl2/kl1/n %s/%s/%s/%s herd %s, %.3f s\n",
            (unsigned long)K, (unsigned long)N, op.c_str(), g->path.c_str(), method.c_str(), manifest_field(json, "sha256").c_str(),
            manifest_field(json, "kernel_name").c_str(), (unsigned long)g->m, manifest_field(json, "mmul").c_str(),
            manifest_field(json, "tile_m").c_str(), manifest_field(json, "tile_k_l2").c_str(),
            manifest_field(json, "tile_k_l1").c_str(), manifest_field(json, "tile_n").c_str(),
            manifest_field(json, "herd").c_str(), seconds_since(t0));
    return g;
}

}  // namespace

template <typename In, typename Out>
static void silu_mul_impl(const In *x, Out *o, uint64_t MN, uint64_t K) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:silu_mul");
    try {
        if (!g_silu_mul) {
            g_silu_mul = load_silu_mul();
        }
        elementwise_kernel_t &k = *g_silu_mul;
        const uint64_t total = MN * K;
        const uint64_t n = k.n;
        const uint64_t launches = (total + n - 1) / n;
        static bool warned_padding = false;
        if (total % n && !warned_padding) {
            fprintf(stderr, "[nn_npu] silu_mul: %lu elements (MN=%lu, K=%lu) is not a multiple of N=%lu; zero-padding the last launch\n",
                    (unsigned long)total, (unsigned long)MN, (unsigned long)K, (unsigned long)n);
            warned_padding = true;
        }

        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * n;
            const uint64_t count = std::min(n, total - begin);
            TRACE_SCOPE("launch");

            auto t0 = clock_type::now();
            // openfish row layout [y ‖ gate] -> kernel args (gate, up)
            TRACE_PUSH("ph:in");
            parallel_for(count, g_threads, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    const uint64_t e = begin + i;
                    const In *row = x + (e / K) * 2 * K;
                    const uint64_t col = e % K;
                    k.in0[i] = to_bf16(row[K + col]);
                    k.in1[i] = to_bf16(row[col]);
                }
            });
            if (count < n) {
                std::memset(k.in0 + count, 0, (n - count) * sizeof(uint16_t));
                std::memset(k.in1 + count, 0, (n - count) * sizeof(uint16_t));
            }
            TRACE_POP();
            TRACE_PUSH("ph:sync_to");
            k.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            k.bo_in1.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
            guard_arm(k.bo_out, k.out, n * sizeof(uint16_t));
            auto t1 = clock_type::now();

            launch_wait(k.run, "silu_mul");
            auto t2 = clock_type::now();

            TRACE_PUSH("ph:sync_from");
            k.bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            TRACE_POP();
            guard_wait(k.bo_out, k.out, n * sizeof(uint16_t), 2, k.stats);
            TRACE_PUSH("ph:out");
            parallel_for(count, g_threads, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    store_bf16(o[begin + i], k.out[i]);
                }
            });
            TRACE_POP();
            auto t3 = clock_type::now();

            k.stats.t_in += std::chrono::duration<double>(t1 - t0).count();
            k.stats.t_kernel += std::chrono::duration<double>(t2 - t1).count();
            k.stats.t_out += std::chrono::duration<double>(t3 - t2).count();
        }
        k.stats.calls += 1;
        k.stats.launches += launches;
        k.stats.elements += total;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("silu_mul_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

int npu_op_enabled(const char *op) {
    static const std::vector<std::string> ops = [] {
        std::vector<std::string> v;
        const char *env = std::getenv("OPENFISH_NPU_OPS");
        std::stringstream ss(env ? env : "");
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                v.push_back(item);
            }
        }
        std::string joined;
        for (const auto &o : v) {
            joined += (joined.empty() ? "" : ",") + o;
        }
        fprintf(stderr, "[nn_npu] ops on NPU: %s\n", joined.empty() ? "(none)" : joined.c_str());
        return v;
    }();
    return std::find(ops.begin(), ops.end(), op) != ops.end();
}

// The GEMM kernel for K x N from the op's artifact folder, the op's stats and its resident weight bound as arg 1
// (caller holds g_mutex).
static gemm_kernel_t &gemm_prepare(const char *op, const float *weight, uint64_t K, uint64_t N, npu_stats_t *&stats_out) {
    const std::string dir = gemm_dir(op);
    const std::string key = dir + "|" + std::to_string(K) + "x" + std::to_string(N);
    auto it = g_gemm.find(key);
    if (it == g_gemm.end()) {
        it = g_gemm.emplace(key, load_gemm(op, dir, K, N)).first;
    }
    gemm_kernel_t &g = *it->second;
    auto st = g_op_stats.find(op);
    if (st == g_op_stats.end()) {
        st = g_op_stats.emplace(op, npu_stats_t()).first;
        g_stats.emplace_back(op, &st->second);
    }
    npu_stats_t &stats = st->second;
    if (g.k != K || g.n != N) {
        throw std::runtime_error(std::string(op) + ": runtime shape " + std::to_string(K) + "x" + std::to_string(N) +
                                 " != compiled " + std::to_string(g.k) + "x" + std::to_string(g.n));
    }

    auto t0 = clock_type::now();
    auto w = g.weights.find(weight);
    if (w == g.weights.end() && g.method == "bfp16w") {
        // B[k, n] = weight[n, k].T rounded to bf16, then bfp16ebs8-packed, resident. Mantissas round to nearest (C7);
        // OPENFISH_NPU_BFP16_PACK=trunc packs like the example's pack_b_bfp16ebs8 (rounds toward -infinity).
        static const npu_bfp16::Rounding mode = [] {
            const char *e = std::getenv("OPENFISH_NPU_BFP16_PACK");
            const bool trunc = e && std::string(e) == "trunc";
            fprintf(stderr, "[nn_npu] bfp16 weight packing: %s\n", trunc ? "truncate (example)" : "round to nearest");
            return trunc ? npu_bfp16::Rounding::kTruncate : npu_bfp16::Rounding::kNearest;
        }();
        TRACE_SCOPE("setup:weights");
        std::vector<float> wr(K * N);
        parallel_for(K * N, g_threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) wr[i] = bf16_to_f32(f32_to_bf16(weight[i]));
        });
        // rope_a: weights [N, k_ext] = [weight | zeros], packed, then the two zero K chunks' exponent bytes marked
        // (1: rotate this column tile, 2: plain, 3: skip; real weights never pack to these exponents). Mantissas stay 0.
        const bool ropea = g.epilogue == "rope_a";
        const uint64_t KP = ropea ? g.k_ext : K;
        if (ropea) {
            if (g.k_ext != K + 2 * g.tile_k_l1) throw std::runtime_error("rope_a: manifest k_ext != K + 2 * tile_k_l1");
            std::vector<float> we(N * KP, 0.0f);
            for (uint64_t r = 0; r < N; ++r) std::memcpy(&we[r * KP], &wr[r * K], K * sizeof(float));
            wr.swap(we);
        }
        const uint64_t nb = N / g.tile_n;
        const uint64_t tb = npu_bfp16::tile_bytes(g.tile_n, g.tile_k_l1), kbs = KP / g.tile_k_l1;
        xrt::bo bo_b = xrt::ext::bo(g.device, nb * kbs * tb);
        uint8_t *b = bo_b.map<uint8_t *>();
        parallel_for(nb, std::min<int>(g_threads, (int)nb), [&](uint64_t lo, uint64_t hi) {
            npu_bfp16::pack_weight(wr.data(), N, KP, g.tile_n, g.tile_k_l1, b, lo, hi, mode);
        });
        if (g.b_pairs) {  // each tile's 72-byte blocks [n_b][k_b] -> [n_b / 2][k_b][n_b % 2]
            const uint64_t blk = 8 * npu_bfp16::kRecordBytes, nbt = g.tile_n / 8, kbt = g.tile_k_l1 / 8;
            if (nbt % 2 || tb != nbt * kbt * blk) throw std::runtime_error("b_pairs: tile shape");
            parallel_for(nb * kbs, g_threads, [&](uint64_t lo, uint64_t hi) {
                std::vector<uint8_t> tmp(tb);
                for (uint64_t t = lo; t < hi; ++t) {
                    uint8_t *tile = b + t * tb;
                    for (uint64_t n = 0; n < nbt; ++n)
                        for (uint64_t kk = 0; kk < kbt; ++kk)
                            std::memcpy(&tmp[(((n / 2) * kbt + kk) * 2 + n % 2) * blk], tile + (n * kbt + kk) * blk, blk);
                    std::memcpy(tile, tmp.data(), tb);
                }
            });
        }
        if (ropea) {
            for (uint64_t j = 0; j < nb; ++j) {
                uint8_t *rot = b + (j * kbs + K / g.tile_k_l1) * tb, *skip = rot + tb;
                for (uint64_t i = 0; i < tb; ++i) {
                    if ((rot[i] != 0 && i % npu_bfp16::kRecordBytes) || (skip[i] != 0 && i % npu_bfp16::kRecordBytes)) {
                        throw std::runtime_error("rope_a: marked K chunks have nonzero mantissas");
                    }
                }
                for (uint64_t i = 0; i < tb; i += npu_bfp16::kRecordBytes) {
                    rot[i] = j * g.tile_n < g.rope_cols ? 1 : 2;
                    skip[i] = 3;
                }
            }
        }
        bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        w = g.weights.emplace(weight, bo_b).first;
    }
    if (w == g.weights.end()) {
        // B[k, n] = weight[n, k].T, bf16, resident for the process lifetime
        TRACE_SCOPE("setup:weights");
        xrt::bo bo_b = xrt::ext::bo(g.device, K * N * sizeof(uint16_t));
        uint16_t *b = bo_b.map<uint16_t *>();
        parallel_for(K, g_threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) {
                for (uint64_t j = 0; j < N; ++j) {
                    b[i * N + j] = f32_to_bf16(weight[j * K + i]);
                }
            }
        });
        bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        w = g.weights.emplace(weight, bo_b).first;
    }
    g.run.set_arg(1, w->second);
    stats.t_in += seconds_since(t0);
    stats_out = &stats;
    return g;
}

// Bind the host-mapped A and C buffers (the zero-copy path rebinds them to shared buffers for its calls).
static void gemm_bind_host(gemm_kernel_t &g) {
    g.run.set_arg(0, g.bo_a);
    if (g.method == "bfp16w") {
        g.run.set_arg(2, g.bo_c16);
        return;
    }
    g.run.set_arg(2, g.bo_c32);
    if (g.method == "fused-cast") g.run.set_arg(3, g.bo_c16);
}

template <typename In, typename Out>
static void linear_impl(const char *op, const In *x, Out *out, const float *weight, uint64_t rows, uint64_t K, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE(npu_trace_name(op));
    try {
        npu_stats_t *sp = nullptr;
        gemm_kernel_t &g = gemm_prepare(op, weight, K, N, sp);
        npu_stats_t &stats = *sp;
        if (g.out_n != g.n || !g.epilogue.empty() || g.pack_out || g.a_bfp16) {
            throw std::runtime_error("GEMM with a fused epilogue or packed activations is only supported on the zero-copy path");
        }
        gemm_bind_host(g);

        const uint64_t m = g.m;
        const uint64_t launches = (rows + m - 1) / m;
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * m;
            const uint64_t count = std::min(m, rows - begin);
            TRACE_SCOPE("launch");

            auto t1 = clock_type::now();
            TRACE_PUSH("ph:in");
            parallel_for(count * K, g_threads, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t i = lo; i < hi; ++i) {
                    g.a[i] = to_bf16(x[begin * K + i]);
                }
            });
            if (count < m) {
                std::memset(g.a + count * K, 0, (m - count) * K * sizeof(uint16_t));
            }
            TRACE_POP();
            TRACE_PUSH("ph:sync_to");
            g.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
            // guard the output this call reads (the fp32 accumulator, or the bf16 result)
            if constexpr (std::is_same<Out, float>::value) {
                if (g.c32) guard_arm(g.bo_c32, g.c32, m * N * sizeof(float));
            } else {
                if (g.c16) guard_arm(g.bo_c16, g.c16, m * N * sizeof(uint16_t));
            }
            auto t2 = clock_type::now();

            launch_wait(g.run, op);
            auto t3 = clock_type::now();

            if constexpr (std::is_same<Out, float>::value) {
                if (!g.c32) {
                    throw std::runtime_error(std::string(op) + ": f32 output requested but the GEMM ELF is bfp16w "
                                             "(bf16 output only; unset OPENFISH_NPU_GEMM_OUT)");
                }
                TRACE_PUSH("ph:sync_from");
                g.bo_c32.sync(XCL_BO_SYNC_BO_FROM_DEVICE);  // fp32 accumulator
                TRACE_POP();
                guard_wait(g.bo_c32, g.c32, m * N * sizeof(float), 4, stats);
                TRACE_PUSH("ph:out");
                parallel_for(count * N, g_threads, [&](uint64_t lo, uint64_t hi) {
                    std::memcpy(out + begin * N + lo, g.c32 + lo, (hi - lo) * sizeof(float));
                });
                TRACE_POP();
            } else {
                if (!g.c16) {
                    throw std::runtime_error(std::string(op) + ": bf16 output requested but the GEMM ELF is f32-out "
                                             "(set OPENFISH_NPU_GEMM_OUT=f32)");
                }
                TRACE_PUSH("ph:sync_from");
                g.bo_c16.sync(XCL_BO_SYNC_BO_FROM_DEVICE);  // bf16 output of the cast launch
                TRACE_POP();
                guard_wait(g.bo_c16, g.c16, m * N * sizeof(uint16_t), 2, stats);
                TRACE_PUSH("ph:out");
                parallel_for(count * N, g_threads, [&](uint64_t lo, uint64_t hi) {
                    std::memcpy(out + begin * N + lo, g.c16 + lo, (hi - lo) * sizeof(uint16_t));
                });
                TRACE_POP();
            }
            auto t4 = clock_type::now();

            stats.t_in += std::chrono::duration<double>(t2 - t1).count();
            stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
            stats.t_out += std::chrono::duration<double>(t4 - t3).count();
        }
        stats.calls += 1;
        stats.launches += launches;
        stats.elements += rows * N;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("linear_npu(%s): %s", op, e.what());
        exit(EXIT_FAILURE);
    }
}

// ---- generic 3-buffer bf16 kernels (rmsnorm: X, W, Y; rope: src, lut, dst), manifest <name>.json in
// OPENFISH_NPU_ARTIFACTS with element counts a, b, c and rows-per-launch m.
namespace {

struct kernel3_t {
    std::string name;
    uint64_t m = 0, n = 0, a = 0, b = 0, c = 0;
    uint64_t lut_rows = 0;  // rope: the caller's LUT has lut_rows rows, repeated to fill b (manifest "lut_rows"); 0 = b
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context ctx;
    xrt::ext::kernel kernel;
    xrt::bo bo_a, bo_b, bo_c;
    uint16_t *pa = nullptr, *pb = nullptr, *pc = nullptr;
    shared_buf_t zc_a, zc_c;  // zero-copy path
    xrt::run run;
    const void *b_key = nullptr;  // host pointer whose contents are currently in bo_b
    inflight_t inf;

    kernel3_t(const std::string &nm, const std::string &dir, const std::string &json)
        : name(nm),
          m(std::stoull(manifest_field(json, "m"))),
          n(std::stoull(manifest_field(json, "n"))),
          a(std::stoull(manifest_field(json, "a"))),
          b(std::stoull(manifest_field(json, "b"))),
          c(std::stoull(manifest_field(json, "c"))),
          lut_rows(json.find("\"lut_rows\"") == std::string::npos ? 0 : std::stoull(manifest_field(json, "lut_rows"))),
          device(0),
          elf(dir + "/" + manifest_field(json, "file")),
          ctx(device, elf),
          kernel(ctx, manifest_field(json, "kernel_name")),
          bo_a(xrt::ext::bo(device, a * sizeof(uint16_t))),
          bo_b(xrt::ext::bo(device, b * sizeof(uint16_t))),
          bo_c(xrt::ext::bo(device, c * sizeof(uint16_t))),
          pa(bo_a.map<uint16_t *>()),
          pb(bo_b.map<uint16_t *>()),
          pc(bo_c.map<uint16_t *>()),
          run(kernel) {
        run.set_arg(0, bo_a);
        run.set_arg(1, bo_b);
        run.set_arg(2, bo_c);
    }
};

std::unordered_map<std::string, kernel3_t *> g_k3;

kernel3_t &get_kernel3(const std::string &name) {
    auto it = g_k3.find(name);
    if (it != g_k3.end()) {
        return *it->second;
    }
    const char *dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
    // per-op folder (experiments): OPENFISH_NPU_ARTIFACTS_<OP>, OP = the kernel name up to '_' (ROPE, RMSNORM)
    std::string op = name.substr(0, name.find('_'));
    for (auto &ch : op) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    const char *op_dir = std::getenv(("OPENFISH_NPU_ARTIFACTS_" + op).c_str());
    if (op_dir && *op_dir) {
        fprintf(stderr, "[nn_npu] %s from %s (OPENFISH_NPU_ARTIFACTS_%s)\n", name.c_str(), op_dir, op.c_str());
        dir = op_dir;
    }
    if (!dir) {
        throw std::runtime_error("OPENFISH_NPU_ARTIFACTS is not set");
    }
    TRACE_SCOPE("setup:load");
    const std::string json = read_file(std::string(dir) + "/" + name + ".json");
    init_common();
    auto *k = new kernel3_t(name, dir, json);
    fprintf(stderr, "[nn_npu] loaded %s: %s/%s (sha256 %s), kernel %s, m=%lu n=%lu\n", name.c_str(), dir,
            manifest_field(json, "file").c_str(), manifest_field(json, "sha256").c_str(),
            manifest_field(json, "kernel_name").c_str(), (unsigned long)k->m, (unsigned long)k->n);
    return *g_k3.emplace(name, k).first->second;
}

npu_stats_t &op_stats(const char *op) {
    auto st = g_op_stats.find(op);
    if (st == g_op_stats.end()) {
        st = g_op_stats.emplace(op, npu_stats_t()).first;
        g_stats.emplace_back(op, &st->second);
    }
    return st->second;
}

// Row-chunked launch: x[rows, n] -> y[rows, n]; buffer b holds `bconst` (b elements), uploaded when it changes.
// Upload buffer b (`bconst`, b elements) when it changes.
void rows_upload_b(kernel3_t &k, npu_stats_t &stats, const float *bconst) {
    auto t0 = clock_type::now();
    if (k.b_key != bconst) {
        TRACE_SCOPE("setup:weights");  // every call for rmsnorm (each layer has its own norm weight)
        const uint64_t period = k.lut_rows ? k.lut_rows * k.n : k.b;  // rope with lut_rows: repeat the caller's LUT
        parallel_for(k.b, g_threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) k.pb[i] = f32_to_bf16(bconst[i % period]);
        });
        k.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        k.b_key = bconst;
    }
    stats.t_in += seconds_since(t0);
}

template <typename In, typename Out>
void run_rows(kernel3_t &k, npu_stats_t &stats, const In *x, Out *y, uint64_t rows, const float *bconst) {
    rows_upload_b(k, stats, bconst);
    const uint64_t launches = (rows + k.m - 1) / k.m;
    for (uint64_t l = 0; l < launches; ++l) {
        const uint64_t begin = l * k.m;
        const uint64_t count = std::min(k.m, rows - begin);
        TRACE_SCOPE("launch");
        auto t1 = clock_type::now();
        TRACE_PUSH("ph:in");
        parallel_for(count * k.n, g_threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) k.pa[i] = to_bf16(x[begin * k.n + i]);
        });
        if (count < k.m) std::memset(k.pa + count * k.n, 0, (k.m - count) * k.n * sizeof(uint16_t));
        TRACE_POP();
        TRACE_PUSH("ph:sync_to");
        k.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        TRACE_POP();
        guard_arm(k.bo_c, k.pc, k.m * k.n * sizeof(uint16_t));
        auto t2 = clock_type::now();
        launch_wait(k.run, k.name);
        auto t3 = clock_type::now();
        TRACE_PUSH("ph:sync_from");
        k.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        TRACE_POP();
        guard_wait(k.bo_c, k.pc, k.m * k.n * sizeof(uint16_t), 2, stats);
        TRACE_PUSH("ph:out");
        parallel_for(count * k.n, g_threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) store_bf16(y[begin * k.n + i], k.pc[i]);
        });
        TRACE_POP();
        auto t4 = clock_type::now();
        stats.t_in += std::chrono::duration<double>(t2 - t1).count();
        stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
        stats.t_out += std::chrono::duration<double>(t4 - t3).count();
    }
    stats.calls += 1;
    stats.launches += launches;
    stats.elements += rows * k.n;
}

}  // namespace

template <typename T>
static void rmsnorm_impl(const T *x, const float *weight, T *y, uint64_t rows, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rmsnorm");
    try {
        kernel3_t &k = get_kernel3("rmsnorm_n" + std::to_string(N));
        if (k.n != N || k.b != N) throw std::runtime_error("rmsnorm shape mismatch");
        run_rows(k, op_stats("rmsnorm"), x, y, rows, weight);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rmsnorm_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

template <typename T>
static void rope_impl(const T *x, const float *lut, T *y, uint64_t rows, uint64_t head_dim) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rope");
    try {
        kernel3_t &k = get_kernel3("rope_d" + std::to_string(head_dim));
        // the LUT repeats every lut_rows rows (default: every m rows); launches start at multiples of m
        const uint64_t period = k.lut_rows ? k.lut_rows : k.m;
        if (k.n != head_dim || k.m % period || rows % period) {
            throw std::runtime_error("rope: rows " + std::to_string(rows) + " not a multiple of the LUT period " +
                                     std::to_string(period) + " (compiled m " + std::to_string(k.m) + ")");
        }
        run_rows(k, op_stats("rope"), x, y, rows, lut);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rope_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// ---- generic 1-D bf16 elementwise kernels (air.api examples: axpy = (x, y, out), silu = (x, out)), manifest
// <name>.json in OPENFISH_NPU_ARTIFACTS with n elements per launch and the number of inputs.
namespace {

struct eltwise_kernel_t {
    std::string name, json;
    uint64_t n = 0;
    int inputs = 0;
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context ctx;
    xrt::ext::kernel kernel;
    xrt::bo bo_in[2], bo_out;
    uint16_t *in[2] = {nullptr, nullptr}, *out = nullptr;
    shared_buf_t zc_in[2], zc_out;  // zero-copy path
    xrt::run run;

    eltwise_kernel_t(const std::string &nm, const std::string &dir, const std::string &js)
        : name(nm),
          json(js),
          n(std::stoull(manifest_field(js, "n"))),
          inputs(std::stoi(manifest_field(js, "inputs"))),
          device(0),
          elf(dir + "/" + manifest_field(js, "file")),
          ctx(device, elf),
          kernel(ctx, manifest_field(js, "kernel_name")),
          run(kernel) {
        if (inputs < 1 || inputs > 2) throw std::runtime_error(nm + ": manifest inputs must be 1 or 2");
        for (int i = 0; i < inputs; ++i) {
            bo_in[i] = xrt::ext::bo(device, n * sizeof(uint16_t));
            in[i] = bo_in[i].map<uint16_t *>();
            run.set_arg(i, bo_in[i]);
        }
        bo_out = xrt::ext::bo(device, n * sizeof(uint16_t));
        out = bo_out.map<uint16_t *>();
        run.set_arg(inputs, bo_out);
    }
};

std::unordered_map<std::string, eltwise_kernel_t *> g_ew;

eltwise_kernel_t &get_eltwise(const std::string &name) {
    auto it = g_ew.find(name);
    if (it != g_ew.end()) {
        return *it->second;
    }
    const char *dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
    if (!dir) {
        throw std::runtime_error("OPENFISH_NPU_ARTIFACTS is not set");
    }
    TRACE_SCOPE("setup:load");
    const std::string json = read_file(std::string(dir) + "/" + name + ".json");
    init_common();
    auto *k = new eltwise_kernel_t(name, dir, json);
    fprintf(stderr, "[nn_npu] loaded %s: %s/%s (sha256 %s), kernel %s, n=%lu, inputs %d\n", name.c_str(), dir,
            manifest_field(json, "file").c_str(), manifest_field(json, "sha256").c_str(),
            manifest_field(json, "kernel_name").c_str(), (unsigned long)k->n, k->inputs);
    return *g_ew.emplace(name, k).first->second;
}

// out[i] = f(a[i][, b[i]]) over total elements, n per launch, the last launch zero-padded.
void run_eltwise(eltwise_kernel_t &k, npu_stats_t &stats, const uint16_t *a, const uint16_t *b, uint16_t *o, uint64_t total) {
    const uint16_t *src[2] = {a, b};
    const uint64_t launches = (total + k.n - 1) / k.n;
    for (uint64_t l = 0; l < launches; ++l) {
        const uint64_t begin = l * k.n;
        const uint64_t count = std::min(k.n, total - begin);
        TRACE_SCOPE("launch");
        auto t0 = clock_type::now();
        for (int i = 0; i < k.inputs; ++i) {
            TRACE_PUSH("ph:in");
            parallel_for(count, g_threads, [&](uint64_t lo, uint64_t hi) {
                std::memcpy(k.in[i] + lo, src[i] + begin + lo, (hi - lo) * sizeof(uint16_t));
            });
            if (count < k.n) std::memset(k.in[i] + count, 0, (k.n - count) * sizeof(uint16_t));
            TRACE_POP();
            TRACE_PUSH("ph:sync_to");
            k.bo_in[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
        }
        guard_arm(k.bo_out, k.out, k.n * sizeof(uint16_t));
        auto t1 = clock_type::now();
        launch_wait(k.run, k.name);
        auto t2 = clock_type::now();
        TRACE_PUSH("ph:sync_from");
        k.bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        TRACE_POP();
        guard_wait(k.bo_out, k.out, k.n * sizeof(uint16_t), 2, stats);
        TRACE_PUSH("ph:out");
        parallel_for(count, g_threads, [&](uint64_t lo, uint64_t hi) {
            std::memcpy(o + begin + lo, k.out + lo, (hi - lo) * sizeof(uint16_t));
        });
        TRACE_POP();
        auto t3 = clock_type::now();
        stats.t_in += std::chrono::duration<double>(t1 - t0).count();
        stats.t_kernel += std::chrono::duration<double>(t2 - t1).count();
        stats.t_out += std::chrono::duration<double>(t3 - t2).count();
    }
    stats.calls += 1;
    stats.launches += launches;
    stats.elements += total;
}

// ---- fused RMSNorm -> Q/K/V GEMMs -> RoPE(Q, K) (mlir-air llms rms_gemms_rope_multi, 13 args, m rows per launch):
//   0 x_in[m,d] 1 norm_w[d] 2 normed[m,d] 3 wq[d,d] 4 q 5 wk[d,d] 6 k 7 wv[d,d] 8 v 9 lut_q[m*d] 10 lut_k 11 q_roped 12 k_roped
// Weights (B = W.T per q/k/v slice of wqkv) and the norm weight are bf16-resident per host pointer; the LUT rows
// for positions t0..t0+m-1 are one buffer per t0 (rows of a launch never straddle a chunk: T % m == 0).
struct rqr_kernel_t {
    uint64_t m = 0, d = 0, heads = 0, hd = 0;
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context ctx;
    xrt::ext::kernel kernel;
    xrt::bo bo[13];
    uint16_t *p[13] = {};
    shared_buf_t zc[13];  // zero-copy path: args 0 (x) and the outputs read back (2, 8, 11, 12)
    xrt::run run;
    std::unordered_map<const float *, std::vector<xrt::bo>> wqkv;
    std::unordered_map<const float *, xrt::bo> normw;
    const float *lut_key = nullptr;
    uint64_t lut_T = 0;
    std::vector<xrt::bo> luts;

    rqr_kernel_t(const std::string &dir, const std::string &json)
        : m(std::stoull(manifest_field(json, "m"))),
          d(std::stoull(manifest_field(json, "n"))),
          heads(std::stoull(manifest_field(json, "heads"))),
          hd(std::stoull(manifest_field(json, "head_dim"))),
          device(0),
          elf(dir + "/" + manifest_field(json, "file")),
          ctx(device, elf),
          kernel(ctx, manifest_field(json, "kernel_name")),
          run(kernel) {
        if (std::stoi(manifest_field(json, "nargs")) != 13 || heads * hd != d) {
            throw std::runtime_error("rms_qkv_rope manifest: expected 13 args and heads*head_dim == n");
        }
        for (int i : {0, 2, 4, 6, 8, 11, 12}) {
            bo[i] = xrt::ext::bo(device, m * d * sizeof(uint16_t));
            p[i] = bo[i].map<uint16_t *>();
            run.set_arg(i, bo[i]);
        }
    }
};

rqr_kernel_t *g_rqr = nullptr;

xrt::bo bf16_bo(xrt::device &dev, uint64_t n, const std::function<float(uint64_t)> &val) {
    xrt::bo b = xrt::ext::bo(dev, n * sizeof(uint16_t));
    uint16_t *ptr = b.map<uint16_t *>();
    parallel_for(n, g_threads, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t i = lo; i < hi; ++i) ptr[i] = f32_to_bf16(val(i));
    });
    b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return b;
}

}  // namespace

// The axpy kernel, checked against alpha: the kernel holds alpha as a bf16 constant, so the caller's alpha must round
// to the same bf16 value (SUP's deepnorm alpha is 2.4494897 in fp32 and 2.449219 in the iGPU's fp16 model; both are
// bf16 2.453125). Caller holds g_mutex.
static eltwise_kernel_t &axpy_kernel(float alpha) {
    eltwise_kernel_t &k = get_eltwise("axpy");
    const float compiled = std::stof(manifest_field(k.json, "alpha"));
    if (k.inputs != 2 || f32_to_bf16(compiled) != f32_to_bf16(alpha)) {
        throw std::runtime_error("alpha " + std::to_string(alpha) + " does not round to the compiled bf16 alpha " +
                                 std::to_string(compiled));
    }
    return k;
}

void axpy_npu_bf16(float alpha, const uint16_t *x, const uint16_t *y, uint16_t *out, uint64_t n) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:residual");
    try {
        eltwise_kernel_t &k = axpy_kernel(alpha);
        run_eltwise(k, op_stats("residual"), x, y, out, n);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("axpy_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

void silu_npu_bf16(const uint16_t *x, uint16_t *out, uint64_t n) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:swish");
    try {
        eltwise_kernel_t &k = get_eltwise("silu");
        if (k.inputs != 1) throw std::runtime_error("silu manifest: expected 1 input");
        run_eltwise(k, op_stats("swish"), x, nullptr, out, n);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("silu_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// The fused kernel with this call's LUTs, norm weight and q/k/v weights bound (caller holds g_mutex).
static rqr_kernel_t &rqr_prepare(const float *norm_w, const float *wqkv, const float *lut, uint64_t rows, uint64_t T,
                                 npu_stats_t *&stats_out) {
    if (!g_rqr) {
        TRACE_SCOPE("setup:load");
        const char *dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
        if (!dir) throw std::runtime_error("OPENFISH_NPU_ARTIFACTS is not set");
        const std::string json = read_file(std::string(dir) + "/rms_qkv_rope.json");
        init_common();
        g_rqr = new rqr_kernel_t(dir, json);
        fprintf(stderr, "[nn_npu] loaded rms_qkv_rope: %s/%s (sha256 %s), kernel %s, m=%lu d=%lu heads=%lu, gemm %s\n", dir,
                manifest_field(json, "file").c_str(), manifest_field(json, "sha256").c_str(),
                manifest_field(json, "kernel_name").c_str(), (unsigned long)g_rqr->m, (unsigned long)g_rqr->d,
                (unsigned long)g_rqr->heads, manifest_field(json, "gemm_method").c_str());
    }
    rqr_kernel_t &k = *g_rqr;
    npu_stats_t &stats = op_stats("rms_qkv_rope");
    const uint64_t m = k.m, d = k.d;
    if (T % m || rows % T) {
        throw std::runtime_error("T " + std::to_string(T) + " must be a multiple of the compiled rows " +
                                 std::to_string(m) + " and rows a multiple of T");
    }
    auto t0 = clock_type::now();
    if (k.lut_key != lut || k.lut_T != T) {
        TRACE_SCOPE("setup:weights");
        k.luts.clear();
        const uint64_t per = m * d;  // m positions x heads rows x head_dim
        for (uint64_t t = 0; t < T; t += m) {
            const float *src = lut + t * d;
            k.luts.push_back(bf16_bo(k.device, per, [&](uint64_t i) { return src[i]; }));
        }
        k.lut_key = lut;
        k.lut_T = T;
    }
    auto nw = k.normw.find(norm_w);
    if (nw == k.normw.end()) {
        TRACE_SCOPE("setup:weights");
        nw = k.normw.emplace(norm_w, bf16_bo(k.device, d, [&](uint64_t i) { return norm_w[i]; })).first;
    }
    auto w = k.wqkv.find(wqkv);
    if (w == k.wqkv.end()) {
        TRACE_SCOPE("setup:weights");
        std::vector<xrt::bo> v;
        for (uint64_t sl = 0; sl < 3; ++sl) {  // B[e, j] = W[sl*d + j, e]
            const float *ws = wqkv + sl * d * d;
            v.push_back(bf16_bo(k.device, d * d, [&](uint64_t i) { return ws[(i % d) * d + i / d]; }));
        }
        w = k.wqkv.emplace(wqkv, std::move(v)).first;
    }
    k.run.set_arg(1, nw->second);
    k.run.set_arg(3, w->second[0]);
    k.run.set_arg(5, w->second[1]);
    k.run.set_arg(7, w->second[2]);
    stats.t_in += seconds_since(t0);
    stats_out = &stats;
    return k;
}

// Bind the host-mapped activation buffers (the zero-copy path rebinds them for its calls).
static void rqr_bind_host(rqr_kernel_t &k) {
    for (int i : {0, 2, 4, 6, 8, 11, 12}) k.run.set_arg(i, k.bo[i]);
}

void rms_qkv_rope_npu_bf16(const uint16_t *x, const float *norm_w, const float *wqkv, const float *lut, uint16_t *normed,
                           uint16_t *qkv, uint64_t rows, uint64_t T) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rms_qkv_rope");
    try {
        npu_stats_t *sp = nullptr;
        rqr_kernel_t &k = rqr_prepare(norm_w, wqkv, lut, rows, T, sp);
        npu_stats_t &stats = *sp;
        rqr_bind_host(k);
        const uint64_t m = k.m, d = k.d;
        const uint64_t launches = rows / m;
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * m;
            TRACE_SCOPE("launch");
            auto t1 = clock_type::now();
            TRACE_PUSH("ph:in");
            const xrt::bo &lb = k.luts[(begin % T) / m];
            k.run.set_arg(9, lb);
            k.run.set_arg(10, lb);
            parallel_for(m * d, g_threads, [&](uint64_t lo, uint64_t hi) {
                std::memcpy(k.p[0] + lo, x + begin * d + lo, (hi - lo) * sizeof(uint16_t));
            });
            TRACE_POP();
            TRACE_PUSH("ph:sync_to");
            k.bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
            for (int i : {2, 11, 12, 8}) guard_arm(k.bo[i], k.p[i], m * d * sizeof(uint16_t));
            auto t2 = clock_type::now();
            launch_wait(k.run, "rms_qkv_rope");
            auto t3 = clock_type::now();
            for (int i : {2, 11, 12, 8}) {
                TRACE_PUSH("ph:sync_from");
                k.bo[i].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                TRACE_POP();
                guard_wait(k.bo[i], k.p[i], m * d * sizeof(uint16_t), 2, stats);
            }
            TRACE_PUSH("ph:out");
            parallel_for(m, g_threads, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t r = lo; r < hi; ++r) {
                    const uint64_t row = begin + r;
                    std::memcpy(normed + row * d, k.p[2] + r * d, d * sizeof(uint16_t));
                    std::memcpy(qkv + row * 3 * d, k.p[11] + r * d, d * sizeof(uint16_t));
                    std::memcpy(qkv + row * 3 * d + d, k.p[12] + r * d, d * sizeof(uint16_t));
                    std::memcpy(qkv + row * 3 * d + 2 * d, k.p[8] + r * d, d * sizeof(uint16_t));
                }
            });
            TRACE_POP();
            auto t4 = clock_type::now();
            stats.t_in += std::chrono::duration<double>(t2 - t1).count();
            stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
            stats.t_out += std::chrono::duration<double>(t4 - t3).count();
        }
        stats.calls += 1;
        stats.launches += launches;
        stats.elements += rows * d;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rms_qkv_rope_npu: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// float32 host I/O (CPU build) and bf16 host I/O (iGPU build: tensors cast fp16 -> bf16 on the GPU)
// ---- zero-copy iGPU <-> NPU (porting_targets.md B1): device-pointer variants of the NPU ops. Inputs and outputs are
// iGPU memory; per launch the iGPU copies the launch's rows into the kernel's shared input buffer and the result out of
// its shared output buffer (device-to-device), so nothing passes through host memory. Enabled per op by
// OPENFISH_NPU_ZEROCOPY (comma list or "all"); rocm=1 npu=1 builds only.

// Output columns of op's K x N GEMM kernel: the manifest's "out_n" (a fused epilogue, e.g. fc1 + silu_mul writes
// N / 2), else N. Reads the manifest only; the kernel is loaded on first use as usual.
uint64_t npu_gemm_out_n(const char *op, uint64_t K, uint64_t N) {
    try {
        std::lock_guard<std::mutex> guard(g_mutex);
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        if (json.find("\"out_n\"") == std::string::npos) return N;
        const uint64_t on = std::stoull(manifest_field(json, "out_n"));
        static std::unordered_map<std::string, bool> told;
        if (!told[op]) {
            fprintf(stderr, "[nn_npu] %s: GEMM %lux%lu has a fused epilogue (%s), output %lu columns\n", op,
                    (unsigned long)K, (unsigned long)N,
                    json.find("\"epilogue\"") == std::string::npos ? "?" : manifest_field(json, "epilogue").c_str(),
                    (unsigned long)on);
            told[op] = true;
        }
        return on;
    } catch (const std::exception &e) {
        return N;  // no manifest: the GEMM call reports the real error
    }
}

// rope_a: op's K x N GEMM kernel has the rope epilogue (wqkv + rope): returns its table rows (lut_rows), else 0.
uint64_t npu_gemm_rope_rows(const char *op, uint64_t K, uint64_t N) {
    try {
        std::lock_guard<std::mutex> guard(g_mutex);
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        if (json.find("\"epilogue\"") == std::string::npos || manifest_field(json, "epilogue") != "rope_a") return 0;
        const uint64_t rows = std::stoull(manifest_field(json, "lut_rows"));
        static std::unordered_map<std::string, bool> told;
        if (!told[op]) {
            fprintf(stderr, "[nn_npu] %s: GEMM %lux%lu has the rope epilogue (rope_a: table in A, %lu rows, columns < %s rotated)\n",
                    op, (unsigned long)K, (unsigned long)N, (unsigned long)rows, manifest_field(json, "rope_cols").c_str());
            told[op] = true;
        }
        return rows;
    } catch (const std::exception &e) {
        return 0;
    }
}

// Packed activations (experimental/gemm_bfp16w_pa): bit 1 = op's GEMM writes bfp16 A tiles for the next GEMM
// (manifest pack_out), bit 2 = it reads them (a_bfp16); 0 = plain bf16 or no manifest.
int npu_gemm_packed(const char *op, uint64_t K, uint64_t N) {
    try {
        std::lock_guard<std::mutex> guard(g_mutex);
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        const int f = (json.find("\"pack_out\"") != std::string::npos ? 1 : 0) |
                      (json.find("\"a_bfp16\"") != std::string::npos ? 2 : 0);
        static std::unordered_map<std::string, bool> told;
        if (f && !told[op]) {
            fprintf(stderr, "[nn_npu] %s: GEMM %lux%lu %s packed bfp16 activations\n", op, (unsigned long)K,
                    (unsigned long)N, f & 1 ? "writes" : "reads");
            told[op] = true;
        }
        return f;
    } catch (const std::exception &e) {
        return 0;
    }
}

// I part 2: blocks per row group of op's row-group packed A (manifest a_rg_blocks; a_rg * 9 bytes per row), else 0.
uint64_t npu_gemm_a_rg(const char *op, uint64_t K, uint64_t N) {
    try {
        std::lock_guard<std::mutex> guard(g_mutex);
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        if (json.find("\"a_rg_blocks\"") == std::string::npos) return 0;
        const uint64_t v = std::stoull(manifest_field(json, "a_rg_blocks"));
        static std::unordered_map<std::string, bool> told;
        if (!told[op]) {
            fprintf(stderr, "[nn_npu] %s: GEMM %lux%lu reads row-group packed A (%lu blocks per row group)\n", op,
                    (unsigned long)K, (unsigned long)N, (unsigned long)v);
            told[op] = true;
        }
        return v;
    } catch (const std::exception &e) {
        return 0;
    }
}

// J: op's K x N GEMM reads conv windows from X (manifest conv_x): fills {tpad, c, s, tout, m} and returns 1, else 0.
int npu_gemm_conv_x(const char *op, uint64_t K, uint64_t N, uint64_t *geom) {
    try {
        std::lock_guard<std::mutex> guard(g_mutex);
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        if (json.find("\"conv_x\"") == std::string::npos) return 0;
        unsigned long v[4];
        if (std::sscanf(manifest_field(json, "conv_x").c_str(), "%lux%lux%lux%lu", &v[0], &v[1], &v[2], &v[3]) != 4) return 0;
        for (int i = 0; i < 4; ++i) geom[i] = v[i];
        geom[4] = std::stoull(manifest_field(json, "m"));
        return 1;
    } catch (const std::exception &e) {
        return 0;
    }
}

// rope_a: the [rows, cols] fp32 table of [cos | sin] (row = position) for op's fused GEMM, kept as bf16. Set before the
// first call; written into the kernel's shared A' buffer once.
std::unordered_map<std::string, std::vector<uint16_t>> g_rope_tables;
void npu_gemm_set_rope_table(const char *op, const float *table, uint64_t rows, uint64_t cols) {
    std::lock_guard<std::mutex> guard(g_mutex);
    auto &t = g_rope_tables[op];
    if (!t.empty()) return;
    t.resize(rows * cols + 2);
    t[0] = (uint16_t)rows;  // header: rows, cols (both < 65536)
    t[1] = (uint16_t)cols;
    for (uint64_t i = 0; i < rows * cols; ++i) t[2 + i] = f32_to_bf16(table[i]);
}

int npu_zerocopy_enabled(const char *op) {
    static const std::vector<std::string> ops = [] {
        std::vector<std::string> v;
        const char *env = std::getenv("OPENFISH_NPU_ZEROCOPY");
        std::stringstream ss(env ? env : "");
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) v.push_back(item);
        }
#ifdef HAVE_ROCM
        if (!v.empty()) fprintf(stderr, "[nn_npu] zero-copy iGPU<->NPU for: %s\n", env);
#else
        if (!v.empty()) fprintf(stderr, "[nn_npu] OPENFISH_NPU_ZEROCOPY ignored: not a rocm=1 build\n");
        v.clear();
#endif
        return v;
    }();
    return std::find(ops.begin(), ops.end(), "all") != ops.end() || std::find(ops.begin(), ops.end(), op) != ops.end();
}

#ifdef HAVE_ROCM
namespace {

void shared_ensure(shared_buf_t &s, xrt::device &device, uint64_t bytes) {
    if (s.dptr) {
        if (s.bytes < bytes) throw std::runtime_error("zero-copy buffer too small");
        return;
    }
    TRACE_SCOPE("setup:alloc");
    int fd = -1;
    if (hip_shared_alloc(bytes, &s.dptr, &fd) != 0) {
        throw std::runtime_error("zero-copy: iGPU allocation / dma-buf export failed");
    }
    s.bo = xrt::bo(device, xrt::pid_type{getpid()}, static_cast<xrt::bo::export_handle>(fd));
    s.bytes = bytes;
}

uint8_t *bytes_at(const shared_buf_t &s, uint64_t off) { return static_cast<uint8_t *>(s.dptr) + off; }

// L (chain NPU buffers): tensors that live in NPU-visible iGPU memory. The caller (TxModel) allocates NPU -> NPU
// hand-offs here (npu_shared_alloc); an op whose input or output rows lie inside a live entry binds an XRT sub-buffer
// of it for that launch instead of copying through its own staging buffer. One whole-allocation import per entry: HIP
// exports a sub-range as the whole allocation, XRT sub-buffers work (test/subrange_bo_test.cpp, 12-25). Entries are
// kept and reused by size (best fit within 2x); a freed entry can be handed out again at once because every NPU launch
// waits for queued iGPU work first (hip_sync) and iGPU work is ordered on one stream.
struct pool_entry_t {
    shared_buf_t buf;
    bool in_use = false;
};
std::mutex g_pool_mutex;
std::vector<std::unique_ptr<pool_entry_t>> g_pool;
uint64_t g_pool_bytes = 0;

void *pool_alloc(uint64_t bytes) {
    static xrt::device device(0);
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    pool_entry_t *best = nullptr;
    for (auto &e : g_pool) {
        if (!e->in_use && e->buf.bytes >= bytes && e->buf.bytes <= 2 * bytes && (!best || e->buf.bytes < best->buf.bytes)) {
            best = e.get();
        }
    }
    if (!best) {
        g_pool.push_back(std::make_unique<pool_entry_t>());
        best = g_pool.back().get();
        shared_ensure(best->buf, device, bytes);
        g_pool_bytes += bytes;
        if (std::getenv("OPENFISH_NPU_POOL_VERBOSE")) {
            fprintf(stderr, "[nn_npu] pool: +%.1f MB (%zu entries, %.1f MB)\n", bytes / 1e6, g_pool.size(), g_pool_bytes / 1e6);
        }
    }
    best->in_use = true;
    return best->buf.dptr;
}

void pool_free(void *p) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    for (auto &e : g_pool) {
        if (e->buf.dptr == p) {
            e->in_use = false;
            return;
        }
    }
    fprintf(stderr, "[nn_npu] pool: free of a pointer it did not hand out\n");
}

// [p, p + bytes) as a sub-buffer of the live pool entry holding it; false if it is not pool memory, runs past the
// entry, or is not page-aligned (then the caller copies as before).
bool pool_view(const void *p, uint64_t bytes, shared_buf_t *view) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    const uint8_t *q = static_cast<const uint8_t *>(p);
    for (auto &e : g_pool) {
        const uint8_t *base = static_cast<const uint8_t *>(e->buf.dptr);
        if (!e->in_use || q < base || q + bytes > base + e->buf.bytes) continue;
        const uint64_t off = q - base;
        if (off % 4096) return false;
        if (view) {
            view->dptr = const_cast<uint8_t *>(q);
            view->bytes = bytes;
            view->bo = xrt::bo(e->buf.bo, bytes, off);
        }
        return true;
    }
    return false;
}
bool pool_view(const void *p, uint64_t bytes, shared_buf_t &view) { return pool_view(p, bytes, &view); }

// Stale-output guard for shared outputs: the iGPU writes the marker (async, before the launch's hip_sync) and, after
// the launch, reads every output's tail back in one sync.
void guard_arm_dev(shared_buf_t &s, uint64_t bytes) {
    if (!guard_on()) return;
    TRACE_SCOPE("ph:guard_arm");
    const uint64_t g = std::min(bytes, kGuardBytes);
    hip_memset_async(bytes_at(s, bytes - g), 0xFF, g);
}

void guard_wait_dev(const std::vector<shared_buf_t *> &bufs, uint64_t bytes, uint64_t elem_bytes, npu_stats_t &stats) {
    if (!guard_on()) return;
    TRACE_SCOPE("ph:guard");
    const uint64_t g = std::min(bytes, kGuardBytes), off = bytes - g;
    static std::vector<uint8_t> tails;
    tails.resize(bufs.size() * g);
    size_t i = 0;
    for (shared_buf_t *s : bufs) hip_copy_async(tails.data() + g * i++, bytes_at(*s, off), g);
    hip_sync();
    i = 0;
    for (shared_buf_t *s : bufs) {
        uint8_t *tail = tails.data() + g * i++;
        if (!guard_marked(tail, g, elem_bytes)) continue;
        auto t0 = clock_type::now();
        stats.guard_retried += 1;
        while (guard_marked(tail, g, elem_bytes)) {
            if (seconds_since(t0) > kGuardTimeout) {
                stats.guard_timeouts += 1;
                break;
            }
            s->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, g, off);
            hip_copy_async(tail, bytes_at(*s, off), g);
            hip_sync();
            stats.guard_polls += 1;
        }
        stats.guard_wait += seconds_since(t0);
    }
}

bool inflight_on() {
    static const bool on = [] {
        const char *e = std::getenv("OPENFISH_NPU_INFLIGHT");
        const bool v = e && std::string(e) == "1";
        if (v) fprintf(stderr, "[nn_npu] in-flight launches: on (OPENFISH_NPU_INFLIGHT=1)\n");
        return v;
    }();
    return on;
}

// Approach 5 (experimental/launch_overhead): OPENFISH_NPU_BO_SYNC=0 skips the per-launch bo.sync of in-flight inputs
// and outputs (pool / staging memory is written and read by the iGPU and the NPU only, never through a CPU mapping).
// Combine with OPENFISH_NPU_GUARD=0 to drop the stale-output check too; with the guard on, its counters show whether
// any output tail was still stale without the syncs.
bool inflight_bo_sync() {
    static const bool on = [] {
        const char *e = std::getenv("OPENFISH_NPU_BO_SYNC");
        const bool v = !(e && std::string(e) == "0");
        if (!v) fprintf(stderr, "[nn_npu] in-flight BO syncs: off (OPENFISH_NPU_BO_SYNC=0)\n");
        return v;
    }();
    return on;
}

// Staging of at least `bytes` from the pool; true if it was (re)allocated (new memory).
bool inflight_staging(void *&p, uint64_t &have, uint64_t bytes) {
    if (p && have >= bytes) return false;
    if (p) pool_free(p);
    p = pool_alloc(bytes);
    have = bytes;
    return true;
}

// The cached run for input range [a, a + a_bytes) and output range [c, c + c_bytes) (both pool memory); created
// (arguments unset) on first use.
inflight_run_t &inflight_get(inflight_t &inf, xrt::ext::kernel &kernel, const void *a, uint64_t a_bytes, const void *c,
                             uint64_t c_bytes, npu_stats_t &stats, bool &created) {
    const auto key = std::make_pair(a, c);
    auto it = inf.runs.find(key);
    created = it == inf.runs.end();
    if (!created) return *it->second;
    auto r = std::make_unique<inflight_run_t>();
    if (!pool_view(a, a_bytes, r->a) || !pool_view(c, c_bytes, r->c)) {
        throw std::runtime_error("in-flight: launch range not in pool memory");
    }
    r->run = xrt::run(kernel);
    stats.inflight_new += 1;
    return *inf.runs.emplace(key, std::move(r)).first->second;
}

// Start every launch (its input synced right before its start), wait them in order (each output synced after its
// wait), then one stale-output guard check over every launch's output tail (armed by the caller before its hip_sync).
// The trace's "ph:npu_run" covers the whole span, syncs included (they overlap the NPU running earlier launches).
void inflight_start(const std::vector<inflight_run_t *> &rs) {
    const bool sync = inflight_bo_sync();
    for (inflight_run_t *r : rs) {
        if (sync) r->a.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        r->run.start();
    }
}
void inflight_wait(const std::vector<inflight_run_t *> &rs, const std::string &what) {
    const bool sync = inflight_bo_sync();
    for (inflight_run_t *r : rs) {
        if (r->run.wait2(std::chrono::milliseconds(60000)) == std::cv_status::timeout) {
            throw std::runtime_error(what + " launch timed out after 60 s");
        }
        if (sync) r->c.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    }
}
void inflight_guard(const std::vector<inflight_run_t *> &rs, uint64_t c_bytes, uint64_t elem_bytes, npu_stats_t &stats) {
    std::vector<shared_buf_t *> outs;
    for (inflight_run_t *r : rs) outs.push_back(&r->c);
    guard_wait_dev(outs, c_bytes, elem_bytes, stats);
    stats.inflight += rs.size();
}
void inflight_execute(const std::vector<inflight_run_t *> &rs, uint64_t c_bytes, uint64_t elem_bytes, const std::string &what,
                      npu_stats_t &stats) {
    {
        TRACE_SCOPE("ph:npu_run");
        inflight_start(rs);
        inflight_wait(rs, what);
    }
    inflight_guard(rs, c_bytes, elem_bytes, stats);
}

// P (experimental README): a GEMM call started by linear_npu_dev_bf16_start, finished by linear_npu_dev_wait. Between
// the two the NPU runs while the caller queues iGPU work (e.g. the next call's input prep). One per op at a time.
struct pending_call_t {
    bool active = false;
    npu_stats_t *stats = nullptr;
    std::vector<inflight_run_t *> rs;
    std::vector<char> c_in;
    uint8_t *doutb = nullptr, *sc = nullptr;
    uint64_t rows = 0, m = 0, c_row = 0, c_bytes = 0, eb = 0, launches = 0, on = 0;
    clock_type::time_point t1, t2;
};
std::map<std::string, pending_call_t> g_pending;

// Output copies out of staging, hip_sync, stats: the end of every in-flight call.
void inflight_finish(pending_call_t &p, clock_type::time_point t3) {
    npu_stats_t &stats = *p.stats;
    TRACE_PUSH("ph:out");
    for (uint64_t l = 0; l < p.launches; ++l) {
        const uint64_t begin = l * p.m, count = std::min(p.m, p.rows - begin);
        if (!p.c_in[l]) hip_copy_async(p.doutb + begin * p.c_row, p.sc + l * p.c_bytes, count * p.c_row);
    }
    TRACE_POP();
    hip_sync();
    stats.t_in += std::chrono::duration<double>(p.t2 - p.t1).count();
    stats.t_kernel += std::chrono::duration<double>(t3 - p.t2).count();
    stats.t_out += seconds_since(t3);
    stats.calls += 1;
    stats.launches += p.launches;
    stats.zc_launches += p.launches;
    stats.elements += p.rows * p.on;
}

}  // namespace

// Per launch, every zero-copy op below: queue the iGPU copies of this launch's input rows into the shared input
// buffers (and the guard markers), hip_sync (which also completes the previous launch's output copies), sync the
// input BOs, run, sync the output BOs, guard, queue the output copies. "host in/out" in the stats are now these iGPU
// copies and syncs.

// rope_a: the [table row | zeros] columns (KA - K) of m A' rows.
static std::vector<uint16_t> rope_a_ext(const char *op, const gemm_kernel_t &g, uint64_t m, uint64_t K, uint64_t KA) {
    auto it = g_rope_tables.find(op);
    if (it == g_rope_tables.end()) throw std::runtime_error("rope_a: no rope table set (npu_gemm_set_rope_table)");
    const auto &t = it->second;
    const uint64_t trows = t[0], tcols = t[1], E = KA - K;
    if (trows != g.lut_rows || tcols != g.tile_n || E != 2 * tcols) {
        throw std::runtime_error("rope_a: table shape does not match the kernel (lut_rows x tile_n)");
    }
    std::vector<uint16_t> ext(m * E, 0);  // [table row | zeros] per row
    for (uint64_t r = 0; r < m; ++r) std::memcpy(&ext[r * E], &t[2 + (r % trows) * tcols], tcols * sizeof(uint16_t));
    return ext;
}

// out[rows, N] = x[rows, K] @ weight[N, K].T with x (bf16) and out (Out) in iGPU memory.
template <typename Out>
static void linear_dev_impl(const char *op, const uint16_t *dx, Out *dout, const float *weight, uint64_t rows, uint64_t K,
                            uint64_t N, bool packed_io = false, bool start_only = false) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE(npu_trace_name(op));
    try {
        constexpr bool f32 = std::is_same<Out, float>::value;
        npu_stats_t *sp = nullptr;
        gemm_kernel_t &g = gemm_prepare(op, weight, K, N, sp);
        npu_stats_t &stats = *sp;
        if (f32 ? !g.c32 : !g.c16) {
            throw std::runtime_error(f32 ? "f32 output requested but the GEMM ELF is bfp16w (unset OPENFISH_NPU_GEMM_OUT)"
                                         : "bf16 output requested but the GEMM ELF is f32-out (set OPENFISH_NPU_GEMM_OUT=f32)");
        }
        // ON = output columns (N, or N / 2 for the fc1 + silu_mul epilogue: manifest "out_n")
        // rope_a: A' rows are KA = k_ext columns (x, then the table row and zeros, written once below)
        const bool ropea = g.epilogue == "rope_a";
        const uint64_t KA = ropea ? g.k_ext : K;
        // rope_a with packed row-group A (I part 2): the caller's rows already hold the table (npu_gemm_rg_buffer), so
        // A is bound / copied like any packed input; ropea_ext = A' rows built here from bf16 x and the table
        const bool ropea_ext = ropea && !g.a_bfp16;
        // bytes per row: A (bf16, or packed bfp16 tiles), C (Out, or packed bfp16 tiles for the next GEMM)
        const uint64_t a_row = g.a_rg ? g.a_rg * 9 : g.a_bfp16 ? K * 9 / 8 : KA * sizeof(uint16_t);
        const uint64_t c_row = g.pack_out ? g.out_n * 9 / 8 : g.out_n * sizeof(Out);
        // packed kernels only through linear_npu_dev_packed (the caller's buffers hold packed bytes), never as plain bf16
        if ((g.a_bfp16 || g.pack_out) != packed_io) {
            throw std::runtime_error(packed_io ? "linear_npu_dev_packed: this GEMM's kernel has no packed bfp16 input/output"
                                               : "this GEMM's kernel reads or writes packed bfp16 activations (manifest "
                                                 "pack_out / a_bfp16): it runs only as the fc1 -> fc2 pair (both kernels "
                                                 "packed, fc2 enabled, zero-copy); point OPENFISH_NPU_GEMM_ARTIFACTS_<OP> "
                                                 "at a plain kernel otherwise");
        }
        if ((g.a_bfp16 || g.pack_out) && (f32 || (ropea && !g.a_rg) || !g.tile_m || g.m % g.tile_m || rows % g.tile_m)) {
            throw std::runtime_error("packed activations: bf16 out, no rope (unless row-group A), rows a multiple of tile_m");
        }
        const uint8_t *dxb = reinterpret_cast<const uint8_t *>(dx);
        uint8_t *doutb = reinterpret_cast<uint8_t *>(dout);
        const uint64_t m = g.m, ON = g.out_n, eb = g.pack_out ? 1 : sizeof(Out), c_bytes = m * c_row;
        // J: conv_x kernels take whole padded chunks of X per launch (m / tout of them), not m rows of A
        const bool convx = g.cx_tout != 0;
        const uint64_t cx_chunk = g.cx_tpad * g.cx_c * sizeof(uint16_t);
        const uint64_t a_bytes = convx ? m / g.cx_tout * cx_chunk : m * a_row;
        const auto a_off = [&](uint64_t begin) { return convx ? begin / g.cx_tout * cx_chunk : begin * a_row; };
        const auto a_cnt = [&](uint64_t count) { return convx ? (count + g.cx_tout - 1) / g.cx_tout * cx_chunk : count * a_row; };
        if (convx && (rows % g.cx_tout || f32 || ropea)) throw std::runtime_error("conv_x: rows a multiple of tout, bf16 out");
        if (start_only && !inflight_on()) throw std::runtime_error("start / wait needs OPENFISH_NPU_INFLIGHT=1");
        if (start_only && g_pending[op].active) throw std::runtime_error("start: the previous call was not waited for");
        if (inflight_on()) {  // every launch on its own cached run, all in flight (experimental/launch_overhead)
            if (ropea && (!g.lut_rows || m % g.lut_rows || rows % g.lut_rows)) {
                throw std::runtime_error("rope_a: rows (" + std::to_string(rows) + ") and m must be multiples of lut_rows");
            }
            inflight_t &inf = g.inf;
            if (inf.runs.size() > 512) inf.runs.clear();
            const int c_arg = f32 || g.method == "bfp16w" ? 2 : 3;
            const uint64_t launches = (rows + m - 1) / m;
            const xrt::bo &wbo = g.weights.at(weight);
            auto t1 = clock_type::now();
            TRACE_PUSH("ph:in");
            std::vector<char> a_in(launches), c_in(launches);  // range already in a pool tensor (bound in place)
            bool need_a = false, need_c = false;
            for (uint64_t l = 0; l < launches; ++l) {
                a_in[l] = !ropea_ext && pool_view(dxb + a_off(l * m), a_bytes, nullptr);
                c_in[l] = pool_view(doutb + l * m * c_row, c_bytes, nullptr);
                need_a |= !a_in[l];
                need_c |= !c_in[l];
            }
            if (need_a && inflight_staging(inf.st_a, inf.st_a_bytes, launches * a_bytes) && ropea_ext) {
                const uint64_t E = KA - K;  // new staging: the table columns into every slot, once
                const std::vector<uint16_t> ext = rope_a_ext(op, g, m, K, KA);
                for (uint64_t sl = 0; sl < inf.st_a_bytes / a_bytes; ++sl) {
                    hip_copy_2d_async(static_cast<uint8_t *>(inf.st_a) + sl * a_bytes + K * sizeof(uint16_t), KA * sizeof(uint16_t),
                                      ext.data(), E * sizeof(uint16_t), E * sizeof(uint16_t), m);
                }
                hip_sync();
            }
            if (need_c) inflight_staging(inf.st_c, inf.st_c_bytes, launches * c_bytes);
            uint8_t *sa = static_cast<uint8_t *>(inf.st_a), *sc = static_cast<uint8_t *>(inf.st_c);
            std::vector<inflight_run_t *> rs(launches);
            for (uint64_t l = 0; l < launches; ++l) {
                const uint64_t begin = l * m, count = std::min(m, rows - begin);
                uint8_t *slot = a_in[l] ? nullptr : sa + l * a_bytes;
                const uint8_t *ap = a_in[l] ? dxb + a_off(begin) : slot;
                uint8_t *cp = c_in[l] ? doutb + begin * c_row : sc + l * c_bytes;
                bool created = false;
                inflight_run_t &r = inflight_get(inf, g.kernel, ap, a_bytes, cp, c_bytes, stats, created);
                if (created) {
                    if (g.method == "fused-cast") {  // the output this call does not read stays host-mapped
                        r.run.set_arg(2, g.bo_c32);
                        r.run.set_arg(3, g.bo_c16);
                    }
                    r.run.set_arg(0, r.a.bo);
                    r.run.set_arg(c_arg, r.c.bo);
                }
                if (r.w_key != weight) {
                    r.run.set_arg(1, wbo);
                    r.w_key = weight;
                }
                if (slot && ropea_ext) {
                    hip_copy_2d_async(slot, KA * sizeof(uint16_t), dx + begin * K, K * sizeof(uint16_t), K * sizeof(uint16_t), count);
                    if (count < m) {
                        hip_memset_2d_async(slot + count * KA * sizeof(uint16_t), KA * sizeof(uint16_t), 0, K * sizeof(uint16_t),
                                            m - count);
                    }
                } else if (slot) {
                    hip_copy_async(slot, dxb + a_off(begin), a_cnt(count));
                    if (a_cnt(count) < a_bytes) hip_memset_async(slot + a_cnt(count), 0, a_bytes - a_cnt(count));
                }
                guard_arm_dev(r.c, c_bytes);
                stats.chain_in += a_in[l];
                stats.chain_out += c_in[l];
                rs[l] = &r;
            }
            TRACE_POP();
            hip_sync();
            auto t2 = clock_type::now();
            pending_call_t pc;
            pc.stats = &stats;
            pc.c_in = c_in;
            pc.doutb = doutb;
            pc.sc = sc;
            pc.rows = rows, pc.m = m, pc.c_row = c_row, pc.c_bytes = c_bytes, pc.eb = eb, pc.launches = launches, pc.on = ON;
            pc.t1 = t1, pc.t2 = t2;
            if (start_only) {  // the caller finishes it with linear_npu_dev_wait(op)
                {
                    TRACE_SCOPE("ph:npu_run");
                    inflight_start(rs);
                }
                pc.rs = rs;
                pc.active = true;
                g_pending[op] = std::move(pc);
                return;
            }
            inflight_execute(rs, c_bytes, eb, op, stats);
            inflight_finish(pc, clock_type::now());
            return;
        }
        shared_ensure(g.zc_a, g.device, a_bytes);
        if (ropea_ext) {
            if (!g.lut_rows || m % g.lut_rows || rows % g.lut_rows) {
                throw std::runtime_error("rope_a: rows (" + std::to_string(rows) + ") and m must be multiples of lut_rows");
            }
            if (!g.zc_a_table) {
                const uint64_t E = KA - K;
                const std::vector<uint16_t> ext = rope_a_ext(op, g, m, K, KA);
                hip_copy_2d_async(bytes_at(g.zc_a, K * sizeof(uint16_t)), KA * sizeof(uint16_t), ext.data(), E * sizeof(uint16_t),
                                  E * sizeof(uint16_t), m);
                hip_sync();
                g.zc_a_table = true;
            }
        }
        shared_buf_t &zo = f32 ? g.zc_c32 : g.zc_c16;
        shared_ensure(zo, g.device, c_bytes);
        gemm_bind_host(g);  // the output this call does not read stays host-mapped (fused-cast has both)
        const int c_arg = f32 || g.method == "bfp16w" ? 2 : 3;

        const uint64_t launches = (rows + m - 1) / m;
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * m;
            const uint64_t count = std::min(m, rows - begin);
            TRACE_SCOPE("launch");
            auto t1 = clock_type::now();
            TRACE_PUSH("ph:in");
            // L: input / output rows already in a pool tensor (whole m-row launch range) -> bind them, no copy
            shared_buf_t va, vc;
            const bool bind_a = !ropea_ext && pool_view(dxb + a_off(begin), a_bytes, va);
            const bool bind_c = pool_view(doutb + begin * c_row, c_bytes, vc);
            shared_buf_t &ai = bind_a ? va : g.zc_a, &co = bind_c ? vc : zo;
            g.run.set_arg(0, ai.bo);
            g.run.set_arg(c_arg, co.bo);
            stats.chain_in += bind_a;
            stats.chain_out += bind_c;
            if (bind_a) {
            } else if (ropea_ext) {  // x rows into A' (pitch KA); the table columns stay
                hip_copy_2d_async(g.zc_a.dptr, KA * sizeof(uint16_t), dx + begin * K, K * sizeof(uint16_t), K * sizeof(uint16_t),
                                  count);
                if (count < m) {
                    hip_memset_2d_async(bytes_at(g.zc_a, count * KA * sizeof(uint16_t)), KA * sizeof(uint16_t), 0,
                                        K * sizeof(uint16_t), m - count);
                }
            } else {
                hip_copy_async(g.zc_a.dptr, dxb + a_off(begin), a_cnt(count));
                if (a_cnt(count) < a_bytes) hip_memset_async(bytes_at(g.zc_a, a_cnt(count)), 0, a_bytes - a_cnt(count));
            }
            guard_arm_dev(co, c_bytes);
            TRACE_POP();
            hip_sync();
            TRACE_PUSH("ph:sync_to");
            ai.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
            auto t2 = clock_type::now();
            launch_wait(g.run, op);
            auto t3 = clock_type::now();
            TRACE_PUSH("ph:sync_from");
            co.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            TRACE_POP();
            guard_wait_dev({&co}, c_bytes, eb, stats);
            TRACE_PUSH("ph:out");
            if (!bind_c) hip_copy_async(doutb + begin * c_row, zo.dptr, count * c_row);
            TRACE_POP();
            auto t4 = clock_type::now();
            stats.t_in += std::chrono::duration<double>(t2 - t1).count();
            stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
            stats.t_out += std::chrono::duration<double>(t4 - t3).count();
        }
        auto t5 = clock_type::now();
        hip_sync();
        stats.t_out += seconds_since(t5);
        gemm_bind_host(g);
        stats.calls += 1;
        stats.launches += launches;
        stats.zc_launches += launches;
        stats.elements += rows * ON;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("linear_npu_dev(%s): %s", op, e.what());
        exit(EXIT_FAILURE);
    }
}

// Elementwise kernel with ins (1 or 2) bf16 inputs and one bf16 output of `total` elements each, all in iGPU memory;
// n per launch, the last launch zero-padded.
template <typename K>
static void eltwise_dev_run(K &k, shared_buf_t *zin, shared_buf_t &zout, xrt::bo *host_in, xrt::bo &host_out, int ins,
                            const uint16_t *const *din, uint16_t *dout, uint64_t n, uint64_t total, npu_stats_t &stats,
                            const std::string &what) {
    const uint64_t bytes = n * sizeof(uint16_t);
    for (int i = 0; i < ins; ++i) {
        shared_ensure(zin[i], k.device, bytes);
        k.run.set_arg(i, zin[i].bo);
    }
    shared_ensure(zout, k.device, bytes);
    k.run.set_arg(ins, zout.bo);
    const uint64_t launches = (total + n - 1) / n;
    for (uint64_t l = 0; l < launches; ++l) {
        const uint64_t begin = l * n;
        const uint64_t count = std::min(n, total - begin);
        TRACE_SCOPE("launch");
        auto t0 = clock_type::now();
        TRACE_PUSH("ph:in");
        for (int i = 0; i < ins; ++i) {
            hip_copy_async(zin[i].dptr, din[i] + begin, count * sizeof(uint16_t));
            if (count < n) hip_memset_async(bytes_at(zin[i], count * sizeof(uint16_t)), 0, (n - count) * sizeof(uint16_t));
        }
        guard_arm_dev(zout, bytes);
        TRACE_POP();
        hip_sync();
        TRACE_PUSH("ph:sync_to");
        for (int i = 0; i < ins; ++i) zin[i].bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        TRACE_POP();
        auto t1 = clock_type::now();
        launch_wait(k.run, what);
        auto t2 = clock_type::now();
        TRACE_PUSH("ph:sync_from");
        zout.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        TRACE_POP();
        guard_wait_dev({&zout}, bytes, 2, stats);
        TRACE_PUSH("ph:out");
        hip_copy_async(dout + begin, zout.dptr, count * sizeof(uint16_t));
        TRACE_POP();
        auto t3 = clock_type::now();
        stats.t_in += std::chrono::duration<double>(t1 - t0).count();
        stats.t_kernel += std::chrono::duration<double>(t2 - t1).count();
        stats.t_out += std::chrono::duration<double>(t3 - t2).count();
    }
    auto t4 = clock_type::now();
    hip_sync();
    stats.t_out += seconds_since(t4);
    for (int i = 0; i < ins; ++i) k.run.set_arg(i, host_in[i]);
    k.run.set_arg(ins, host_out);
    stats.calls += 1;
    stats.launches += launches;
    stats.zc_launches += launches;
    stats.elements += total;
}

void linear_npu_dev_bf16_f32(const char *op, const uint16_t *dx, float *dout, const float *w, uint64_t rows, uint64_t K,
                             uint64_t N) {
    linear_dev_impl(op, dx, dout, w, rows, K, N);
}
void linear_npu_dev_bf16(const char *op, const uint16_t *dx, uint16_t *dout, const float *w, uint64_t rows, uint64_t K,
                         uint64_t N) {
    linear_dev_impl(op, dx, dout, w, rows, K, N);
}
void linear_npu_dev_packed(const char *op, const void *dx, void *dout, const float *w, uint64_t rows, uint64_t K,
                           uint64_t N) {
    linear_dev_impl(op, static_cast<const uint16_t *>(dx), static_cast<uint16_t *>(dout), w, rows, K, N, true);
}
void linear_npu_dev_bf16_start(const char *op, const uint16_t *dx, uint16_t *dout, const float *w, uint64_t rows,
                               uint64_t K, uint64_t N) {
    linear_dev_impl(op, dx, dout, w, rows, K, N, false, true);
}
void linear_npu_dev_wait(const char *op) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE(npu_trace_name(op));
    try {
        auto it = g_pending.find(op);
        if (it == g_pending.end() || !it->second.active) throw std::runtime_error("wait: no call started");
        pending_call_t &p = it->second;
        {
            TRACE_SCOPE("ph:npu_run");
            inflight_wait(p.rs, op);
        }
        inflight_guard(p.rs, p.c_bytes, p.eb, *p.stats);
        inflight_finish(p, clock_type::now());
        p.active = false;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("NPU %s wait: %s", op, e.what());
        exit(EXIT_FAILURE);
    }
}

void *npu_shared_alloc(uint64_t bytes) {
    try {
        return pool_alloc(bytes);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("npu_shared_alloc: %s", e.what());
        exit(EXIT_FAILURE);
    }
}
void npu_shared_free(void *p) { pool_free(p); }

// silu_mul: kernel args (gate, up, out)
void silu_mul_npu_dev_bf16(const uint16_t *dgate, const uint16_t *dup, uint16_t *dout, uint64_t total) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:silu_mul");
    try {
        if (!g_silu_mul) g_silu_mul = load_silu_mul();
        elementwise_kernel_t &k = *g_silu_mul;
        const uint16_t *din[2] = {dgate, dup};
        xrt::bo host_in[2] = {k.bo_in0, k.bo_in1};
        eltwise_dev_run(k, k.zc_in, k.zc_out, host_in, k.bo_out, 2, din, dout, k.n, total, k.stats, "silu_mul");
    } catch (const std::exception &e) {
        OPENFISH_ERROR("silu_mul_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

void axpy_npu_dev_bf16(float alpha, const uint16_t *dx, const uint16_t *dy, uint16_t *dout, uint64_t n) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:residual");
    try {
        eltwise_kernel_t &k = axpy_kernel(alpha);
        const uint16_t *din[2] = {dx, dy};
        eltwise_dev_run(k, k.zc_in, k.zc_out, k.bo_in, k.bo_out, 2, din, dout, k.n, n, op_stats("residual"), "axpy");
    } catch (const std::exception &e) {
        OPENFISH_ERROR("axpy_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

void silu_npu_dev_bf16(const uint16_t *dx, uint16_t *dout, uint64_t n) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:swish");
    try {
        eltwise_kernel_t &k = get_eltwise("silu");
        if (k.inputs != 1) throw std::runtime_error("silu manifest: expected 1 input");
        const uint16_t *din[1] = {dx};
        eltwise_dev_run(k, k.zc_in, k.zc_out, k.bo_in, k.bo_out, 1, din, dout, k.n, n, op_stats("swish"), "silu");
    } catch (const std::exception &e) {
        OPENFISH_ERROR("silu_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// Fused norm2 + wqkv + RoPE with x and the outputs in iGPU memory: normed, q (roped), k (roped) and v, each [rows, d]
// (contiguous copies out of the kernel's [m, d] outputs; the caller concatenates q | k | v on the iGPU).
void rms_qkv_rope_npu_dev_bf16(const uint16_t *dx, const float *norm_w, const float *wqkv, const float *lut, uint16_t *dnormed,
                               uint16_t *dq, uint16_t *dk, uint16_t *dv, uint64_t rows, uint64_t T) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rms_qkv_rope");
    try {
        npu_stats_t *sp = nullptr;
        rqr_kernel_t &k = rqr_prepare(norm_w, wqkv, lut, rows, T, sp);
        npu_stats_t &stats = *sp;
        const uint64_t m = k.m, d = k.d, bytes = m * d * sizeof(uint16_t);
        for (int i : {0, 2, 8, 11, 12}) {
            shared_ensure(k.zc[i], k.device, bytes);
            k.run.set_arg(i, k.zc[i].bo);
        }
        const uint64_t launches = rows / m;
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * m;
            TRACE_SCOPE("launch");
            auto t1 = clock_type::now();
            TRACE_PUSH("ph:in");
            const xrt::bo &lb = k.luts[(begin % T) / m];
            k.run.set_arg(9, lb);
            k.run.set_arg(10, lb);
            hip_copy_async(k.zc[0].dptr, dx + begin * d, bytes);
            for (int i : {2, 8, 11, 12}) guard_arm_dev(k.zc[i], bytes);
            TRACE_POP();
            hip_sync();
            TRACE_PUSH("ph:sync_to");
            k.zc[0].bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            TRACE_POP();
            auto t2 = clock_type::now();
            launch_wait(k.run, "rms_qkv_rope");
            auto t3 = clock_type::now();
            TRACE_PUSH("ph:sync_from");
            for (int i : {2, 8, 11, 12}) k.zc[i].bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            TRACE_POP();
            guard_wait_dev({&k.zc[2], &k.zc[8], &k.zc[11], &k.zc[12]}, bytes, 2, stats);
            TRACE_PUSH("ph:out");
            hip_copy_async(dnormed + begin * d, k.zc[2].dptr, bytes);
            hip_copy_async(dq + begin * d, k.zc[11].dptr, bytes);  // q_roped
            hip_copy_async(dk + begin * d, k.zc[12].dptr, bytes);  // k_roped
            hip_copy_async(dv + begin * d, k.zc[8].dptr, bytes);   // v
            TRACE_POP();
            auto t4 = clock_type::now();
            stats.t_in += std::chrono::duration<double>(t2 - t1).count();
            stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
            stats.t_out += std::chrono::duration<double>(t4 - t3).count();
        }
        auto t5 = clock_type::now();
        hip_sync();
        stats.t_out += seconds_since(t5);
        rqr_bind_host(k);
        stats.calls += 1;
        stats.launches += launches;
        stats.zc_launches += launches;
        stats.elements += rows * d;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rms_qkv_rope_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}
// Row kernels (rmsnorm: X, W, Y; rope: src, lut, dst) with x and y in iGPU memory; b stays a host-uploaded constant.
// dx2 (addrmsnorm: XY, W, O): a second input; A's rows are [dx row | dx2 row] (2n wide), written by two strided copies.
// xy: dx already holds those [x | y] rows (2n wide; addrmsnorm_npu_dev_xy).
// L: an input or output range already in a pool tensor is bound in place (no copy).
static void run_rows_dev(kernel3_t &k, npu_stats_t &stats, const uint16_t *dx, uint16_t *dy, uint64_t rows, const float *bconst,
                         const uint16_t *dx2 = nullptr, bool xy = false) {
    rows_upload_b(k, stats, bconst);
    const uint64_t n = k.n, bytes = k.m * n * sizeof(uint16_t);
    const uint64_t an = dx2 || xy ? 2 * n : n, a_bytes = k.m * an * sizeof(uint16_t);  // A row width
    if (k.a != k.m * an) throw std::runtime_error(k.name + ": manifest a != m * " + std::to_string(an));
    if (inflight_on()) {  // every launch on its own cached run, all in flight (experimental/launch_overhead)
        inflight_t &inf = k.inf;
        if (inf.runs.size() > 512) inf.runs.clear();
        const uint64_t launches = (rows + k.m - 1) / k.m;
        auto t1 = clock_type::now();
        TRACE_PUSH("ph:in");
        std::vector<char> a_in(launches), c_in(launches);
        bool need_a = false, need_c = false;
        for (uint64_t l = 0; l < launches; ++l) {
            a_in[l] = !dx2 && pool_view(dx + l * k.m * an, a_bytes, nullptr);
            c_in[l] = pool_view(dy + l * k.m * n, bytes, nullptr);
            need_a |= !a_in[l];
            need_c |= !c_in[l];
        }
        if (need_a) inflight_staging(inf.st_a, inf.st_a_bytes, launches * a_bytes);
        if (need_c) inflight_staging(inf.st_c, inf.st_c_bytes, launches * bytes);
        uint8_t *sa = static_cast<uint8_t *>(inf.st_a), *sc = static_cast<uint8_t *>(inf.st_c);
        std::vector<inflight_run_t *> rs(launches);
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * k.m, count = std::min(k.m, rows - begin);
            uint8_t *slot = a_in[l] ? nullptr : sa + l * a_bytes;
            const void *ap = a_in[l] ? static_cast<const void *>(dx + begin * an) : slot;
            void *cp = c_in[l] ? static_cast<void *>(dy + begin * n) : sc + l * bytes;
            bool created = false;
            inflight_run_t &r = inflight_get(inf, k.kernel, ap, a_bytes, cp, bytes, stats, created);
            if (created) {
                r.run.set_arg(0, r.a.bo);
                r.run.set_arg(1, k.bo_b);
                r.run.set_arg(2, r.c.bo);
            }
            if (slot && dx2) {
                const uint64_t rb = n * sizeof(uint16_t);
                hip_copy_2d_async(slot, 2 * rb, dx + begin * n, rb, rb, count);
                hip_copy_2d_async(slot + rb, 2 * rb, dx2 + begin * n, rb, rb, count);
            } else if (slot) {
                hip_copy_async(slot, dx + begin * an, count * an * sizeof(uint16_t));
            }
            if (slot && count < k.m) {
                hip_memset_async(slot + count * an * sizeof(uint16_t), 0, (k.m - count) * an * sizeof(uint16_t));
            }
            guard_arm_dev(r.c, bytes);
            stats.chain_in += a_in[l];
            stats.chain_out += c_in[l];
            rs[l] = &r;
        }
        TRACE_POP();
        hip_sync();
        auto t2 = clock_type::now();
        inflight_execute(rs, bytes, 2, k.name, stats);
        auto t3 = clock_type::now();
        TRACE_PUSH("ph:out");
        for (uint64_t l = 0; l < launches; ++l) {
            const uint64_t begin = l * k.m, count = std::min(k.m, rows - begin);
            if (!c_in[l]) hip_copy_async(dy + begin * n, sc + l * bytes, count * n * sizeof(uint16_t));
        }
        TRACE_POP();
        hip_sync();
        stats.t_in += std::chrono::duration<double>(t2 - t1).count();
        stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
        stats.t_out += seconds_since(t3);
        stats.calls += 1;
        stats.launches += launches;
        stats.zc_launches += launches;
        stats.elements += rows * n;
        return;
    }
    shared_ensure(k.zc_a, k.device, a_bytes);
    shared_ensure(k.zc_c, k.device, bytes);
    const uint64_t launches = (rows + k.m - 1) / k.m;
    for (uint64_t l = 0; l < launches; ++l) {
        const uint64_t begin = l * k.m;
        const uint64_t count = std::min(k.m, rows - begin);
        TRACE_SCOPE("launch");
        auto t1 = clock_type::now();
        TRACE_PUSH("ph:in");
        shared_buf_t va, vc;
        const bool bind_a = !dx2 && pool_view(dx + begin * an, a_bytes, va);
        const bool bind_c = pool_view(dy + begin * n, bytes, vc);
        shared_buf_t &ai = bind_a ? va : k.zc_a, &co = bind_c ? vc : k.zc_c;
        k.run.set_arg(0, ai.bo);
        k.run.set_arg(2, co.bo);
        stats.chain_in += bind_a;
        stats.chain_out += bind_c;
        if (bind_a) {
        } else if (dx2) {
            const uint64_t rb = n * sizeof(uint16_t);
            hip_copy_2d_async(k.zc_a.dptr, 2 * rb, dx + begin * n, rb, rb, count);
            hip_copy_2d_async(bytes_at(k.zc_a, rb), 2 * rb, dx2 + begin * n, rb, rb, count);
        } else {
            hip_copy_async(k.zc_a.dptr, dx + begin * an, count * an * sizeof(uint16_t));
        }
        if (!bind_a && count < k.m) {
            hip_memset_async(bytes_at(k.zc_a, count * an * sizeof(uint16_t)), 0, (k.m - count) * an * sizeof(uint16_t));
        }
        guard_arm_dev(co, bytes);
        TRACE_POP();
        hip_sync();
        TRACE_PUSH("ph:sync_to");
        ai.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        TRACE_POP();
        auto t2 = clock_type::now();
        launch_wait(k.run, k.name);
        auto t3 = clock_type::now();
        TRACE_PUSH("ph:sync_from");
        co.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        TRACE_POP();
        guard_wait_dev({&co}, bytes, 2, stats);
        TRACE_PUSH("ph:out");
        if (!bind_c) hip_copy_async(dy + begin * n, k.zc_c.dptr, count * n * sizeof(uint16_t));
        TRACE_POP();
        auto t4 = clock_type::now();
        stats.t_in += std::chrono::duration<double>(t2 - t1).count();
        stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
        stats.t_out += std::chrono::duration<double>(t4 - t3).count();
    }
    auto t5 = clock_type::now();
    hip_sync();
    stats.t_out += seconds_since(t5);
    k.run.set_arg(0, k.bo_a);
    k.run.set_arg(2, k.bo_c);
    stats.calls += 1;
    stats.launches += launches;
    stats.zc_launches += launches;
    stats.elements += rows * n;
}

void rmsnorm_npu_dev_bf16(const uint16_t *dx, const float *weight, uint16_t *dy, uint64_t rows, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rmsnorm");
    try {
        kernel3_t &k = get_kernel3("rmsnorm_n" + std::to_string(N));
        if (k.n != N || k.b != N) throw std::runtime_error("rmsnorm shape mismatch");
        run_rows_dev(k, op_stats("rmsnorm"), dx, dy, rows, weight);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rmsnorm_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// Fused deepnorm residual + RMSNorm (experimental/add_rmsnorm_cc): out = rmsnorm(alpha * x + y) * weight, x = the
// residual stream, y = the sublayer's output, bf16 in iGPU memory. Kernel "addrmsnorm_n<N>" (args XY [m, 2N], W, O);
// alpha is compiled into the kernel (manifest alpha_bits must match).
static kernel3_t &addrmsnorm_kernel(float alpha, uint64_t N, const char *base = "addrmsnorm") {
    kernel3_t &k = get_kernel3(std::string(base) + "_n" + std::to_string(N));
    if (k.n != N || k.b != N) throw std::runtime_error("addrmsnorm shape mismatch");
    static std::unordered_map<kernel3_t *, uint16_t> checked;
    if (!checked.count(&k)) {
        std::string var = "OPENFISH_NPU_ARTIFACTS_";
        for (const char *c = base; *c; ++c) var += (char)std::toupper((unsigned char)*c);
        const char *dir = std::getenv(var.c_str());
        if (!dir || !*dir) dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
        const std::string json = read_file(std::string(dir) + "/" + k.name + ".json");
        checked[&k] = (uint16_t)std::stoul(manifest_field(json, "alpha_bits"), nullptr, 0);
    }
    if (checked[&k] != f32_to_bf16(alpha)) {
        throw std::runtime_error("addrmsnorm: kernel alpha (bf16 bits " + std::to_string(checked[&k]) +
                                 ") != the model's (" + std::to_string(f32_to_bf16(alpha)) + ")");
    }
    return k;
}

void addrmsnorm_npu_dev_bf16(float alpha, const uint16_t *dx, const uint16_t *dy, const float *weight, uint16_t *dout,
                             uint64_t rows, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:addrmsnorm");
    try {
        run_rows_dev(addrmsnorm_kernel(alpha, N), op_stats("addrmsnorm"), dx, dout, rows, weight, dy);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("addrmsnorm_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// The same with the [x | y] rows already interleaved by the caller (dxy: rows x 2N bf16, e.g. a pool tensor the
// iGPU casts x into; L).
void addrmsnorm_npu_dev_xy(float alpha, const uint16_t *dxy, const float *weight, uint16_t *dout, uint64_t rows, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:addrmsnorm");
    try {
        run_rows_dev(addrmsnorm_kernel(alpha, N), op_stats("addrmsnorm"), dxy, dout, rows, weight, nullptr, true);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("addrmsnorm_npu_dev_xy: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

// I part 2 (experimental/norm_pack): addrmsnorm_npu_dev_xy that also writes its output rows as packed bfp16 A blocks in
// row-group order (dpk [rows / 8, kbt, 72] bytes, kbt * 9 bytes per row; blocks N / 8 .. kbt - 1 of each row group are
// left as they are). Kernel "addrmspack_n<N>" (args XY, W, O, P; folder OPENFISH_NPU_ARTIFACTS_ADDRMSPACK or
// OPENFISH_NPU_ARTIFACTS; manifest "kbt"). In-flight runs only, and every range must be in pool memory (chained).
void addrmsnorm_npu_dev_xy_pack(float alpha, const uint16_t *dxy, const float *weight, uint16_t *dout, uint8_t *dpk,
                                uint64_t rows, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:addrmspack");
    try {
        kernel3_t &k = addrmsnorm_kernel(alpha, N, "addrmspack");
        static std::unordered_map<kernel3_t *, uint64_t> kbts;
        if (!kbts.count(&k)) {
            const char *dir = std::getenv("OPENFISH_NPU_ARTIFACTS_ADDRMSPACK");
            if (!dir || !*dir) dir = std::getenv("OPENFISH_NPU_ARTIFACTS");
            kbts[&k] = std::stoull(manifest_field(read_file(std::string(dir) + "/" + k.name + ".json"), "kbt"));
        }
        if (!inflight_on()) throw std::runtime_error("needs OPENFISH_NPU_INFLIGHT=1");
        if (rows % 8 || k.m % 8) throw std::runtime_error("rows must be a multiple of 8");
        npu_stats_t &stats = op_stats("addrmspack");
        rows_upload_b(k, stats, weight);
        const uint64_t n = k.n, bytes = k.m * n * sizeof(uint16_t), a_bytes = 2 * bytes, p_row = kbts[&k] * 9,
                       p_bytes = k.m * p_row;
        if (k.a != k.m * 2 * n) throw std::runtime_error(k.name + ": manifest a != m * 2n");
        inflight_t &inf = k.inf;
        if (inf.runs.size() > 512) inf.runs.clear();
        const uint64_t launches = (rows + k.m - 1) / k.m;
        auto t1 = clock_type::now();
        std::vector<inflight_run_t *> rs(launches);
        {
            TRACE_SCOPE("ph:in");
            for (uint64_t l = 0; l < launches; ++l) {
                const uint64_t begin = l * k.m;
                const void *ap = dxy + begin * 2 * n;
                void *cp = dout + begin * n;
                uint8_t *pp = dpk + begin * p_row;
                if (!pool_view(ap, a_bytes, nullptr) || !pool_view(cp, bytes, nullptr) || !pool_view(pp, p_bytes, nullptr)) {
                    throw std::runtime_error("every launch range must be in pool memory (OPENFISH_NPU_CHAIN)");
                }
                bool created = false;
                inflight_run_t &r = inflight_get(inf, k.kernel, ap, a_bytes, cp, bytes, stats, created);
                if (created) {
                    r.run.set_arg(0, r.a.bo);
                    r.run.set_arg(1, k.bo_b);
                    r.run.set_arg(2, r.c.bo);
                }
                if (r.p_key != pp) {
                    pool_view(pp, p_bytes, r.p);
                    r.run.set_arg(3, r.p.bo);
                    r.p_key = pp;
                }
                guard_arm_dev(r.c, bytes);
                stats.chain_in += 1;
                stats.chain_out += 1;
                rs[l] = &r;
            }
        }
        hip_sync();
        auto t2 = clock_type::now();
        inflight_execute(rs, bytes, 2, k.name, stats);
        if (inflight_bo_sync()) {
            for (inflight_run_t *r : rs) r->p.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        }
        auto t3 = clock_type::now();
        stats.t_in += std::chrono::duration<double>(t2 - t1).count();
        stats.t_kernel += std::chrono::duration<double>(t3 - t2).count();
        stats.calls += 1;
        stats.launches += launches;
        stats.zc_launches += launches;
        stats.elements += rows * n;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("addrmsnorm_npu_dev_xy_pack: %s", e.what());
        exit(EXIT_FAILURE);
    }
}

void rope_npu_dev_bf16(const uint16_t *dx, const float *lut, uint16_t *dy, uint64_t rows, uint64_t head_dim) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE("npu:rope");
    try {
        kernel3_t &k = get_kernel3("rope_d" + std::to_string(head_dim));
        // the LUT repeats every lut_rows rows (default: every m rows); launches start at multiples of m
        const uint64_t period = k.lut_rows ? k.lut_rows : k.m;
        if (k.n != head_dim || k.m % period || rows % period) {
            throw std::runtime_error("rope: rows " + std::to_string(rows) + " not a multiple of the LUT period " +
                                     std::to_string(period) + " (compiled m " + std::to_string(k.m) + ")");
        }
        run_rows_dev(k, op_stats("rope"), dx, dy, rows, lut);
    } catch (const std::exception &e) {
        OPENFISH_ERROR("rope_npu_dev: %s", e.what());
        exit(EXIT_FAILURE);
    }
}
// I part 2 (experimental/norm_pack): a persistent pool buffer for op's row-group packed A when its kernel is rope_a with
// a_rg (wqkv): rows (padded to 65536) x a_rg * 9 bytes. Blocks K / 8 .. a_rg - 1 of every row group hold the rope table
// tile bytes (written once here: tile t = rows 64 t .. 64 t + 63, the bf16 table rows in the bf16 kernel's L1 A order,
// split over two packed tiles as matmul_bfp16_x_bfp16_lut_f32 reads them back); blocks 0 .. K / 8 - 1 are the
// producer's (addrmsnorm_npu_dev_xy_pack). One per (op, rows), never freed. The rope table must be set first.
void *npu_gemm_rg_buffer(const char *op, uint64_t rows, uint64_t K, uint64_t N) {
    std::lock_guard<std::mutex> guard(g_mutex);
    TRACE_SCOPE(npu_trace_name(op));  // its hip_sync (ph:wait_igpu) nests under the op, as the profiler tree expects
    try {
        static std::map<std::pair<std::string, uint64_t>, void *> bufs;
        const auto key = std::make_pair(std::string(op), rows);
        if (bufs.count(key)) return bufs[key];
        const std::string json = read_file(gemm_dir(op) + "/gemm_k" + std::to_string(K) + "_n" + std::to_string(N) + ".json");
        if (json.find("\"a_rg_blocks\"") == std::string::npos) throw std::runtime_error("kernel has no row-group A");
        const uint64_t kbt = std::stoull(manifest_field(json, "a_rg_blocks")), tk = std::stoull(manifest_field(json, "tile_k_l1")),
                       tm = std::stoull(manifest_field(json, "tile_m"));
        const uint64_t rgb = kbt * 72, kb = K / 8, tb = (kbt - kb) * 72;  // bytes per row group; table bytes per row group
        auto it = g_rope_tables.find(op);
        if (it == g_rope_tables.end()) throw std::runtime_error("no rope table set (npu_gemm_set_rope_table)");
        const auto &t = it->second;
        const uint64_t lr = t[0], tc = t[1];
        const uint64_t TA = tm * tk * 9 / 8, TL = tm * tk * 2;
        if (tc != tk || tm != 64 || kbt * 8 != K + 2 * tk || lr % tm || rows % lr || TL > 2 * TA) {
            throw std::runtime_error("row-group rope table: shape mismatch");
        }
        // one table period (lr rows): the table blocks of its lr / 8 row groups
        std::vector<uint8_t> hp(lr / 8 * tb, 0);
        std::vector<uint8_t> pad(2 * TA);
        const uint64_t MB = tm / 8, KB = tk / 8;
        for (uint64_t ti = 0; ti < lr / tm; ++ti) {
            std::fill(pad.begin(), pad.end(), 0);
            uint16_t *tile = reinterpret_cast<uint16_t *>(pad.data());  // [m_b][k_b][r][s] bf16
            for (uint64_t mb = 0; mb < MB; ++mb)
                for (uint64_t kk = 0; kk < KB; ++kk)
                    for (uint64_t r = 0; r < 8; ++r)
                        for (uint64_t c = 0; c < 8; ++c)
                            tile[((mb * KB + kk) * 8 + r) * 8 + c] = t[2 + (ti * tm + mb * 8 + r) * tc + kk * 8 + c];
            for (uint64_t j = 0; j < 2; ++j)  // packed tile j = [m_b / 2][k_b][m_b % 2][72] of the gathered L1 order
                for (uint64_t mp = 0; mp < MB / 2; ++mp)
                    for (uint64_t kk = 0; kk < KB; ++kk)
                        for (uint64_t h = 0; h < 2; ++h)
                            std::memcpy(&hp[(ti * MB + 2 * mp + h) * tb + (j * KB + kk) * 72],
                                        &pad[j * TA + ((mp * KB + kk) * 2 + h) * 72], 72);
        }
        const uint64_t prow = (rows + 65535) / 65536 * 65536;
        uint8_t *buf = static_cast<uint8_t *>(pool_alloc(prow / 8 * rgb));
        for (uint64_t q = 0; q < prow / lr; ++q) {
            hip_copy_2d_async(buf + q * (lr / 8) * rgb + kb * 72, rgb, hp.data(), tb, tb, lr / 8);
        }
        hip_sync();
        fprintf(stderr, "[nn_npu] %s: row-group A buffer for %lu rows (%.1f MB, rope table in blocks %lu..%lu)\n", op,
                (unsigned long)rows, prow / 8 * rgb / 1e6, (unsigned long)kb, (unsigned long)(kbt - 1));
        bufs[key] = buf;
        return buf;
    } catch (const std::exception &e) {
        OPENFISH_ERROR("npu_gemm_rg_buffer(%s): %s", op, e.what());
        exit(EXIT_FAILURE);
    }
}

#else
static void zerocopy_unavailable() {
    OPENFISH_ERROR("%s", "zero-copy NPU ops need a rocm=1 npu=1 build");
    exit(EXIT_FAILURE);
}
void linear_npu_dev_bf16_f32(const char *, const uint16_t *, float *, const float *, uint64_t, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void linear_npu_dev_bf16(const char *, const uint16_t *, uint16_t *, const float *, uint64_t, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void linear_npu_dev_packed(const char *, const void *, void *, const float *, uint64_t, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void linear_npu_dev_bf16_start(const char *, const uint16_t *, uint16_t *, const float *, uint64_t, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void linear_npu_dev_wait(const char *) { zerocopy_unavailable(); }
void *npu_shared_alloc(uint64_t) {
    zerocopy_unavailable();
    return nullptr;
}
void npu_shared_free(void *) {}
void addrmsnorm_npu_dev_xy(float, const uint16_t *, const float *, uint16_t *, uint64_t, uint64_t) { zerocopy_unavailable(); }
void addrmsnorm_npu_dev_xy_pack(float, const uint16_t *, const float *, uint16_t *, uint8_t *, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void *npu_gemm_rg_buffer(const char *, uint64_t, uint64_t, uint64_t) {
    zerocopy_unavailable();
    return nullptr;
}
void silu_mul_npu_dev_bf16(const uint16_t *, const uint16_t *, uint16_t *, uint64_t) { zerocopy_unavailable(); }
void axpy_npu_dev_bf16(float, const uint16_t *, const uint16_t *, uint16_t *, uint64_t) { zerocopy_unavailable(); }
void silu_npu_dev_bf16(const uint16_t *, uint16_t *, uint64_t) { zerocopy_unavailable(); }
void rmsnorm_npu_dev_bf16(const uint16_t *, const float *, uint16_t *, uint64_t, uint64_t) { zerocopy_unavailable(); }
void rope_npu_dev_bf16(const uint16_t *, const float *, uint16_t *, uint64_t, uint64_t) { zerocopy_unavailable(); }
void addrmsnorm_npu_dev_bf16(float, const uint16_t *, const uint16_t *, const float *, uint16_t *, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
void rms_qkv_rope_npu_dev_bf16(const uint16_t *, const float *, const float *, const float *, uint16_t *, uint16_t *, uint16_t *,
                               uint16_t *, uint64_t, uint64_t) {
    zerocopy_unavailable();
}
#endif

void silu_mul_npu(const float *x, float *o, uint64_t MN, uint64_t K) { silu_mul_impl(x, o, MN, K); }
void silu_mul_npu_bf16(const uint16_t *x, uint16_t *o, uint64_t MN, uint64_t K) { silu_mul_impl(x, o, MN, K); }
void linear_npu(const char *op, const float *x, float *out, const float *w, uint64_t rows, uint64_t K, uint64_t N) {
    linear_impl(op, x, out, w, rows, K, N);
}
void linear_npu_bf16(const char *op, const uint16_t *x, uint16_t *out, const float *w, uint64_t rows, uint64_t K, uint64_t N) {
    linear_impl(op, x, out, w, rows, K, N);
}
void linear_npu_bf16_f32(const char *op, const uint16_t *x, float *out, const float *w, uint64_t rows, uint64_t K, uint64_t N) {
    linear_impl(op, x, out, w, rows, K, N);
}
void rmsnorm_npu(const float *x, const float *w, float *y, uint64_t rows, uint64_t N) { rmsnorm_impl(x, w, y, rows, N); }
void rmsnorm_npu_bf16(const uint16_t *x, const float *w, uint16_t *y, uint64_t rows, uint64_t N) { rmsnorm_impl(x, w, y, rows, N); }
void rope_npu(const float *x, const float *lut, float *y, uint64_t rows, uint64_t d) { rope_impl(x, lut, y, rows, d); }
void rope_npu_bf16(const uint16_t *x, const float *lut, uint16_t *y, uint64_t rows, uint64_t d) { rope_impl(x, lut, y, rows, d); }
