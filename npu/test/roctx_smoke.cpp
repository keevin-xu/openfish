// Profiler smoke test (custom-profiler branch): do roctx markers and the iGPU's own kernel / copy timestamps land
// in one rocprofv3 trace on one clock? Run under rocprofv3 --marker-trace --kernel-trace --memory-copy-trace; the
// checker (profiler_smoke_check.py) compares the ranges below with the kernel and copy rows.
//
// Ranges, in order:
//   outer                        contains everything below
//     host_sleep_20ms            no iGPU work: the range length checks marker timing (expect ~20 ms)
//     igpu_kernel_sync           launch spin kernel + hipDeviceSynchronize: must contain the kernel row
//     igpu_copy_sync             hipMemcpyAsync device-to-device 64 MiB + sync: must contain the copy row
// Prints CLOCK_MONOTONIC / CLOCK_BOOTTIME / CLOCK_REALTIME around host_sleep_20ms so the checker can tell which clock
// the trace uses.

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <time.h>

#define HIP_CHECK(x)                                                                         \
    do {                                                                                     \
        hipError_t e_ = (x);                                                                 \
        if (e_ != hipSuccess) {                                                              \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

__global__ void spin(float *x, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
    x[i] = v;
}

static long long ns(clockid_t c) {
    timespec t;
    clock_gettime(c, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

int main() {
    const int n = 16 << 20;  // 16 Mi floats = 64 MiB
    float *a = nullptr, *b = nullptr;
    HIP_CHECK(hipMalloc(&a, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&b, n * sizeof(float)));
    HIP_CHECK(hipMemset(a, 0, n * sizeof(float)));
    HIP_CHECK(hipDeviceSynchronize());

    roctxRangePush("outer");

    const long long m0 = ns(CLOCK_MONOTONIC), b0 = ns(CLOCK_BOOTTIME), r0 = ns(CLOCK_REALTIME);
    roctxRangePush("host_sleep_20ms");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    roctxRangePop();
    const long long m1 = ns(CLOCK_MONOTONIC), b1 = ns(CLOCK_BOOTTIME), r1 = ns(CLOCK_REALTIME);

    roctxRangePush("igpu_kernel_sync");
    spin<<<(n + 255) / 256, 256>>>(a, n, 2000);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    roctxRangePop();

    roctxRangePush("igpu_copy_sync");
    HIP_CHECK(hipMemcpyAsync(b, a, n * sizeof(float), hipMemcpyDeviceToDevice, 0));
    HIP_CHECK(hipDeviceSynchronize());
    roctxRangePop();

    roctxRangePop();  // outer

    printf("clock monotonic %lld %lld\n", m0, m1);
    printf("clock boottime %lld %lld\n", b0, b1);
    printf("clock realtime %lld %lld\n", r0, r1);
    HIP_CHECK(hipFree(a));
    HIP_CHECK(hipFree(b));
    printf("roctx_smoke done\n");
    return 0;
}
