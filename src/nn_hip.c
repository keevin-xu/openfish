#include <openfish/openfish.h>
#include "error.h"
#include "nn_kernel_hip.h"
#include "hip_utils.h"
#include "nn_hip_shared.h"

#include <openfish/openfish_error.h>
#include <openfish/trace.h>

#include <hip/hip_runtime.h>
#include <stdlib.h>
#include <string.h>
#include <hip/hip_fp16.h>

void openfish_rmsnorm_quant_int8_gpu(
    const void* in,
    const void* weight,
    void* residual,
    void* residual_scale,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
) {
    hipError_t ret;
    ASSERT(hidden_dim <= 1024);

    int threads = hidden_dim;
    int blocks = n_tokens;

    rmsnorm_quant_int8<<<blocks, threads>>>(
        (half *)in, (half *)weight, (int8_t *)residual, (float *)residual_scale, n_tokens, hidden_dim, alpha, eps
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_rmsnorm_quant_fp8_gpu(
    const void* in,
    const void* weight,
    void* residual,
    void* residual_scale,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
) {
    hipError_t ret;
    ASSERT(hidden_dim <= 1024);

    int threads = hidden_dim;
    int blocks = n_tokens;

    rmsnorm_quant_fp8<<<blocks, threads>>>(
        (half *)in, (half *)weight, (uint8_t *)residual, (float *)residual_scale, n_tokens, hidden_dim, alpha, eps
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_quant_fp8_gpu(
    const void* in,
    void*       out,
    void*       scale,
    int         n_tokens,
    int         hidden_dim
) {
    hipError_t ret;
    ASSERT(hidden_dim <= 1024);

    quant_fp8<<<n_tokens, hidden_dim>>>(
        (const half *)in, (uint8_t *)out, (float *)scale, n_tokens, hidden_dim
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_dequant_fp8_transpose_gpu(
    const void* in,    /* fp8  [n_timesteps, batch_size, n_channels] */
    void*       out,   /* f16  [batch_size, n_timesteps, n_channels] */
    int         n_timesteps,
    int         batch_size,
    int         n_channels,
    float       scale
) {
    hipError_t ret;
    ASSERT(n_channels <= 1024);

    dequant_fp8_transpose<<<n_timesteps * batch_size, n_channels>>>(
        (const uint8_t *)in, (half *)out, n_timesteps, batch_size, n_channels, scale
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_rmsnorm_gpu(
    const void* in,
    const void* residual,
    const void* weight,
    void* out,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
) {
    hipError_t ret;
    ASSERT(hidden_dim <= 1024);

    int threads = hidden_dim;
    int blocks = n_tokens;

    rmsnorm<<<blocks, threads>>>(
        (half *)in, (half *)residual, (half *)weight, (half *)out, n_tokens, hidden_dim, alpha, eps
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_silu_mul_gpu(
    const void *in,
    void *out,
    int n_tokens,
    int hidden_dim
) {
    hipError_t ret;

    int threads = 1024;
    int blocks = n_tokens;

    silu_mul<<<blocks, threads>>>(
        (const half *)in,
        (half *)out,
        hidden_dim,
        n_tokens
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

void openfish_flstm_step_gpu(
    const void* scratch,
    const void* ih_t,
    void* cell,
    void* hh_next,
    int batch_size, int hidden_dim
) {
    int threads = (hidden_dim < 1024) ? hidden_dim : 1024;
    flstm_step<<<batch_size, threads>>>(
        (const half*)scratch, (const half*)ih_t,
        (half*)cell, (half*)hh_next,
        4 * hidden_dim, hidden_dim
    );
    checkHipError();
}

void openfish_rotary_emb_gpu(
    void *x,
    const void *sin_gpu,
    const void *cos_gpu,
    int batch_size,
    int seq_len,
    int n_heads,
    int head_dim,
    int rotary_half,
    int stride_batch,
    int stride_seq,
    int stride_head
) {
    hipError_t ret;

    int thread_h = 32;
    dim3 block_size(rotary_half, thread_h, 1);
	dim3 grid_size(batch_size, n_heads, 1);

    rotary_emb<<<grid_size, block_size>>>(
        (half *)x,
        (const float *)cos_gpu,
        (const float *)sin_gpu,
        seq_len,
        stride_batch,
        stride_seq,
        stride_head,
        rotary_half
    );
    checkHipError();
    ret = hipDeviceSynchronize();
    checkHipError(); HIP_CHECK(ret);
}

// ---- zero-copy iGPU <-> NPU buffers (nn_hip_shared.h; used by nn_npu.cpp)

// Sizes are rounded up to 2 MiB: with two or more imported iGPU buffers under 2 MiB bound to one NPU kernel, the
// NPU's writes do not reach them (npu/test/zero_copy_rqr_test.cpp; >= 2 MiB every combination works).
// Allocated uncached on the iGPU (hipDeviceMallocUncached): the NPU's writes do not invalidate iGPU caches, so this
// keeps a stale cached line from ever being read. OPENFISH_NPU_ZC_ALLOC=cached uses plain hipMalloc, =finegrained
// hipDeviceMallocFinegrained (for comparison).
int hip_shared_alloc(uint64_t bytes, void **dptr, int *dmabuf_fd) {
    const uint64_t granule = 2ull << 20;
    const uint64_t size = (bytes + granule - 1) / granule * granule;
    const char *mode = getenv("OPENFISH_NPU_ZC_ALLOC");
    hipError_t ret;
    if (mode && strcmp(mode, "cached") == 0) {
        ret = hipMalloc(dptr, size);
    } else if (mode && strcmp(mode, "finegrained") == 0) {
        ret = hipExtMallocWithFlags(dptr, size, hipDeviceMallocFinegrained);
    } else {
        ret = hipExtMallocWithFlags(dptr, size, hipDeviceMallocUncached);
    }
    if (ret != hipSuccess) {
        fprintf(stderr, "hip_shared_alloc: allocation of %lu bytes (%s): %s\n", (unsigned long)size, mode ? mode : "uncached",
                hipGetErrorString(ret));
        *dptr = NULL;
        return -1;
    }
    int fd = -1;
    ret = hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t)*dptr, size, hipMemRangeHandleTypeDmaBufFd, 0);
    if (ret != hipSuccess) {
        fprintf(stderr, "hip_shared_alloc: dma-buf export: %s\n", hipGetErrorString(ret));
        (void)hipFree(*dptr);
        *dptr = NULL;
        return -1;
    }
    *dmabuf_fd = fd;
    return 0;
}

void hip_copy_sync(void *dst, const void *src, uint64_t bytes) {
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDefault));
    HIP_CHECK(hipDeviceSynchronize());
}

void hip_memset_sync(void *dst, int value, uint64_t bytes) {
    HIP_CHECK(hipMemset(dst, value, bytes));
    HIP_CHECK(hipDeviceSynchronize());
}

// The profiler's "ph:wait_igpu" range: the CPU waiting for all queued iGPU work (copies, memsets, kernels).
void hip_sync(void) {
    TRACE_PUSH("ph:wait_igpu");
    HIP_CHECK(hipDeviceSynchronize());
    TRACE_POP();
}

void hip_copy_async(void *dst, const void *src, uint64_t bytes) {
    HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDefault, 0));
}

void hip_memset_async(void *dst, int value, uint64_t bytes) {
    HIP_CHECK(hipMemsetAsync(dst, value, bytes, 0));
}

void hip_copy_2d_async(void *dst, uint64_t dpitch, const void *src, uint64_t spitch, uint64_t width, uint64_t height) {
    HIP_CHECK(hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyDefault, 0));
}

void hip_memset_2d_async(void *dst, uint64_t pitch, int value, uint64_t width, uint64_t height) {
    HIP_CHECK(hipMemset2DAsync(dst, pitch, value, width, height, 0));
}
