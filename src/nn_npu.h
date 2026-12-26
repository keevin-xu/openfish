#ifndef NN_NPU_H
#define NN_NPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// SiLU-and-Mul on the AMD XDNA2 NPU (mlir-air silu_and_mul, bf16).
// x: float32 [MN, 2K] rows of [y ‖ gate]; o: float32 [MN, K] = SiLU(gate) * y.
// Split host-side into launches of the compiled N; the last launch is zero-padded.
void silu_mul_npu(const float *x, float *o, uint64_t MN, uint64_t K);

// Whether op (e.g. "silu_mul", "fc1", "fc2") is listed in OPENFISH_NPU_OPS (default: none).
int npu_op_enabled(const char *op);

// Linear without bias on the NPU (bf16 GEMM, fp32 result): out[rows, N] = x[rows, K] @ weight[N, K].T.
// weight is cached on the device by pointer, so it must stay alive and unchanged.
// RMSNorm rows of N: y = x * rsqrt(mean(x^2) + 1e-5) * weight (residual/alpha folded in by the caller).
void rmsnorm_npu(const float *x, const float *weight, float *y, uint64_t rows, uint64_t N);

// Half-split RoPE on rows of head_dim; lut holds m rows of [cos(D/2), sin(D/2)] repeated every m rows.
void rope_npu(const float *x, const float *lut, float *y, uint64_t rows, uint64_t head_dim);

void linear_npu(const char *op, const float *x, float *out, const float *weight, uint64_t rows, uint64_t K, uint64_t N);

// bf16 host I/O variants (raw bf16 bit patterns), used when tensors come from the iGPU
void silu_mul_npu_bf16(const uint16_t *x, uint16_t *o, uint64_t MN, uint64_t K);
void linear_npu_bf16(const char *op, const uint16_t *x, uint16_t *out, const float *weight, uint64_t rows, uint64_t K, uint64_t N);
void rmsnorm_npu_bf16(const uint16_t *x, const float *weight, uint16_t *y, uint64_t rows, uint64_t N);
void rope_npu_bf16(const uint16_t *x, const float *lut, uint16_t *y, uint64_t rows, uint64_t head_dim);
// bf16 in, f32 out (fp32 accumulator; with an f32-out GEMM ELF this is the only valid output)
void linear_npu_bf16_f32(const char *op, const uint16_t *x, float *out, const float *weight, uint64_t rows, uint64_t K, uint64_t N);
// out = alpha * x + y (mlir-air axpy; alpha is compiled into the ELF and checked)
void axpy_npu_bf16(float alpha, const uint16_t *x, const uint16_t *y, uint16_t *out, uint64_t n);
// out = x * sigmoid(x) (mlir-air silu)
void silu_npu_bf16(const uint16_t *x, uint16_t *out, uint64_t n);
// normed = RMSNorm(x) * norm_w; qkv[rows, 3, d] = normed @ wqkv[3d, d].T with RoPE on the q and k thirds
// (mlir-air rms_gemms_rope_multi); lut[T * heads, head_dim] rows of [cos | sin] for (position, head); rows = N * T
void rms_qkv_rope_npu_bf16(const uint16_t *x, const float *norm_w, const float *wqkv, const float *lut, uint16_t *normed,
                           uint16_t *qkv, uint64_t rows, uint64_t T);

// Zero-copy iGPU <-> NPU (rocm=1 npu=1): device-pointer (iGPU memory) variants; OPENFISH_NPU_ZEROCOPY = ops or "all"
int npu_zerocopy_enabled(const char *op);
uint64_t npu_gemm_out_n(const char *op, uint64_t K, uint64_t N);
// rope_a (wqkv + rope): table rows when op's K x N GEMM kernel has the rope epilogue, else 0; and its [rows, cols]
// fp32 [cos | sin] table, set once before the first call
uint64_t npu_gemm_rope_rows(const char *op, uint64_t K, uint64_t N);
// bit 1: op's GEMM writes packed bfp16 A tiles for the next GEMM; bit 2: it reads them (zero-copy path)
int npu_gemm_packed(const char *op, uint64_t K, uint64_t N);
// I part 2: blocks per row group of op's row-group packed A (a_rg * 9 bytes per row), else 0
uint64_t npu_gemm_a_rg(const char *op, uint64_t K, uint64_t N);
// J: op's GEMM reads conv windows from the padded input X: geom = {tpad, c, s, tout, m}, returns 1; else 0
int npu_gemm_conv_x(const char *op, uint64_t K, uint64_t N, uint64_t *geom);
void npu_gemm_set_rope_table(const char *op, const float *table, uint64_t rows, uint64_t cols);
void linear_npu_dev_bf16_f32(const char *op, const uint16_t *dx, float *dout, const float *weight, uint64_t rows, uint64_t K,
                             uint64_t N);
void linear_npu_dev_bf16(const char *op, const uint16_t *dx, uint16_t *dout, const float *weight, uint64_t rows, uint64_t K,
                         uint64_t N);
// the same for a GEMM with packed bfp16 activations (npu_gemm_packed != 0): dx / dout are bf16 rows or packed bytes
void linear_npu_dev_packed(const char *op, const void *dx, void *dout, const float *weight, uint64_t rows, uint64_t K,
                           uint64_t N);
// P: linear_npu_dev_bf16 in two halves (OPENFISH_NPU_INFLIGHT=1 only): _start returns once the launches run, _wait
// waits for them and finishes the call. The caller may queue iGPU work in between that does not touch dx / dout.
void linear_npu_dev_bf16_start(const char *op, const uint16_t *dx, uint16_t *dout, const float *weight, uint64_t rows,
                               uint64_t K, uint64_t N);
void linear_npu_dev_wait(const char *op);
// L: NPU-visible iGPU memory for tensors handed from one NPU op to the next; zero-copy ops bind such inputs / outputs
// in place (whole launch ranges, so size them to a multiple of the ops' launch rows)
void *npu_shared_alloc(uint64_t bytes);
void npu_shared_free(void *p);
// gate, up, out: total bf16 elements each (rows of [y | gate] already split on the iGPU)
void silu_mul_npu_dev_bf16(const uint16_t *dgate, const uint16_t *dup, uint16_t *dout, uint64_t total);
void axpy_npu_dev_bf16(float alpha, const uint16_t *dx, const uint16_t *dy, uint16_t *dout, uint64_t n);
void silu_npu_dev_bf16(const uint16_t *dx, uint16_t *dout, uint64_t n);
void rmsnorm_npu_dev_bf16(const uint16_t *dx, const float *weight, uint16_t *dy, uint64_t rows, uint64_t N);
void rope_npu_dev_bf16(const uint16_t *dx, const float *lut, uint16_t *dy, uint64_t rows, uint64_t head_dim);
// out = rmsnorm(alpha * x + y) * weight (x = residual stream, y = sublayer output), [rows, N] bf16 each
void addrmsnorm_npu_dev_bf16(float alpha, const uint16_t *dx, const uint16_t *dy, const float *weight, uint16_t *dout,
                             uint64_t rows, uint64_t N);
// the same with x and y already interleaved as [x | y] rows (dxy: rows x 2N)
void addrmsnorm_npu_dev_xy(float alpha, const uint16_t *dxy, const float *weight, uint16_t *dout, uint64_t rows, uint64_t N);
// I part 2: the same, also writing the rows as packed bfp16 A blocks in row-group order (dpk: [rows / 8, kbt, 72] bytes)
void addrmsnorm_npu_dev_xy_pack(float alpha, const uint16_t *dxy, const float *weight, uint16_t *dout, uint8_t *dpk,
                                uint64_t rows, uint64_t N);
// I part 2: persistent row-group packed A buffer for op's rope_a kernel (table blocks filled), rows x a_rg * 9 bytes
void *npu_gemm_rg_buffer(const char *op, uint64_t rows, uint64_t K, uint64_t N);
void rms_qkv_rope_npu_dev_bf16(const uint16_t *dx, const float *norm_w, const float *wqkv, const float *lut, uint16_t *dnormed,
                               uint16_t *dq, uint16_t *dk, uint16_t *dv, uint64_t rows, uint64_t T);

#ifdef __cplusplus
}
#endif

#endif // NN_NPU_H
