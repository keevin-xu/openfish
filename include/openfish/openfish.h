#ifndef OPENFISH_H
#define OPENFISH_H

#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>

#include "openfish_error.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct openfish_gpubuf {
    float *bwd_NTC;
    float *post_NTC;
    uint8_t *moves;
    char *sequence;
    char *qstring;
    void *beam_vector;
    void *states;
    float *qual_data;
    float *base_probs;
    float *total_probs;
} openfish_gpubuf_t;

typedef struct openfish_opt {
    float beam_cut;
    float blank_score;
    float q_shift;
    float q_scale;
} openfish_opt_t;

openfish_opt_t openfish_decoder_default_opts(void);

void openfish_decode_cpu(
    int n_timesteps,
    int batch_size,
    int n_channels,
    int n_threads,
    const void *scores_TNC,
    int state_len,
    const openfish_opt_t *options,
    uint8_t **moves,
    char **sequence,
    char **qstring
);

void openfish_rotary_emb_cpu(
    void *x,
    const void *sin_buf,
    const void *cos_buf,
    int batch_size,
    int seq_len,
    int n_heads,
    int head_dim,
    int rotary_half,
    int stride_batch,
    int stride_seq,
    int stride_head,
    int n_threads
);

size_t openfish_gpubuf_size(
    int n_timesteps,
    int batch_size,
    int state_len
);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)

void openfish_decode_gpu(
    int n_timesteps,
    int batch_size,
    int n_channels,
    const void *scores_TNC,
    int state_len,
    const openfish_opt_t *options,
    const openfish_gpubuf_t *gpubuf,
    uint8_t **moves,
    char **sequence,
    char **qstring
);

openfish_gpubuf_t *openfish_gpubuf_init(
    int n_timesteps,
    int batch_size,
    int state_len
);

void openfish_gpubuf_free(
    openfish_gpubuf_t *gpubuf
);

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
);

void openfish_flstm_step_gpu(
    const void* scratch,
    const void* ih_t,
    void* cell,
    void* hh_next,
    int batch_size,
    int hidden_dim
);

void openfish_silu_mul_gpu(
    const void *in,
    void *out,
    int n_tokens,
    int hidden_dim
);

void openfish_rmsnorm_gpu(
    const void* in,
    const void* residual,
    const void* weight,
    void* out,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
);

void openfish_rmsnorm_quant_int8_gpu(
    const void* in,
    const void* weight,
    void* residual,
    void* residual_scale,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
);

void openfish_rmsnorm_quant_fp8_gpu(
    const void* in,
    const void* weight,
    void* residual,
    void* residual_scale,
    int n_tokens,
    int hidden_dim,
    float alpha,
    float eps
);

void openfish_quant_fp8_gpu(
    const void* in,     /* f16  [n_tokens, hidden_dim] input  */
    void*       out,    /* uint8[n_tokens, hidden_dim] fp8 E4M3FN output */
    void*       scale,  /* f32  [n_tokens]             per-token scale output */
    int         n_tokens,
    int         hidden_dim
);

void openfish_dequant_fp8_transpose_gpu(
    const void* in,     /* fp8  [n_timesteps, batch_size, n_channels] in  */
    void*       out,    /* f16  [batch_size, n_timesteps, n_channels] out (dequant × scale, transposed) */
    int         n_timesteps,
    int         batch_size,
    int         n_channels,
    float       scale
);

#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

#ifdef HAVE_NPU

// AMD XDNA2 NPU (openfish/npu). Host tensors are float32 on CPU.
// in: [n_tokens, 2 * hidden_dim] rows of [y ‖ gate]; out: [n_tokens, hidden_dim].
void openfish_silu_mul_npu(
    const float *in,
    float *out,
    uint64_t n_tokens,
    uint64_t hidden_dim
);

// Whether op is listed in OPENFISH_NPU_OPS (comma list; default: none).
int openfish_npu_op_enabled(const char *op);

// Bias-free linear on the NPU: out[n_rows, out_dim] = in[n_rows, in_dim] @ weight[out_dim, in_dim].T (float32).
void openfish_linear_npu(
    const char *op,
    const float *in,
    float *out,
    const float *weight,
    uint64_t n_rows,
    uint64_t in_dim,
    uint64_t out_dim
);

void openfish_rmsnorm_npu(const float *in, const float *weight, float *out, uint64_t n_rows, uint64_t dim);
void openfish_rope_npu(const float *in, const float *lut, float *out, uint64_t n_rows, uint64_t head_dim);

// bf16 host I/O variants (raw bf16 bit patterns as uint16_t)
void openfish_silu_mul_npu_bf16(const uint16_t *in, uint16_t *out, uint64_t n_tokens, uint64_t hidden_dim);
void openfish_linear_npu_bf16(const char *op, const uint16_t *in, uint16_t *out, const float *weight, uint64_t n_rows,
                              uint64_t in_dim, uint64_t out_dim);
void openfish_rmsnorm_npu_bf16(const uint16_t *in, const float *weight, uint16_t *out, uint64_t n_rows, uint64_t dim);
void openfish_rope_npu_bf16(const uint16_t *in, const float *lut, uint16_t *out, uint64_t n_rows, uint64_t head_dim);
void openfish_linear_npu_bf16_f32(const char *op, const uint16_t *in, float *out, const float *weight, uint64_t n_rows,
                                  uint64_t in_dim, uint64_t out_dim);
void openfish_axpy_npu_bf16(float alpha, const uint16_t *x, const uint16_t *y, uint16_t *out, uint64_t n);
void openfish_silu_npu_bf16(const uint16_t *in, uint16_t *out, uint64_t n);
void openfish_rms_qkv_rope_npu_bf16(const uint16_t *in, const float *norm_weight, const float *wqkv_weight, const float *lut,
                                    uint16_t *normed, uint16_t *qkv, uint64_t n_rows, uint64_t seq_len);

// Zero-copy iGPU <-> NPU (rocm=1 npu=1 builds): in/out pointers are iGPU memory, nothing passes through the host.
// Enabled per op by OPENFISH_NPU_ZEROCOPY (comma list or "all").
int openfish_npu_zerocopy_enabled(const char *op);
// Output columns of op's K x N NPU GEMM: N, or fewer when its kernel has a fused epilogue (fc1 + silu_mul: N / 2).
uint64_t openfish_npu_gemm_out_n(const char *op, uint64_t in_dim, uint64_t out_dim);
// wqkv + rope fused (kernel epilogue rope_a, rope table carried in A): the table rows (T) when op's NPU GEMM has it,
// else 0; the output's q and k columns are then already rotated. The [rows, cols] fp32 [cos | sin] table (row =
// position) is set once before the first call. Zero-copy path only.
uint64_t openfish_npu_gemm_rope_rows(const char *op, uint64_t in_dim, uint64_t out_dim);
// Packed activations between NPU GEMMs: bit 1 = op's GEMM writes bfp16 A tiles for the next GEMM ((out_dim' * 9 / 8)
// bytes per row, out_dim' = openfish_npu_gemm_out_n), bit 2 = it reads them (in_dim * 9 / 8 bytes per row). The
// zero-copy openfish_linear_npu_dev_packed then takes / returns those bytes in place of bf16 rows.
int openfish_npu_gemm_packed(const char *op, uint64_t in_dim, uint64_t out_dim);
// I part 2: op's GEMM reads packed A in row-group order ([n_rows / 8, a_rg, 72] bytes): a_rg, else 0
uint64_t openfish_npu_gemm_a_rg(const char *op, uint64_t in_dim, uint64_t out_dim);
// J: op's GEMM (a conv layer's K x N) reads each output row's window from the conv input X itself, [chunks, tpad, c]
// bf16, time-major, zero-padded, K in [tap][channel] order: geom = {tpad, c, stride, tout, m}, returns 1; else 0. The
// zero-copy call then takes X in place of A (n_rows = chunks * tout; launches of m rows = m / tout whole chunks).
int openfish_npu_gemm_conv_x(const char *op, uint64_t in_dim, uint64_t out_dim, uint64_t *geom);
void openfish_npu_gemm_set_rope_table(const char *op, const float *table, uint64_t rows, uint64_t cols);
void openfish_linear_npu_dev_bf16_f32(const char *op, const uint16_t *in, float *out, const float *weight, uint64_t n_rows,
                                      uint64_t in_dim, uint64_t out_dim);
void openfish_linear_npu_dev_bf16(const char *op, const uint16_t *in, uint16_t *out, const float *weight, uint64_t n_rows,
                                  uint64_t in_dim, uint64_t out_dim);
// a GEMM whose kernel is packed (openfish_npu_gemm_packed != 0): in / out are its bf16 rows or packed bfp16 bytes.
// openfish_linear_npu_dev_bf16 refuses such kernels.
void openfish_linear_npu_dev_packed(const char *op, const void *in, void *out, const float *weight, uint64_t n_rows,
                                    uint64_t in_dim, uint64_t out_dim);
// openfish_linear_npu_dev_bf16 in two halves (OPENFISH_NPU_INFLIGHT=1 only): _start returns once the NPU runs the
// launches, _wait waits for them and finishes the call (output copies included). In between, the caller may queue iGPU
// work that does not touch in / out (e.g. the next call's input). One started call per op at a time.
void openfish_linear_npu_dev_bf16_start(const char *op, const uint16_t *in, uint16_t *out, const float *weight,
                                        uint64_t n_rows, uint64_t in_dim, uint64_t out_dim);
void openfish_linear_npu_dev_wait(const char *op);
// Chained NPU buffers (L): iGPU memory the NPU can address directly. A zero-copy NPU op whose input or output rows lie
// in such memory (whole launch ranges: size it to a multiple of the ops' launch rows, 65536 covers all of SUP's) reads /
// writes them in place instead of copying through its own buffers. Freed memory is reused by later allocations.
void *openfish_npu_shared_alloc(uint64_t bytes);
void openfish_npu_shared_free(void *p);
void openfish_silu_mul_npu_dev_bf16(const uint16_t *gate, const uint16_t *up, uint16_t *out, uint64_t n);
void openfish_axpy_npu_dev_bf16(float alpha, const uint16_t *x, const uint16_t *y, uint16_t *out, uint64_t n);
void openfish_silu_npu_dev_bf16(const uint16_t *in, uint16_t *out, uint64_t n);
void openfish_rmsnorm_npu_dev_bf16(const uint16_t *in, const float *weight, uint16_t *out, uint64_t n_rows, uint64_t dim);
void openfish_rope_npu_dev_bf16(const uint16_t *in, const float *lut, uint16_t *out, uint64_t n_rows, uint64_t head_dim);
// fused deepnorm residual + RMSNorm: out = rmsnorm(alpha * x + y) * weight (x = residual stream, y = sublayer output)
void openfish_addrmsnorm_npu_dev_bf16(float alpha, const uint16_t *x, const uint16_t *y, const float *weight, uint16_t *out,
                                      uint64_t n_rows, uint64_t dim);
// the same with x and y already interleaved as [x | y] rows (xy: n_rows x 2 * dim bf16)
void openfish_addrmsnorm_npu_dev_xy(float alpha, const uint16_t *xy, const float *weight, uint16_t *out, uint64_t n_rows,
                                    uint64_t dim);
// I part 2: the same, also writing the output rows as packed bfp16 A blocks for the next GEMM in row-group order
// (packed: [n_rows / 8, kbt, 72] bytes, kbt from the kernel's manifest; blocks dim / 8 .. kbt - 1 are left alone). Pool
// memory for every buffer, in-flight runs only.
void openfish_addrmsnorm_npu_dev_xy_pack(float alpha, const uint16_t *xy, const float *weight, uint16_t *out,
                                         uint8_t *packed, uint64_t n_rows, uint64_t dim);
// I part 2: a persistent pool buffer of row-group packed A rows for op's rope_a GEMM (a_rg_blocks in its manifest),
// with the rope table tile bytes in place; the producer writes the rest. Set the rope table first.
void *openfish_npu_gemm_rg_buffer(const char *op, uint64_t n_rows, uint64_t in_dim, uint64_t out_dim);
// normed, q (roped), k (roped), v: [n_rows, dim] each
void openfish_rms_qkv_rope_npu_dev_bf16(const uint16_t *in, const float *norm_weight, const float *wqkv_weight,
                                        const float *lut, uint16_t *normed, uint16_t *q, uint16_t *k, uint16_t *v,
                                        uint64_t n_rows, uint64_t seq_len);

#endif // HAVE_NPU

#ifdef __cplusplus
}
#endif

#endif // OPENFISH_H