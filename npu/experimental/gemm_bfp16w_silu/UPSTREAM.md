# gemm_bfp16w_silu — provenance

Copied from `npu/kernels/gemm_bfp16w/` at openfish 225a10b (the 12-24 default). Changes:
- `mm_bf16_x_bfp16.cc`: new `f32_silu_mul_to_bf16_mn` epilogue (fc1 + silu_mul): fp32 -> bf16 of y and gate as
  `f32_to_bf16_mn`, then `kernels/silu_mul/silu_and_mul.cc`'s bf16 math under `SILU_ROUNDING`. ktrace.h include path.
- `matmul_bf16_x_bfp16.py`: output C has n // 2 columns; drain / l2_c buffers half width; the drain herd calls the
  epilogue instead of `f32_to_bf16_mn`.
- `build_artifact.py`: manifest `epilogue: silu_mul`, `out_n: N / 2`, `weight_rows` (interleaved per tile_n / 2),
  file name `gemm_bfp16w_silu_*`.
