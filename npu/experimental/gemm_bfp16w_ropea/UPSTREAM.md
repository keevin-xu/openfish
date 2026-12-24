# gemm_bfp16w_ropea — provenance

Copy of `npu/kernels/gemm_bfp16w/` (Makefile unchanged) at openfish c0b6163-era. Changes:
- `mm_bf16_x_bfp16.cc`: ktrace.h include path; under `#ifdef OPENFISH_EPILOGUE_ROPE_A`: `matmul_bf16_x_bfp16_lut_f32`
  (marked K step: copy the table tile + flag instead of multiplying; else the unchanged matmul) and
  `f32_rope_to_bf16_mn(src, lut, flag, dst)` (default conversion, then kernels/rope's per-element ops).
- `matmul_bf16_x_bfp16.py`: `epilogue="rope_a"`: segment-shared L1 `lut` + `flag`, passed to the matmul and drain
  externs. No new tensors or transfers.
