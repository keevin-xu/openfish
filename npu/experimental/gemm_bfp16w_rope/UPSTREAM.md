# gemm_bfp16w_rope — provenance

Copy of `npu/kernels/gemm_bfp16w/` at openfish 0b4d997 (Makefile unchanged). Changes:
- `mm_bf16_x_bfp16.cc`: ktrace.h include path; `f32_rope_to_bf16_mn(src, lut, dst)` under `#ifdef OPENFISH_EPILOGUE_ROPE`
  (the default output conversion, then kernels/rope's per-element vector math from `rope_rows.cc`).
- `matmul_bf16_x_bfp16.py`: `build_module(..., epilogue="rope", lut_rows=T)`: input LUT `[N / (tile_n * herd_n),
  lut_rows * tile_n]` between B and C, loaded to L2 per launch step (rows `(li * l2_m) % lut_rows`), to each core's L1
  in the drain herd, applied by the drain's extern.
- `build_artifact.py`: `--epilogue rope --lut-rows --rope-cols`; manifest epilogue / lut_rows / rope_cols / lut.
