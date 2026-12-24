# gemm_bfp16w_aonce — provenance

Copied from `npu/kernels/gemm_bfp16w/` at openfish 225a10b (the 12-24 default: includes the vectorized output
conversion). Changes (`diff ../../kernels/gemm_bfp16w/<file> <file>`):
- `mm_bf16_x_bfp16.cc`: `matmul_bf16_x_bfp16_packed_f32` takes a 4th argument, an L1 scratch for the call's A tile in
  bfp16ebs8; a pre-pass converts A once into it (same bf16 -> fp32 accumulator -> bfp16ebs8 conversion); the K loop
  pops A blocks from it (no per-step `vmul` by 1.0 / `vconv`). ktrace.h include path.
- `matmul_bf16_x_bfp16.py`: the herd allocates that scratch (`l1_as`, `bfp_tile_bytes(tile_m, tile_k_l1)` bytes, no DMA)
  and passes it to the matmul call.
- `build_artifact.py`: manifest `"variant": "aonce (experimental)"`.
