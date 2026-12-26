# norm_pack — I part 2: the fused norm writes packed bfp16 A for wqkv / fc1

`addrmspack` = kernels/add_rmsnorm (same per-row math, bit-identical bf16 output) plus a second output: the 8 rows of
each row group as packed bfp16ebs8 A blocks (`pack_rows8` in add_rmsnorm.cc: per 8x8 block the GEMM's own conversion,
`accfloat(bf16).to_vector<bfp16ebs8>()` under conv_even). fc1_rg / wqkv_rg = the default fc1 / wqkv kernels with
`a_bfp16` + `a_rg_blocks` 80: they pop those blocks instead of converting bf16 A in their K loop.

## Layout
- P = [M / 8, 80, 72] bytes ("row-group order"): for each 8 rows, blocks k_b 0..79 of 72 bytes. The norm writes blocks
  0..63 (K 512 / 8), contiguous per row group (one 4,608-byte DMA per 8 rows); blocks 64..79 are wqkv's rope table.
- GEMM: the segment's 512 rows go to L2 in that order (`A[rg : rg + 64, 0 : k / 8, :]`); each K step's L1 tile is
  gathered into the packed-A kernel's pair order [m_b / 2][k_b][m_b % 2] by the L2 -> L1 access pattern (4 dims).
  The view needs a leading unit axis for the herd index (`.reshape(1, MP, 2, KB, 72)`), as the bf16 path has; without
  it the DSL tries to merge tx's axis and asks for a compile-time offset.
- rope_a (wqkv): the table tile (64 x 64 bf16 = 8 KB, the bf16 kernel's L1 A order) sits in the two extra K chunks as
  raw bytes (2 x 4,608, padded); `matmul_bfp16_x_bfp16_lut_f32` copies chunk 8's bytes at the ROT step and chunk 9's
  remaining 3,584 bytes at the SKIP step (when flag is set). nn_npu keeps one persistent pool buffer per row count with
  the table written once (`npu_gemm_rg_buffer`); norm2 writes the other blocks of it.
- fc1 reads the same 80-block layout (blocks 64..79 unused), so one norm kernel serves both.
- L1 (norm): rows arrive 4 per DMA (two calls per row group, the second packs); 8 rows per DMA plus the packed output
  would be exactly 64 KB.

## Results (`~/p0/exp/norm_pack/check/2026-12-26_074723`, real SUP L0 norm1 / norm2 data, 16,384 rows each)
| | default | norm_pack | |
|---|---|---|---|
| norm (us / 8,192 rows) | 752 / 769 | 861 / 850 | +80-110 |
| fc1 (ms / launch, M 32,768) | 17.27 | 15.30 | 1.13x |
| wqkv (ms / launch) | 6.81 | 6.23 | 1.09x |
norm bf16 rows, fc1's output bytes and wqkv's output: **bit-identical** (0 differing).

## slorado (R72; experiment binaries ~/p0/bin/exp-normpack, artifacts ~/p0/exp/norm_pack/artifacts)
Settings: default + `OPENFISH_NPU_OPS=<default>,addrmspack,fc1_rg,wqkv_rg`, `OPENFISH_NPU_ARTIFACTS_ADDRMSPACK=$E`,
`OPENFISH_NPU_GEMM_ARTIFACTS_FC1_RG=$E/gemm_bfp16w_silu_ares_pack_rg`, `_WQKV_RG=$E/gemm_bfp16w_ropea_ares_rg`.
- `2026-12-26_075740_exp-normpack_50`: basecalls **50/50 identical** to R70, inference 16.03 s (R70 16.15). ff 3.85 ->
  3.39, self_attn 7.99 -> 7.88, norm1 0.75 -> 0.96, norm2 0.66 -> 0.88.
- Traced (`2026-12-26_075832_exp-normpack_trace`): per call ff -10.1 ms (the fc1 kernel and its input cast), wqkv
  -4.8 ms (kernel and the 2-D input copy), norm1 / norm2 +2.5 / +2.2 ms: **~-0.36 s steady state**. Fixed per run:
  three more kernel loads (+0.3 s setup:load) and first-touch stalls on the two new buffers (~0.2-0.3 s).
  Layer 0's wqkv (input from the conv stack) and the last layer's norm2 stay on the old kernels.
