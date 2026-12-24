# gemm_bfp16w_rope — notes (append-only)

## 2026-12-24 — idea (item D of "What is left after step 5")
wqkv + rope in one GEMM: the drain herd rotates q and k while narrowing the accumulator, so the rope op (rotary_emb,
1.53 s in the R47 default: the iGPU's q / k permute + bf16 cast, the NPU rope launches and the copy back) goes away.
- The tile is one head (tile_n 64 = head_dim), so a rotation pair (d, d + 32) is inside one tile. The rope table
  depends only on t = row % T, and a launch step's 256 columns (tile_n x herd_n) are all q, all k or all v, so the
  LUT input is one T x 64 table per column slab: [cos | sin] for q and k, cos 1 / sin 0 for v (exact: x * 1 - y * 0
  = x). Host-built in the drain's blocked layout ([tile_n/8][tile_m/8][8][8] per tile_m rows).
- Rounding: first the default conversion (f32 -> bf16, conv_even), then the rope kernel's ops on those bf16 values
  with ROPE_ROUNDING (the separate rope kernel never sets a mode); check.py builds floor and conv_even.
- L1 per core: + 8 KB (the LUT tile), ~59 KB of 64.
Gate: `check.py` (real L0 data, 16,384 rows, bit-identical to default wqkv kernel -> rope kernel); then nn_npu (4th GEMM
input, LUT built once) + TxModel (skip rotary_emb when wqkv's manifest says epilogue rope) and slorado 50 reads.
