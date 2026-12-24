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

## 2026-12-24 — result: blocked (does not compile; slorado not attempted)
`check.py` runs `~/p0/exp/gemm_bfp16w_rope/check/2026-12-24_2045xx..2052xx`; the separate path ran every time
(default wqkv kernel 3.69-4.09 ms per 16,384 rows, rope kernel 1.69-1.82 ms per 262,144 rows = the same rows), the
fused kernel never compiled:
1. LUT L2 buffer split per core row like A (`[herd_m, tile_m * tile_n]`): reshape of an integer-indexed L3 view
   refused (`(1, 32768) view ... axes 0 and 1 are not contiguous`); with a flat LUT tensor, "no ShimNOCTile has
   sufficient DMA capacity". The default wqkv design already uses 12 of the 16 shim input channels (A on all 8
   columns, B on columns 0-3; `aie.shim_dma_allocation` in the default build), so 8 more do not fit.
2. LUT as 4 slabs (`[4, 2 * tile_m * tile_n]`, `l2_lut[tx // 2, ...]`): not split by the compiler (one channel), and that
   channel opened a 9th logical shim tile (AIR groups shim channels by the memtile they feed; pre-placement IR in
   `~/p0/exp/gemm_bfp16w_rope/debug/pre_place.mlir`); aie-place-tiles runs with `merge-logical-tiles=false`
   (hard-coded in aircc) and there are 8 shim tiles -> same error.
3. LUT load moved after the K loop (channel order): the LUT channel still got its own (9th) logical shim tile
   (`pre_place2.mlir`).
4. 4 unsplit LUT buffers pinned to memtile columns 4-7 (`air.alloc(column=, split=False)`; those shims have one free
   input channel each) and a per-row `ops.branch(tx ...)` choosing the buffer in the drain herd (the pattern of
   flash_attention/attn_npu2_temporal_causal.py): **aircc crashes** in air-to-aie, `std::vector<Operation*>::front()`
   assertion on an empty vector (reproduced with `air-opt -air-to-aie` on `placed.air.mlir`). Compiler bug; stopped.
Way on (not tried): carry the LUT inside A as 64 extra K columns with zero weights (A' [M, K + 64], tile_k_l2 192 ->
3 K chunks), so it uses A's existing channels. Costs: +12.5% A bytes and multiply steps in wqkv (A delivery is what
the GEMMs wait on), the matmul extern copying the last K step's A tile into a segment-shared L1 buffer for the drain,
and a strided iGPU copy of x into A' per launch (the LUT columns are constant: launches are T-aligned). Estimated net
~1 s of the 1.53 s rotary_emb, unmeasured.
