# gemm_bfp16w_l2pp — notes (append-only)

## 2026-12-24 — idea (item C of "What is left after step 5")
The bfp16w GEMMs' cores wait 34-38% of their cycles (ktrace, fc1 after vconv; fc2). The design stages each K chunk
(tile_k_l2) of A and B from L3 into one L2 buffer set at segment scope, then enters the herd for that chunk
(`for k2 in air.sequential(K / tile_k_l2)`). With one buffer set the next chunk's load has to wait until the herd has
finished reading the current one, so L3 -> L2 transfer and multiply alternate. mlir-air's automatic ping-pong
(`air-label-scf-for-to-ping-pong`) only duplicates allocs inside the loop and refuses a loop whose body has an opaque
call on a herd argument (the accumulator), so it does not apply here.
Change: two L2 buffer sets in rotation, K-chunk loop unrolled at trace time (K / tile_k_l2 = 2 for fc1 / wqkv /
out_proj / upsample, 4 for fc2), so chunk k2 + 1's load has no dependency on chunk k2's herd. Same microkernel and
same order of accumulation: output must be bit-identical.
Gate: `experimental/compare_bfp16w.py --candidate experimental/gemm_bfp16w_l2pp` (5 shapes, herd 8x4, bit-identical +
timing); if faster, slorado 50 reads with the kernels swapped in.

## 2026-12-24 — result: not needed, and the manual version does not compile
- Compiled default fc1 (`kernels/gemm_bfp16w/build_m32768_k512_n4096_tm64_tn64_k164_k2256/air_project/aie.air.mlir`,
  server): each memtile already holds **two** L2 A slabs (`buf214`, `buf215`: 1x64x256 bf16) and two L2 B slabs
  (`buf198`, `buf199`: 1x4x4608 i8), and each core two L1 A tiles (`buf0`, `buf3`) and two L1 B tiles (`buf1`,
  `buf2`). So the installed mlir-air (6746658f) already ping-pongs both the L3 -> L2 and the L2 -> L1 transfers of
  this design; the premise of item C (serial L2 loads) was wrong. (The Mac clone's newer
  `air-label-scf-for-to-ping-pong` rules were what suggested otherwise.)
- The manual version (two L2 sets, K-chunk loop unrolled) fails to compile: every unrolled `ops.load` gets its own
  channel, "no ShimNOCTile has sufficient DMA capacity for 0 input/1 output channels near centroid column 3"
  (`~/p0/exp/gemm_bfp16w_l2pp/compare/2026-12-24_203605/`). Not pursued further.
- What the waiting probably is instead (estimate, not measured): L2 -> L1 stream bandwidth. Per 64-deep K step a core
  receives an 8 KB A tile and a 4.6 KB B tile over 32-bit streams (~2,048 cycles for A) while the multiply for that
  step is far shorter, so the cores wait even with double buffering. Fewer bytes per multiply (bfp16 activations,
  item E / step 4; larger tile_n, which failed to compile in the 12-23 sweep at tile_m 64) is the lever, not overlap.
