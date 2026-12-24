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
