# gemm_bfp16w_ares — G: A rows resident in L2 across all column blocks

Copy of `kernels/gemm_bfp16w` (openfish d438378 parent state). Only `matmul_bf16_x_bfp16.py` changes:
`build_module(..., a_resident=True, n_per_seg=None)`. The microkernel `mm_bf16_x_bfp16.cc` is unchanged.

## Why
The default design's launch grid is (M / l2_m, N / l2_n) with l2_m = 64 x 8 = 512 rows and l2_n = 64 x 4 = 256 columns,
and every segment loads its own A rows and B columns. So A is read from DDR N / 256 times and B M / 512 times. On paper
one fc1 launch (M 32,768, K 512, N 4,096) moves A 537 MB + B 151 MB + C 134 MB (silu output) = ~0.82 GB in 21.7 ms
(~38 GB/s); plain (C 268 MB) ~0.96 GB in 30.5 ms (sweep 2026-12-23). axpy reaches ~39 GB/s. The silu epilogue halving
C took 30.5 -> 21.7 ms at the same compute, and wqkv got 16% slower when its A grew 25% (R52): both point at DDR
traffic.

## Design
- `tile_k_l2 = K` (one K chunk), A [herd_m, tile_m, K] in L2 loaded once per segment, then
  `for nj in air.sequential(n_per_seg)`: zero herd, B [herd_n, K / tile_k_l1, tile_bytes] for column block nj, the
  matmul herd (all K steps against the resident slab), drain herd, C store. Launch grid (M / 512, N / 256 / n_per_seg).
- Per output tile the K order and the microkernel calls are the default's, so the output should be bit-identical.
- A traffic at fc1: 537 -> 34 MB; total 0.82 -> ~0.32 GB per launch (silu), 0.96 -> ~0.45 GB (plain).

## Budget (on paper, before hardware)
- Streams: the same flows as the default (A L3 -> L2 per memtile, B L3 -> L2, C L2 -> L3, A / B L2 -> L1, drain
  L1 -> L2); no new channels.
- L2 (8 memtiles x 512 KB): A 512 KB (single, outside the loop) = 64 KB per memtile if split per herd row; B 147 KB
  (x2 if ping-ponged), C 256 KB (x2); worst case ~200 KB per memtile.
- L1: unchanged (l1_a, l1_b, acc, drain); K steps per herd entry 8 (even).
- Checked on the server before running: the non-resident path's air.mlir is identical to the kernel's (plain and
  silu); the resident module has A [8, 64, 512] loaded once outside a 16-trip scf.for carrying B and C.

## Results
