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
2026-12-25 (server, `~/p0/exp/gemm_bfp16w_ares/check/`), random seeded inputs, M per slorado launch, tuned tiles
64/64/64 (default tk2 256, ares tk2 = K), herd 8x4. All passing rows bit-identical to the default kernel.

| case | blocks / segment (grid N) | default ms | ares ms | speedup |
|---|---|---|---|---|
| plain 512x4096 (crf) | 4 (4) | 21.46 | 16.11 | **1.33x** |
| silu 512x4096 (fc1) | 4 (4) | 21.99 | 18.60 | **1.18x** |
| plain 512x1536 (wqkv shape, no rope) | 6 (1) | 7.64 | 5.85 | **1.31x** |
| plain 512x1536 | 3 (2) | 7.85 | 6.87 | 1.14x |
| plain 512x2048 (repro) | 4 (1) | 11.49 | 8.86 | 1.30x |
| plain 512x1024 (upsample) | 4 (1) | 5.04 | 4.25 | 1.19x |
| plain 512x512, M 65,536 (out_proj) | 2 (1) | 5.12 | 5.38 | 0.95x |
| 512x4096 / 512x2048 | 16 or 8 | | ERT timeout | |

- Compiler limit (installed mlir-air 6746658f): 8+ column trips per segment hang. At 16 trips the A slab's memtile lock is
  sized for one trip (init 8 instead of 128; at 6 trips the loop is unrolled and the lock is 48). At 8 trips the lock is
  right (64) and it still hangs, and compiles 6x slower (74 vs 12 s), so a different lowering. Not chased further:
  2-6 trips work, hence the check's cap 6.
- Today's default plain 512x4096 is 21.5 ms, not the sweep's 30.5 ms (pre-vconv), so "silu halves C and is 30% faster"
  no longer holds; the resident-A result is the evidence for DDR traffic.
- Not yet tested: rope_a (wqkv's real kernel, K' 640) and silu with more blocks; projected slorado kernel saving
  ~0.8-0.9 s (fc1 -0.48, wqkv ~-0.28 if rope_a matches plain, crf -0.08; out_proj stays default).
- rope_a (wqkv's real kernel, K' 640, tk2 640, 6 blocks / segment) vs the default rope_a kernel (tk2 128), random x and
  table, marked B chunks: bit-identical, 8.60 -> 6.96 ms (1.24x) (`check/2026-12-25_042325`).

## Promoted 2026-12-25 (R54)
Into `kernels/gemm_bfp16w` (`--a-resident`); fc1, wqkv, crf, upsample. slorado with nothing set: 21.57 -> 20.68 s,
basecalls 50/50 identical. See experimental/README.md.

## G follow-up 2026-12-25 (R57): the "8+ trips hang" is the 6-bit memtile lock
- The A slab's memtile lock starts at (column blocks per segment) x (K steps): 4 -> 32 works, 6 -> 48 works,
  **7 -> 56 works** (new repro plain 512x1792, 7 blocks, grid 1: bit-identical, 10.86 -> 6.81 ms, 1.60x), 8 -> 64
  hangs, 16 -> the compiler emits 8 (hangs). AIE locks are 6-bit, so reads per slab per segment must be <= 63. The
  kernel docstring / build_artifact.py now say so (and assert it).
- Nested column loops (4 x 4): the lock is still sized for one inner trip (8). Not a fix.
- A slab split along K into sub-slabs with their own locks (`a_ksplit`): 16 blocks x 4 sub-slabs, and 8 blocks x 2,
  both fail to compile: "'aie.memtile_dma' op has more than 48 blocks" (memtile DMA block limit).
- tile_k_l1 128 (4 K steps per block): 8 blocks per segment fit one slab (lock 32). Bit-identical to the default
  kernel (tile_k_l1 64). ms per launch, default -> 4 blocks / tk1 64 (promoted) -> 8 blocks / tk1 128:
  plain 512x4096 21.33 -> 16.11 -> **15.31**; silu (fc1) 22.60 -> 18.60 -> **18.25** (`check/2026-12-25_050140`).
  2-5% over the promoted kernels, about the run-to-run spread; ~0.05 s in slorado. Not promoted. 16 blocks with
  tk1 128 needs a 2-way split and fails on the 48-block limit.
- Reading: halving fc1's remaining A reads again buys little, so the GEMMs are now limited elsewhere (B and C traffic,
  or compute: K, inner loop).
