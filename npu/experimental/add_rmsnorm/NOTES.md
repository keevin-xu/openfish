# add_rmsnorm — notes (append-only)

## 2026-12-24 — idea (item B of "What is left after step 5")
norm1 / norm2 are two NPU ops today: residual (kernels/axpy, k = alpha * x + y) then rmsnorm (kernels/rmsnorm on k),
1,152 launches each per 50 reads (kernel 0.73 + 1.34 s, host ~1.3 s). One DSL kernel: axpy's `ops.fma` then
weighted_rms_norm's lines, so bit-identical output expected. Gate: `check.py` (real norm1 / norm2 layer-0 data vs the
two default kernels).

## 2026-12-24 — results: blocked (wrong output), not integrated into slorado
All in `~/p0/exp/add_rmsnorm/` (check/, debug/, compile_test/).
1. 8,192 rows per launch does not compile: `aie.dma_start repeat_count 511 out of range [0, 255]`; splitting the row
   loop into nested loops does not help (flattened again). 4,096 rows compiles.
2. Separate weight input: wrong output (real data corr 0.24 vs CPU, default kernels 0.99997). Each core would need 3
   input streams from the shim; with herd 8 the 16 shim channels feeding the array are all used by x and y. Weight
   through L2: "no ShimNOCTile has 1 output channel free" (herd 8), an `aie.connect` routing conflict (herd 4).
3. Weight as row 0 of y's buffer ([weight | y], 2 input streams per core; nn_npu could write that row once into the
   shared buffer): compiles, still wrong. Debug stages on random data, herd 8, M 1024:
   - `rms_only` (one per-row load, = weighted_rms_norm with the weight in row 0): **correct** (corr 0.99999);
   - `add` (k only), `norm_x`, `full` (two per-row loads, x and y): wrong (corr ~0.01), also with multiply + add
     instead of fma, and at herd 4.
   - output row i best matches x row 2i (rows 0, 2, 4, ...): with two per-row input loads per iteration the generated
     data movement does not stream x and y row by row. Not a simple formula (alpha*x[2i] + x[2i+1], + y[2i], + y[i]
     all ruled out). Same family as upstream's rope note (batched DMAs mis-scheduled).
4. Speed, even if it were right: every variant that compiled was slower per 8,192 rows than axpy + rmsnorm
   (fused 1,553 us at 4,096 rows per launch vs 551 + 925 = 1,476 us), so the gain would be host overhead only
   (one op instead of two, ~0.5-1 s per 50 reads, estimate).
Possible ways on (not tried): x and y interleaved row by row into one buffer on the iGPU (one input stream, [x0, y0,
x1, y1, ...]); or a C++ microkernel with block DMAs as in rope_rows (fma + f32 reduction + rsqrt in C++: likely not
bit-identical to the DSL rmsnorm, needs an accuracy measurement).

## 2026-12-24 — retry: works, bit-identical (v3, `design="xy"`); the earlier "blocked" was my design
Root cause of v1's wrong output, found by reading the compiled IR and a per-stage random-data test (`debug_stages.py`):
1. v1 had **three** L1 input transfers per core (weight once, x and y per row; the weight as row 0 of y's tensor is
   still a separate transfer), and a core has **2 input DMA channels**. aircc then made the channels packet-switched
   (`channel_type = "npu_dma_packet"` in placed.air.mlir; the correct one-load stage stays circuit-switched). Not the
   ping-pong pass: `--omit-pingpong L1` gives byte-identical aie.air.mlir.
2. v2 (`design="ch"`: explicit channels, weight sent ahead of the x rows on x's channel, 2 flows per core): y exact,
   x wrong: the core side lowers all gets of one channel into one repeating ring of buffer descriptors, so the one-off
   weight get takes every third x row (out = x0, x1, x3, x4, x6 ...; copy_w right in exactly 16 rows = 2 per core). A
   put dependency does not change it (the ordering problem is on the core side).
3. v3 (`design="xy"`): x and y interleaved per row, XY [M, 2N] = [x_row | y_row], one transfer per row on one
   channel; the weight alone on the other. Compiles circuit-switched; copy_x / copy_y / copy_w exact on all rows.
   ops.fma does not take a row of the [2, N] buffer, so the halves are copied into row buffers first (exact).
`check.py` (default design xy; `~/p0/exp/add_rmsnorm/check/2026-12-24_211232/`): norm1 and norm2 **bit-identical** to
axpy + rmsnorm (0 of 8,388,608 values differ each; corr vs CPU 0.999976 / 0.999970, same as default). Kernel time per
8,192 rows: fused 1,463 us (4,096 rows per launch) vs axpy 547 + rmsnorm 919 = 1,466 us: equal. So in slorado the gain
would be the op and its intermediate k (one launch set and its copies instead of two), with the iGPU writing x and y
interleaved (2-D copies) instead of two plain copies; not measured.
Rule learned: per core at most 2 input flows, and a one-off transfer cannot share a core input channel with
per-iteration transfers.
Not done: slorado integration (nn_npu op + TxModel norm call site); blocks of rows per DMA (as rope_rows: would also
lift the 4,096-row limit, which is a per-row-BD repeat count, and likely speed up the kernel itself).

## 2026-12-24 — blocks of rows (v4, `design="blk"`): no gain; v3 at 8,192 rows per launch is the best
Correction first: check.py's workers re-parsed their own arguments and reset FUSED_DESIGN / FUSED_OMIT_PINGPONG to the
defaults (fixed: the parent sets them, eec893b). So the earlier `--omit-pingpong L1` test never applied, and the first
v4 sweep ran v3. Redone:
- v1 at 2,048 rows, ping-pong on (15 buffers per core) and really off (8 buffers): both wrong (corr 0.24-0.26), both
  with 3 packet-switched channels. Ping-pong is not the cause; 3 input flows per core are (as concluded before, now
  measured).
- Real data, norm1 + norm2, all PASS bit-identical unless noted, us per 8,192 rows (axpy + rmsnorm ~1,442-1,452):

  | design | rows per transfer | rows per launch | fused us / 8,192 rows |
  |---|---|---|---|
  | xy (v3) | 1 | 4,096 | 1,464 |
  | xy (v3) | 1 | **8,192** | **1,231 (1.18x)** |
  | blk (v4) | 4 | 8,192 | 1,313 |
  | blk | 8 / 16 | 8,192 | link fails: `.text` overflows program memory by ~6.1 KB (rows unrolled at trace time) |
  | blk | 32 | 8,192 | L1 96 KB > 64 KB |

  (`~/p0/exp/add_rmsnorm/check/2026-12-24_2117xx`, log `~/p0/exp/add_rmsnorm/sweep.log`.) v3 compiles at 8,192 rows
  with the channel design (the v1 limit was the auto-lowered loads' DMA repeat count).
- Why blocks do not help here, unlike rope_rows: a rope row is 64 values, so the per-row DMA dominated; here a row
  moves 2 KB in and 1 KB out, the transfer cost is already amortized, and the per-row math (two copies of the xy
  halves, fma, f32 reduction, rsqrt, two multiplies: ~1.2 us per row per core) is the limit. Faster would need less
  per-row work (e.g. no half copies, if ops.fma accepted a row of the packed buffer), not bigger transfers.
