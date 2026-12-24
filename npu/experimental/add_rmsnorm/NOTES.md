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
