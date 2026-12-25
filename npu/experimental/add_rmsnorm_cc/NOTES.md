# add_rmsnorm_cc — H: fused deepnorm residual + RMSNorm with a hand-written microkernel (+ B's integration)

`out = rmsnorm(alpha * x + y) * w`, x = residual stream, y = sublayer output (SUP norm1 / norm2, N = 512).
Data movement = experimental/add_rmsnorm v3 (XY [M, 2N] = [x_row | y_row] on XYIn, the weight once on WIn, OOut),
with rows_per_dma rows per transfer; the per-row math is `add_rmsnorm_rows` in `add_rmsnorm.cc`.

## Matching the DSL kernels bit for bit (read from their lowered LLVM IR, B's v3 build 2026-12-24_211855)
- k = bf16(y + alpha * x): `bf.mac.conf` into an f32 accumulator, one rounding; alpha is the bf16 constant 0x401D.
- squares exact in f32 (`bf.mul.conf`, no bf16 rounding of k * k), accumulated per lane over the 32 chunks in order;
  lane tree by `vshift` 32 / 16 / 8 / 4 bytes (lane 0 += lane 8, 4, 2, 1).
- `fmul` by 1/512 then `fadd` 1e-5 (scalar f32, not fused), `llvm.aie2p.invsqrt`, `fptrunc` to bf16.
- out = bf16(bf16(k * rs) * w).
- bf16 conversions round with mode **floor**: control register 1 = 0 (probed: aie::rounding_mode::floor = crRnd 0,
  conv_even = 12). Register 9 = 1 is set in every core preamble and is not the rounding mode.

## Results (server `~/p0/exp/add_rmsnorm_cc/check/`, real L0 norm1 + norm2, 16,384 rows each, us per 8,192 rows)
Default = kernels/axpy + kernels/rmsnorm (1,456-1,464). All C++ rows bit-identical on both norms (0 of 8,388,608).

| microkernel | rows / launch : rows / DMA | us | speedup |
|---|---|---|---|
| v1: one row at a time, three passes, k in the output row | 8192 : 1 / 4 / 8 | 1,277 / 1,252 / 1,256 | 1.14-1.16x |
| copy only (out = x, same DMA; diagnosis) | 8192 : 1 / 4 | 515 / 534 | — |
| **v2: 4 rows interleaved, passes 1+2 fused, k scratch, exact 1/N** | 8192 : 4 / 8 | 753 / **729** | 1.95x / **2.01x** |

- v1 was as slow as the DSL: the disassembly showed unpipelined loops (~8 bundles per 16-value chunk, mostly nops),
  one serial 32-add chain per row, and the f32 multiply by 1/512 as a library call (`jl`).
- v2: rows in groups of 4 with `clang loop unroll(full)` on the row loops (their add chains overlap; the per-row add
  order is unchanged), pass 1 (k) fused into pass 2 (squares), k into a static scratch so the last pass reads and
  writes different buffers, `ss * 2^-9` as an exponent subtract when the result stays normal (exact; the multiply
  otherwise). The group loop is ~22 bundles per chunk for 4 rows, with some accumulator spills.
- Data movement alone is ~0.52 ms per 8,192 rows (8 cores, one input stream each), so v2 (0.73 ms) is close to it.
  More would need more input streams (memtile distribution to more cores) or fewer spills.
- B's note that the per-row math is the limit was right; v1 just was not faster math.

## Integration (B)
- nn_npu: op `addrmsnorm` (`addrmsnorm_npu_dev_bf16`, kernel `addrmsnorm_n512`, folder
  OPENFISH_NPU_ARTIFACTS_ADDRMSNORM or OPENFISH_NPU_ARTIFACTS): `run_rows_dev` with a second input writes XY rows by
  two `hip_copy_2d_async` (x into the left half, y into the right); weight as rmsnorm's; manifest alpha_bits checked
  against the model's alpha.
- TxModel `run_norm` (HAVE_NPU): when `addrmsnorm` is in OPENFISH_NPU_OPS and OPENFISH_NPU_ZEROCOPY, x and the sublayer
  output are cast to bf16 exactly as the residual (axpy) path does and passed in one call.
- Artifact: `build_artifact.py --out-dir DIR` (m 8192, rows_per_dma 8).

## slorado (2026-12-25, R55; not promoted)
Experiment binaries `~/p0/bin/exp-addrms/` (slorado d8af539, rocm-npu f93f5141), artifact
`~/p0/exp/add_rmsnorm_cc/artifacts/addrmsnorm_n512.elf` (a475f90b, m 8192, rows_per_dma 8). Default settings + `addrmsnorm`
in OPENFISH_NPU_OPS + OPENFISH_NPU_ARTIFACTS_ADDRMSNORM, 50 reads, unprofiled:
- `2026-12-25_044126_exp-addrmsnorm_50_rerun`: basecalls **50/50 identical** to R54; inference **18.67 s** (R54 20.68 s),
  wall 20.26 s. norm1 1.747 -> 0.992 s, norm2 1.613 -> 0.920 s; addrmsnorm kernel 0.980 s (rmsnorm 1.266 + residual
  0.708 before), host in 0.579 (0.36 + 0.58), out 0.176 (0.19 + 0.17). ff 5.67 -> 5.39, conv_stack 2.38 -> 2.22 (others
  within noise). Peak RAM 1.76 GB (1.80).
- The first run (`2026-12-25_044034_exp-addrmsnorm_50`, started right after the binary build, load avg 3.0): same
  basecalls and norm times, inference 20.15 s, with conv's host out 0.085 -> 1.235 s (an iGPU wait; conv is untouched
  by this change). Re-run once at load 2.1: conv normal (host out 0.068 s).
