# gemm_bfp16w_vconv — notes (append-only)

## 2026-12-24 — idea
Step 1 of the microkernel plan (`../README.md`, `../../ktrace/README.md`). ktrace (R40/R41): the bfp16w kernel's
fp32 -> bf16 output conversion is 54% of each core's cycles at fc1 and 24% at fc2, 24,840 cycles per 64x64 tile
(6.06 per value): Peano compiles mlir-air's per-value loop into extract + whole-register `vconv.bf16.fp32` + insert.
Change: one `vconv` per 16 values (`acc.to_vector<bfloat16>()`). Same instruction and rounding, so the output should
be bit-identical.

Gates: `compare.py` (5 default shapes, 8x4, bit-identical + example gate, timing), ktrace fc1 after, slorado 50 reads
with `OPENFISH_NPU_GEMM_ARTIFACTS=~/p0/exp/gemm_bfp16w_vconv/artifacts/gemm_bfp16w_tuned` (basecalls vs the default).
