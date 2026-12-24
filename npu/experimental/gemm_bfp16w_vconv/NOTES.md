# gemm_bfp16w_vconv — notes (append-only)

## 2026-12-24 — idea
Step 1 of the microkernel plan (`../README.md`, `../../ktrace/README.md`). ktrace (R40/R41): the bfp16w kernel's
fp32 -> bf16 output conversion is 54% of each core's cycles at fc1 and 24% at fc2, 24,840 cycles per 64x64 tile
(6.06 per value): Peano compiles mlir-air's per-value loop into extract + whole-register `vconv.bf16.fp32` + insert.
Change: one `vconv` per 16 values (`acc.to_vector<bfloat16>()`). Same instruction and rounding, so the output should
be bit-identical.

Gates: `compare.py` (5 default shapes, 8x4, bit-identical + example gate, timing), ktrace fc1 after, slorado 50 reads
with `OPENFISH_NPU_GEMM_ARTIFACTS=~/p0/exp/gemm_bfp16w_vconv/artifacts/gemm_bfp16w_tuned` (basecalls vs the default).

## 2026-12-24 — results (slorado fbbbac9 / openfish ada233d, branch npu-exp-microkernels)
- `compare.py` (`~/p0/exp/gemm_bfp16w_vconv/compare/2026-12-24_110413/`), herd 8x4, default settings: output
  **bit-identical** to the default kernel at all 5 shapes, gates pass. ms per launch default -> vconv:
  fc1 30.53 -> 20.81 (1.47x), fc2 8.72 -> 8.02 (1.09x), wqkv 11.79 -> 7.21 (1.63x), out_proj 7.98 -> 4.91 (1.63x),
  upsample 8.01 -> 5.01 (1.60x).
- ktrace fc1 after (`~/custom-profiling-logs/ktrace/2026-12-24_112212_gemm_bfp16w_vconv_fc1_all/`): conversion
  24,840 -> **2,310 cycles per tile** (0.56 cycles per value; Peano now emits `vst.conv.bf16.fp32`, a store that
  converts), share 54.0% -> 9.8%. New breakdown: matmul 52.7% (K loop 33.9%), conversion 9.8%, zeroing 3.3%,
  **outside 34.3%** (was 16.2%), input port busy 32.7% (was 17.4%), lock requests per 100k cycles 36 -> 68. One output
  tile ~40.3k -> ~25.2k cycles per core. With the conversion gone, fc1's cores now wait for data, like fc2's: that is
  why the GEMMs gain 1.5-1.6x, not the ~2x the old conversion share suggested.
- slorado 50 reads, default binary 4d13c701 + `OPENFISH_NPU_GEMM_ARTIFACTS=~/p0/exp/gemm_bfp16w_vconv/artifacts/gemm_bfp16w_tuned`
  (`~/custom-profiling-logs/2026-12-24_111955_exp-vconv_50/`): inference **35.88 s** (default 37.21), basecalls
  50/50 identical to the default. bfp16w NPU kernel time 8.51 -> 5.92 s (fc1 4.43 -> 3.05, wqkv 1.66 -> 1.02,
  fc2 1.30 -> 1.12, out_proj 0.56 -> 0.35, crf 0.49 -> 0.34).

## 2026-12-24 — promoted to the default (openfish e12d053's parent, slorado e12d053)
The change is now in `kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc` (UPSTREAM.md there records it); the default kernel
set `artifacts/gemm_bfp16w_tuned` is rebuilt from it. This folder stays as the record of the experiment (its copy
is the same code except the ktrace.h include path). See `../README.md` "Promoted to the default".
