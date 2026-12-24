# gemm_bfp16w_silu — notes (append-only)

## 2026-12-24 — idea (step 5, fused epilogue fc1 + silu_mul)
In the default, fc1 writes [rows, 4096] bf16, then the silu_mul NPU op reads it back and writes [rows, 2048]
(silu_mul: 2.7 s NPU kernel + ~1.8 s copies per 50 reads). Fused: fc1's kernel applies silu(gate) * y in each
core before writing, so it writes [rows, 2048] and silu_mul disappears. fc1's weight rows are interleaved per 32 on
the host so each 64-column output tile holds 32 y columns and the matching 32 gate columns.
Integration: nn_npu reads the manifest's `out_n` (output columns) and `openfish_npu_gemm_out_n()` tells TxModel; the
fused kernel is selected per op with `OPENFISH_NPU_GEMM_ARTIFACTS_FC1=<folder>` (no new switch).
Gates: `check.py` (bit-identical to default fc1 kernel + silu_mul kernel on real layer-0 data), slorado 50 reads.

## 2026-12-24 — results (slorado 2b81019 / openfish 75c3a93, branch npu-exp-microkernels)
- `check.py` (`~/p0/exp/gemm_bfp16w_silu/check/2026-12-24_120627/`), real layer-0 data (dump_sup16, 4096 rows),
  default fc1 tiles 64/64/64/256, herd 8x4: with `SILU_ROUNDING=floor` the fused output is **bit-identical** to the
  default fc1 kernel followed by the silu_mul NPU kernel (0 of 8,388,608 values differ; so the standalone silu_mul
  kernel runs in floor rounding); with conv_even 5.6 M values differ (max 0.031). Correlation with the CPU fp32 dump
  0.999825 either way. Time at 4096 rows: fused 3.39 ms vs 3.18 (fc1) + 2.20 (silu_mul) = 5.39 ms.
- Production kernel: `build_artifact.py --m 32768 --k 512 --n 4096 --tile-m 64 --tile-n 64 --tile-k-l1 64
  --tile-k-l2 256` -> `~/p0/exp/gemm_bfp16w_silu/artifacts/` (manifest out_n 2048, epilogue silu_mul).
- slorado 50 reads, binary `~/p0/bin/exp-silu/slorado-rocm-npu` 344bbd36 (TxModel fused path + nn_npu out_n):
  - default settings (`2026-12-24_*_exp-silu-binary-default_50`): 29.92 s, basecalls identical to the default:
    the new code does not change the default path;
  - `OPENFISH_NPU_GEMM_ARTIFACTS_FC1=~/p0/exp/gemm_bfp16w_silu/artifacts` (`2026-12-24_*_exp-fc1-silu_50`):
    inference **25.00 s** (default 29.62), basecalls **50/50 identical**; ff stage 10.9 -> 6.1 s; fc1 kernel 3.14 s
    (was fc1 3.07 + silu_mul 2.68 s), silu_mul no longer runs; crf keeps the normal kernel (shared K x N, own folder).
Not promoted. Remaining part of step 5: wqkv + rope (needs the rope LUT as a second GEMM input; not done).

## 2026-12-24 — promoted (R45)
Merged into `kernels/gemm_bfp16w/` as `--epilogue silu_mul` (the function under `#ifdef OPENFISH_EPILOGUE_SILU_MUL`);
object and MLIR identical to this folder's. Default kernel `artifacts/gemm_bfp16w_silu/`, `configs/default.env` sets
`OPENFISH_NPU_GEMM_ARTIFACTS_FC1`. Check run: basecalls 50/50 identical to R43, 26.73 s (conv iGPU wait +1.5 s vs R44,
fused stages equal). This folder stays as the record; new work goes in `kernels/`.

