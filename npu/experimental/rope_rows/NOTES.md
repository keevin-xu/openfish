# rope_rows — notes (append-only)

## 2026-12-24 — idea (item A of "What is left after step 5")
Default rope (kernels/rope = mlir-air rope_halfsplit): 8,192 rows per launch, each core moves one 64-value row
(128 B) per DMA and calls the kernel once per row; 9,216 launches per 50 reads, 0.27 ms each, kernel 2.45 s + host
1.3 s. Here: `rope_rows` (rope_rows.cc) takes a block of rows per call (same per-row vector math, no event0/1), each
core owns a contiguous row range and moves `rows_per_dma` rows per DMA; more rows per launch, and nn_npu repeats the
caller's 8,192-row LUT (T * H) to fill a launch (manifest `lut_rows`). Selected with `OPENFISH_NPU_ARTIFACTS_ROPE=<dir>`.
Gate: `check.py` (real layer-0 q / k rows, 262,144 x 64, bit-identical to the default kernel), slorado 50 reads.

## 2026-12-24 — results (slorado ce0358d / openfish 820f89a, branch npu-exp-microkernels)
- Build fix: the launch was named `rope_rows`, the same as the extern -> "redefinition of symbol"; renamed `rope_blocks`.
- `check.py` (`~/p0/exp/rope_rows/check/2026-12-24_152959/`): every config **bit-identical** to the default kernel
  (corr vs CPU fp32 0.999993 for all), time per 8,192 rows:

  | config | rows / launch | rows / DMA | us / launch | us / 8192 rows |
  |---|---|---|---|---|
  | default | 8,192 | 1 | 258.7 | 258.7 |
  | r65536_b32 | 65,536 | 32 | 558.0 | 69.7 |
  | r65536_b64 | 65,536 | 64 | 587.7 | 73.5 |
  | r262144_b32 | 262,144 | 32 | 1672.8 | 52.3 |

- Kernel used in slorado: `build_artifact.py --rows 262144 --rows-per-dma 32` -> `~/p0/exp/rope_rows/artifacts/`
  (rope_d64.elf 9acb00d7). Binary `~/p0/bin/exp-rope/slorado-rocm-npu` de2c04e0 (nn_npu: per-op row-kernel folder,
  LUT period).
  - default settings (`2026-12-24_153600_exp-rope-binary-default_50`): 25.06 s, basecalls identical to R45: the new
    code does not change the default path;
  - `OPENFISH_NPU_ARTIFACTS_ROPE=~/p0/exp/rope_rows/artifacts` (`2026-12-24_153635_exp-rope-rows_50`): inference
    **22.87 s** (25.06), basecalls **50/50 identical**; rotary_emb 3.87 -> 1.50 s; rope 9,216 -> 288 launches, kernel
    2.47 -> 0.54 s, host in 0.73 -> 0.61, host out 0.54 -> 0.19 s; peak RAM 1.70 -> 1.49 GB.
Not promoted. Left in rotary_emb (1.5 s): the iGPU's q / k permute + bf16 cast and the copy back (host in 0.61 s).

## 2026-12-24 — promoted (R47)
Moved into `kernels/rope` (`--rows-per-dma 32 --rows 262144 --lut-rows 8192` -> `artifacts/rope_rows/`), default.env
`OPENFISH_NPU_ARTIFACTS_ROPE`. Kernel object and MLIR identical to this experiment's build. Check run with nothing set
(`2026-12-24_202950_default_check_r47`): 22.73 s, basecalls 50/50 identical to R45. This folder stays as the record.
