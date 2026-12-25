# gemm_bfp16w_pa — I (first part): fc2 reads bfp16 activations written by fc1's epilogue

Copy of `kernels/gemm_bfp16w` (after R56). fc1 (+ silu_mul, resident A) writes its output as fc2's packed A tiles,
and fc2 reads them instead of bf16 rows.

## Why bit-identical
fc2's microkernel converts each 8x8 bf16 block of its A tile in the K loop: `accA = A0` (exact), then
`accA.to_vector<bfp16ebs8>()` under conv_even (one shared exponent per row of 8 K values). fc1's silu output is in
8x8 blocks [r][t] (rows x output columns), so one row of a block is exactly one of fc2's bfp16 blocks. The new fc1 drain
(`f32_silu_mul_to_bfp16_mn`) computes the bf16 values with the unchanged silu steps, then applies fc2's conversion
(same assignment, same conv_even) and writes the 72-byte blocks in fc2's L1 order. fc2 (`matmul_bfp16_x_bfp16_packed_f32`)
pops them: same mmuls, same order.

## Layout
- fc1 segment block = 512 rows x 128 output columns (4 cores of 32), exactly one fc2 K chunk (tile_k_l1 128). Each
  core writes [m_b pair (4)][n_b (4)][2][72] = 2,304 bytes; the memtile places it at column slot ty of the
  9,216-byte tile [m_b pair][k_b = ty * 4 + n_b][2]; C = [M / 64, 16, 4, 4, 576] bytes (= [M / 64, 16, 9216]).
- fc2: A [M / 64, K / 128, 9216] bytes (like B); L2 [8, 4, 9216]; one contiguous tile per K step into L1 (9 KB instead
  of 16 KB).
- Pairs: the first packed fc2 loop popped four block streams (A rows z, z + 1; B columns j, j + 1); AIE2P has two
  stream-state registers, so it spilled them every step (~19 bundles vs 5) and fc2 ran 0.74x. Storing the blocks used
  together next to each other (A row-block pairs from fc1's drain, B column-block pairs from the host packer:
  `pairs_b`, nn_npu `b_pairs`) leaves one A and one B stream: ~8 bundles, no spills.

## Results (server `~/p0/exp/gemm_bfp16w_pa/check/`, random seeded inputs, M 32,768, ms per launch)
| | default | packed | speedup |
|---|---|---|---|
| fc1 + silu (resident A, 4 blocks) | 18.75 | 17.26 | 1.09x (writes 75 MB instead of 134 MB) |
| fc2 (64/64/128/512), 4 streams | 7.97 | 10.77 | 0.74x (first version) |
| **fc2, pairs** | 7.85 | **5.33** | **1.47x** |

fc2's output **bit-identical** in both versions (0 of 16,777,216). `2026-12-25_051455`.
Projected in slorado (144 launches each): kernels fc1 2.69 -> ~2.48 s, fc2 1.12 -> ~0.76 s; iGPU copies fc1 out and
fc2 in shrink to 56% (~0.31 + 0.56 -> ~0.48 s). About 0.9-1.0 s.

## Integration
- nn_npu: manifest flags `pack_out` (fc1), `a_bfp16` + `b_pairs` (fc2); `linear_dev_impl` works in bytes per row
  (packed rows: N * 9 / 8; launches start on 64-row groups); weights reordered into column-block pairs when `b_pairs`;
  the stale-output guard treats packed bytes as stale only while the whole tail is still 0xFF; host path refuses packed
  kernels; `openfish_npu_gemm_packed(op, K, N)` (bit 1 writes, bit 2 reads).
- TxModel GatedMLP (HAVE_NPU): when fc1 is fused (silu) and writes packed tiles, fc2 reads them, zero-copy, no fc2
  bias: fc1's output is a uint8 tensor [rows, 2304] passed straight to fc2.
- Artifacts: `build_artifact.py` here, `--epilogue silu_mul_bfp16` (fc1) and `--a-bfp16` (fc2).

## slorado (2026-12-25, R58; not promoted)
Experiment binaries `~/p0/bin/exp-pa/` (slorado ecb2876, rocm-npu 43181bb8), artifacts `~/p0/exp/gemm_bfp16w_pa/artifacts/`
fc1 (gemm_bfp16w_silu_ares_pack, b0fe6c3c) and fc2 (gemm_bfp16w_abfp16, ea1908e2); default settings +
OPENFISH_NPU_GEMM_ARTIFACTS_FC1 / _FC2, 50 reads, unprofiled (`2026-12-25_052042_exp-pa_50`):
- basecalls **50/50 identical** to R56; inference 18.59 s (R56 check 20.00 cold iGPU, R55 warm 18.67), wall 20.57 s.
- **ff 5.51 -> 4.71 s** (R55 5.39): fc1 kernel 2.686 -> 2.510, fc2 kernel 1.124 -> 0.788, fc1 host out 0.311 -> 0.222,
  fc2 host in 0.558 -> 0.416.
- Other stages noisier than usual this run (addrmsnorm kernel 1.098 vs 0.92-0.98, crf host in 0.305 vs 0.13; iGPU at
  19 W at the start), so the total moves less than ff. Peak RAM 1.80 GB.

## Promoted 2026-12-25 (R59)

Copied into `kernels/gemm_bfp16w` (ktrace include path back to `../common`); `ir_same.py` here shows the 9 existing
configs give the same IR as before. Rebuilt fc1 ELF is byte-identical to this folder's (b0fe6c3c); fc2 differs in 8 bytes
of a small PDI section plus the UID note, which change on every build (three builds, three hashes). Default check
`2026-12-25_081518_default_check_r59`: 50/50 identical, 18.63 s, ff 4.72 s.
