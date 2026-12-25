# sdp_attn — M: the iGPU attention (branch igpu-sdp-attn; notes append-only)

## 2026-12-25 — steps 1 and 2 (ledger R65)

Code: `probe_backends.py` (this folder). It runs against slorado's ROCm libtorch (`~/torch-rocm72/libtorch`: torch
2.9.1+rocm7.2.1, aotriton 0.11.1 with gfx11xx images). Python setup: `~/p0/exp/sdp_attn/py/torch` is a symlink to that
libtorch, run with `~/airenv/bin/python`, `LD_LIBRARY_PATH=/opt/rocm/lib`, no npu-env. Logs: `~/p0/exp/sdp_attn/probe1.log`,
`probe2.log`.

Shape: one SUP layer call, q / k / v [N 128, T 1024, H 8, D 64] f16, window: query i sees keys [i − 127, i + 128].

**Step 1, which backends run on gfx1151** (ms per layer call; slorado makes 36 per 50 reads):

| path | default | `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` | vs fp32 reference (max / mean) |
|---|---|---|---|
| slorado today (12 splits + bool mask, default backend) | **155.2** (= math) | **9.1–9.4** (= efficient) | 0.37 / 5.2e-5 |
| same, math forced | 155.4 | 155.5 | 0.37 / 4.6e-5 |
| same, efficient forced | no kernel | 9.3 | 0.37 / 5.2e-5 |
| same, flash / cudnn forced | no kernel | no kernel | — |
| one call over all T, full mask: math / efficient | 327 / no kernel | 328 / 22.2 | 6e-4 / 1.5–2.2e-5 |
| `_flash_attention_forward` with window (127, 128) / (128, 127) | 25.5 / 20.8 | 25.4 / 20.6 | 0.81 / 2.9e-3 (window not matched) |
| flash, no window (timing only) | 10.4 | 10.4 | — |

- **Today's 5.6 s `sdp_attn` is torch's math fallback** (155 ms × 36). aotriton's kernels are gated off for gfx1151
  unless `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is set.
- With the flag, the unchanged slorado code picks the memory-efficient kernel. That is **16.5× faster** and differs
  from math only at f16 rounding (max 4.9e-4, mean 1.4e-5).
- Flash with a window is slower than that and does not reproduce the mask (mean error 2.9e-3), so it is not usable.
- **Side finding:** today's split key spans are `[qb − 128, qe + 127)`, but the mask allows up to i + 128. So the last
  query row of each of the 12 blocks loses its farthest key. That is the 0.37 max error vs fp32 in every split path.
  A span of `[qb − 127, qe + 128)` (v_fix below) brings it to 6e-4. Not changed: it changes basecalls, and it is in
  thirdparty/dorado's TxModel.
  - TxModel's unused flash branch passes the window as (left 128, right 127); bonito / the mask mean (127, 128).

**Slorado with only the flag** (default config, R63 binaries): run `2026-12-25_234225_exp-sdp-aotriton_50`.
- Inference **12.532 s** (R63 16.765 s, −4.23 s, −25%). `sdp_attn` 5.654 -> 0.901 s; other stages within noise.
- Basecalls 13/50 identical to R63, total bases +0.0055%.
- Accuracy (`scripts/calculate_basecalling_accuracy.sh`, hg38noAlt): median **0.971049**, mean 0.9340, n 58. R63
  measured the same way: median 0.968647, mean 0.9359, n 57. Within 50-read noise.

**Traced run** (`2026-12-25_234740_exp-sdp-aotriton_trace`):
- 12.40 s, 50/50 identical to the untraced run.
- `sdp_attn` 0.396 s: the first call 61 ms (aotriton kernel load), the other 35 ~9.5 ms (= the probe). iGPU work in
  it: aotriton kernels 0.295 s, casts 0.026 s.
- The untraced run's 0.90 s is most likely a slower, cold first load.
- New picture: NPU busy 6.97 s (56%), iGPU 2.25 s, neither 3.18 s.

**Step 2, trimming around the call** (probe, all bit-identical to step 1's path):

| variant | ms |
|---|---|
| cached f16 bias per split | 9.87 |
| the same, 16-aligned rows | 9.77 |
| `_efficient_attention_forward` on N T H D views (no permute, no bias conversion) | **8.92** |

The best saves ~0.2 ms per call (~7 ms per run). In slorado, the steady-state calls already run at kernel time and
casts are 0.03 s, so there is nothing material left. **Not implemented**: no TxModel change.

Status: the win is the env var alone. Not in `configs/default.env` yet (promotion = one line there).
