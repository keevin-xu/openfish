# gemm_bf16_convpad — notes (append-only)

## 2026-12-24 — idea
Step 2 of the microkernel plan (`../../ktrace/README.md`). conv's native GEMM (kernels/gemm_bf16, fused-cast) runs at
~58 cycles per 8x8x8 block (R41) on im2col shapes padded to K % 256 and N % 512: conv1 computes 256x512 for a real
5x64, conv2 512x512 for 320x64, conv3 768x512 for 576x128, conv4 1280x512 for 1152x128, conv5 768x512 for 640x512.
Build the same kernel (microkernel and design code unchanged; only tile_n / herd_n / tile_k_l2 / M) at K padded to 32
and N to 64, and let slorado pad to those (`OPENFISH_NPU_CONV_PAD_K=32`, `OPENFISH_NPU_CONV_PAD_N=64`, new in
thirdparty/dorado/CRFModel.cpp; defaults 256 / 512 = unchanged).

`build_pick.py`: candidates per layer, fp32-reference check, timing at 8 x herd_n, fastest passing kernel per layer into
`~/p0/exp/gemm_bf16_convpad/artifacts/`, and today's padded kernels timed for the before/after.

## 2026-12-24 — results (slorado fbbbac9 / openfish ada233d, branch npu-exp-microkernels)
- `build_pick.py` (`~/p0/exp/gemm_bf16_convpad/2026-12-24_111328/`), herd 8 x herd_n, fp32-reference check (all pass,
  correlation 0.999997, same as the padded kernels). Best split per layer and ms per launch, padded -> real size:
  conv1 32x64, tile_n 16 x herd_n 4: 12.29 -> 1.20; conv2 320x64, 16 x 4: 10.94 -> 2.50; conv3 576x128, 32 x 4:
  15.42 -> 7.18; conv4 1152x128, 32 x 4: 23.87 -> 6.52; conv5 640x512, 128 x 4: 15.24 -> 13.27. herd_n 1 (8x1) does
  not build/run; herd_n 2 is always slower than 4. Per slorado call group (one call per layer): 172.5 -> 38.0 ms
  (4.5x).
- slorado 50 reads, binary `~/p0/bin/exp-convpad/slorado-rocm-npu` 0268695c (CRFModel.cpp padding env, slorado
  fbbbac9) + `OPENFISH_NPU_GEMM_ARTIFACTS_CONV=~/p0/exp/gemm_bf16_convpad/artifacts OPENFISH_NPU_CONV_PAD_K=32
  OPENFISH_NPU_CONV_PAD_N=64` (`~/custom-profiling-logs/2026-12-24_112048_exp-convpad_50/`): inference **32.37 s**
  (default 37.21), basecalls 50/50 identical to the default; conv NPU kernel 5.48 -> 1.21 s, 416 -> 288 launches,
  conv stage 6.90 -> 2.28 s.
- Both experiments together (`~/custom-profiling-logs/2026-12-24_112122_exp-vconv-convpad_50/`): inference
  **29.68 s**, basecalls 50/50 identical to the default.

## 2026-12-24 — promoted to the default (slorado e12d053)
`kernels/gemm_bf16/build_artifact.py` takes --tile-n / --herd-n / --tile-k-l2 and `build_artifacts.sh` builds the
five real-size conv kernels (the settings `build_pick.py` chose) into `artifacts/gemm_native_conv`;
`configs/default.env` sets `OPENFISH_NPU_GEMM_ARTIFACTS_CONV=$ART/gemm_native_conv`, `OPENFISH_NPU_CONV_PAD_K=32`,
`OPENFISH_NPU_CONV_PAD_N=64`. See `../README.md` "Promoted to the default".
