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
