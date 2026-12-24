#!/bin/bash
# Fused-cast bf16 GEMM ELFs for the sup@v5.0.0 linears, both mmul variants:
#   $ARTIFACTS_DIR/gemm_bfp16/, $ARTIFACTS_DIR/gemm_native/  (point OPENFISH_NPU_GEMM_ARTIFACTS at one)
# M rows per launch is chosen per shape so that M*K*N >= 4e9 (the registry's fused-cast regime).
#   fc1 + crf 512->4096 (M 4096) | fc2 2048->512 (M 4096) | wqkv 512->1536 (M 8192)
#   out_proj 512->512 (M 16384)  | upsample 512->1024 (M 8192)
#   $ARTIFACTS_DIR/gemm_native_conv/  conv's GEMMs at the real conv K and N (the default for conv, configs/default.env;
#                                     slorado pads K to 32 and N to 64: OPENFISH_NPU_CONV_PAD_K/_N); from
#                                     npu/experimental/gemm_bf16_convpad (R42), fastest passing tile_n x herd_n per layer
# Usage: [SHAPES="M K N ..." | SHAPES=none] [CONV=0] build_artifacts.sh   (none: only the conv set; CONV=0: no conv set)
set -euo pipefail
KDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# conv stack (sup) via im2col, K and N zero-padded: conv1 K 5->256, conv2 320->512 (shares out_proj's 512x512),
#   conv3/conv5 576/640->768, conv4 1152->1280; N (64/128/512) -> 512
SHAPES="${SHAPES:-4096 512 4096 4096 2048 512 8192 512 1536 16384 512 512 8192 512 1024 32768 256 512 16384 768 512 16384 1280 512}"
set -- $SHAPES
shapes=("$@")
[ "$SHAPES" = none ] && shapes=()
for mmul in bfp16 native; do
    for ((i = 0; i < ${#shapes[@]}; i += 3)); do
        python3 "$KDIR/build_artifact.py" --m "${shapes[i]}" --k "${shapes[i+1]}" --n "${shapes[i+2]}" \
            --mmul "$mmul" --out-dir "$ARTIFACTS_DIR/gemm_$mmul"
    done
done

[ "${CONV:-1}" = 0 ] && exit 0
#   M     K    N   tile_n herd_n tile_k_l2   layer (real K x N)
CONV_SHAPES=(
    32768 32   64  16  4 32    # conv1 (5 x 64)
    32768 320  64  16  4 64    # conv2 (320 x 64)
    32768 576  128 32  4 192   # conv3 (576 x 128)
    16384 1152 128 32  4 192   # conv4 (1152 x 128)
    16384 640  512 128 4 128   # conv5 (640 x 512)
)
for ((i = 0; i < ${#CONV_SHAPES[@]}; i += 6)); do
    t=("${CONV_SHAPES[@]:i:6}")
    python3 "$KDIR/build_artifact.py" --m "${t[0]}" --k "${t[1]}" --n "${t[2]}" --mmul native --tile-n "${t[3]}" \
        --herd-n "${t[4]}" --tile-k-l2 "${t[5]}" --out-dir "$ARTIFACTS_DIR/gemm_native_conv"
done
