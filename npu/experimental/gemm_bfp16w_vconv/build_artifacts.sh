#!/bin/bash
# [experimental/gemm_bfp16w_vconv] bf16 x bfp16ebs8-weight GEMM ELFs (vectorized output conversion), same sets as
# kernels/gemm_bfp16w; use ARTIFACTS_DIR=~/p0/exp/gemm_bfp16w_vconv/artifacts SHAPES=none (tuned set only).
# bf16 x bfp16ebs8-weight GEMM ELFs for the SUP linears:
#   $ARTIFACTS_DIR/gemm_bfp16w/        the example's tiles, the original M per shape (incl. conv's shapes)
#   $ARTIFACTS_DIR/gemm_bfp16w_tuned/  the default kernel set (npu/configs/default.env): the fastest passing setting per
#                                      shape from bench/gemm_sweep.py 2026-12-23 (bench/gemm_sweep_results.md)
# Usage: [SHAPES="M K N ..." | SHAPES=none] [TUNED=0] build_artifacts.sh   (none: only the tuned set; TUNED=0: no tuned set)
set -euo pipefail
KDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHAPES="${SHAPES:-4096 512 4096 4096 2048 512 8192 512 1536 16384 512 512 8192 512 1024 32768 256 512 16384 768 512 16384 1280 512}"
set -- $SHAPES
shapes=("$@")
[ "$SHAPES" = none ] && shapes=()
for ((i = 0; i < ${#shapes[@]}; i += 3)); do
    python3 "$KDIR/build_artifact.py" --m "${shapes[i]}" --k "${shapes[i+1]}" --n "${shapes[i+2]}" \
        --out-dir "$ARTIFACTS_DIR/gemm_bfp16w"
done

[ "${TUNED:-1}" = 0 ] && exit 0
#     M     K    N    tile_m tile_n tile_k_l1 tile_k_l2   op(s)
TUNED_SHAPES=(
    32768 512  4096 64 64 64  256   # fc1, crf
    32768 2048 512  64 64 128 512   # fc2
    32768 512  1536 64 64 64  256   # wqkv
    65536 512  512  64 64 64  256   # out_proj
    32768 512  1024 64 64 64  256   # upsample
)
for ((i = 0; i < ${#TUNED_SHAPES[@]}; i += 7)); do
    t=("${TUNED_SHAPES[@]:i:7}")
    python3 "$KDIR/build_artifact.py" --m "${t[0]}" --k "${t[1]}" --n "${t[2]}" --tile-m "${t[3]}" --tile-n "${t[4]}" \
        --tile-k-l1 "${t[5]}" --tile-k-l2 "${t[6]}" --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_tuned"
done
