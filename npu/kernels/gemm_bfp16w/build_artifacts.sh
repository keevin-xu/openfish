#!/bin/bash
# bf16 x bfp16ebs8-weight GEMM ELFs for the SUP linears:
#   $ARTIFACTS_DIR/gemm_bfp16w/        the example's tiles, the original M per shape (incl. conv's shapes)
#   $ARTIFACTS_DIR/gemm_bfp16w_tuned/  the default kernel set (npu/configs/default.env): the fastest passing setting per
#                                      shape from bench/gemm_sweep.py 2026-12-23 (bench/gemm_sweep_results.md)
#   $ARTIFACTS_DIR/gemm_bfp16w_silu/   fc1 with the silu_mul epilogue at fc1's tuned setting (default for fc1 since
#                                      2026-12-24, OPENFISH_NPU_GEMM_ARTIFACTS_FC1)
#   $ARTIFACTS_DIR/gemm_bfp16w_ropea/  wqkv with the rope epilogue, table carried in A (default for wqkv since
#                                      2026-12-24, OPENFISH_NPU_GEMM_ARTIFACTS_WQKV); tile_k_l2 128 (even K-step count)
# Usage: [SHAPES="M K N ..." | SHAPES=none] [TUNED=0] [SILU=0] [ROPEA=0] build_artifacts.sh
#        (none: no untuned set; TUNED=0 / SILU=0: skip the tuned set / the fc1 + silu_mul kernel)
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

if [ "${TUNED:-1}" != 0 ]; then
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
fi

if [ "${SILU:-1}" != 0 ]; then
# fc1 + silu_mul fused (output N/2 = 2048 columns); same tiles as fc1 in TUNED_SHAPES
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 4096 --tile-m 64 --tile-n 64 --tile-k-l1 64 --tile-k-l2 256 \
    --epilogue silu_mul --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_silu"
fi

[ "${ROPEA:-1}" = 0 ] && exit 0
# wqkv + rope fused (rope table in A, K' = 640); wqkv's tuned tiles except tile_k_l2 128 (640 / 64 = 10 steps)
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 1536 --tile-m 64 --tile-n 64 --tile-k-l1 64 --tile-k-l2 128 \
    --epilogue rope_a --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ropea"
