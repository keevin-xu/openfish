#!/bin/bash
# bf16 x bfp16ebs8-weight GEMM ELFs for the SUP linears:
#   $ARTIFACTS_DIR/gemm_bfp16w/        the example's tiles, the original M per shape (incl. conv's shapes)
#   $ARTIFACTS_DIR/gemm_bfp16w_tuned/  the default kernel set (npu/configs/default.env): the fastest passing setting per
#                                      shape from bench/gemm_sweep.py 2026-12-23 (bench/gemm_sweep_results.md)
#   $ARTIFACTS_DIR/gemm_bfp16w_silu/   fc1 with the silu_mul epilogue at fc1's tuned setting (default for fc1 since
#                                      2026-12-24, OPENFISH_NPU_GEMM_ARTIFACTS_FC1)
#   $ARTIFACTS_DIR/gemm_bfp16w_ropea/  wqkv with the rope epilogue, table carried in A (default for wqkv since
#                                      2026-12-24, OPENFISH_NPU_GEMM_ARTIFACTS_WQKV); tile_k_l2 128 (even K-step count)
#   $ARTIFACTS_DIR/gemm_bfp16w_ares/, gemm_bfp16w_silu_ares/, gemm_bfp16w_ropea_ares/  A rows resident in L2
#                                      (--a-resident) for crf + upsample, fc1, wqkv (defaults since 2026-12-25)
#   $ARTIFACTS_DIR/gemm_bfp16w_silu_ares_pack/, gemm_bfp16w_abfp16/  fc1 writing fc2's packed bfp16 A tiles and fc2
#                                      reading them (I part 1; defaults for fc1 / fc2 since 2026-12-25 R59)
# Usage: [SHAPES="M K N ..." | SHAPES=none] [TUNED=0] [SILU=0] [ROPEA=0] [ARES=0] [PA=0] build_artifacts.sh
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

if [ "${ROPEA:-1}" != 0 ]; then
# wqkv + rope fused (rope table in A, K' = 640); wqkv's tuned tiles except tile_k_l2 128 (640 / 64 = 10 steps)
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 1536 --tile-m 64 --tile-n 64 --tile-k-l1 64 --tile-k-l2 128 \
    --epilogue rope_a --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ropea"
fi

if [ "${ARES:-1}" != 0 ]; then
# A rows resident in L2 (--a-resident, tile_k_l2 = K, up to 6 column blocks per segment); defaults since 2026-12-25
# (configs/default.env _FC1 / _WQKV / _CRF / _UPSAMPLE). out_proj (2 blocks, 0.95x) and fc2 (K 2048) stay tuned.
A_RES=(--tile-m 64 --tile-n 64 --tile-k-l1 64 --a-resident)
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 4096 "${A_RES[@]}" --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ares"  # crf
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 1024 "${A_RES[@]}" --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ares"  # upsample
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 4096 "${A_RES[@]}" --epilogue silu_mul \
    --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_silu_ares"  # fc1
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 1536 "${A_RES[@]}" --epilogue rope_a \
    --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ropea_ares"  # wqkv
fi

[ "${PA:-1}" = 0 ] && exit 0
# fc1 -> fc2 with packed bfp16 activations (I part 1, from experimental/gemm_bfp16w_pa): fc1 resident + silu_mul_bfp16,
# fc2 at its tuned tiles reading packed A (tile_k_l1 128 = fc1's herd_n * tile_n / 2)
python3 "$KDIR/build_artifact.py" --m 32768 --k 512 --n 4096 --tile-m 64 --tile-n 64 --tile-k-l1 64 --a-resident \
    --epilogue silu_mul_bfp16 --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_silu_ares_pack"  # fc1
python3 "$KDIR/build_artifact.py" --m 32768 --k 2048 --n 512 --tile-m 64 --tile-n 64 --tile-k-l1 128 --tile-k-l2 512 \
    --a-bfp16 --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_abfp16"  # fc2
