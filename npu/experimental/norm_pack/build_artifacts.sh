#!/bin/bash
# norm_pack (I part 2) artifacts into $ARTIFACTS_DIR: addrmspack_n512 (norm1 / norm2 writing packed A rows),
# gemm_bfp16w_silu_ares_pack_rg/ (fc1_rg: the default fc1 kernel reading them) and gemm_bfp16w_ropea_ares_rg/ (wqkv_rg).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$D/build_norm_artifact.py" --out-dir "$ARTIFACTS_DIR"
RG=(--m 32768 --k 512 --tile-m 64 --tile-n 64 --tile-k-l1 64 --a-resident --a-bfp16 --a-rg-blocks 80)
python3 "$D/build_artifact.py" "${RG[@]}" --n 4096 --epilogue silu_mul_bfp16 --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_silu_ares_pack_rg"
python3 "$D/build_artifact.py" "${RG[@]}" --n 1536 --epilogue rope_a --out-dir "$ARTIFACTS_DIR/gemm_bfp16w_ropea_ares_rg"
