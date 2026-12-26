#!/bin/bash
# conv_win (J-c) conv kernel folder -> $ARTIFACTS_DIR: conv1 (K 5 padded to 32: the im2col path) copied from $ART/gemm_native_conv,
# conv2..conv5 reading their windows from the padded input (same tiles as gemm_native_conv; conv2 at M 24,576 = 2 chunks; tpad: each launch's chunks a multiple of 4 KB, which nn_npu's pool views need).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ART=${ART:-$HOME/slorado/openfish/npu/artifacts}
mkdir -p "$ARTIFACTS_DIR"
cp "$ART"/gemm_native_conv/gemm_k32_n64.json "$ART"/gemm_native_conv/gemm_m32768_k32_n64_native_tn16_h8x4_k232.elf "$ARTIFACTS_DIR"/
#            M     K    N   tile_n tile_k_l2  tpad,c,s,tout
python3 "$D/build_artifact.py" --mmul native --m 24576 --k 320  --n 64  --tile-n 16  --tile-k-l2 64  --conv-x 12304,64,1,12288 --out-dir "$ARTIFACTS_DIR"
python3 "$D/build_artifact.py" --mmul native --m 32768 --k 576  --n 128 --tile-n 32  --tile-k-l2 192 --conv-x 12296,64,3,4096 --out-dir "$ARTIFACTS_DIR"
python3 "$D/build_artifact.py" --mmul native --m 16384 --k 1152 --n 128 --tile-n 32  --tile-k-l2 192 --conv-x 4104,128,2,2048 --out-dir "$ARTIFACTS_DIR"
python3 "$D/build_artifact.py" --mmul native --m 16384 --k 640  --n 512 --tile-n 128 --tile-k-l2 128 --conv-x 2052,128,2,1024 --out-dir "$ARTIFACTS_DIR"
