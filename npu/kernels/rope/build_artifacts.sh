#!/bin/bash
set -euo pipefail
here="$(dirname "$0")"
python3 "$here/build_artifact.py" --out-dir "$ARTIFACTS_DIR"
# Default rope (12-24, R47; from experimental/rope_rows): 32 rows per DMA and call, 262,144 rows per launch, the
# caller's 8,192-row LUT (SUP T * H) repeated by nn_npu. ROPE_ROWS=0 skips it.
if [ "${ROPE_ROWS:-1}" != 0 ]; then
    python3 "$here/build_artifact.py" --rows 262144 --rows-per-dma 32 --lut-rows 8192 --out-dir "$ARTIFACTS_DIR/rope_rows"
fi
