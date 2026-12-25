#!/bin/bash
# Fused deepnorm residual + RMSNorm for SUP norm1 / norm2 (op "addrmsnorm", default since 2026-12-25):
# $ARTIFACTS_DIR/addrmsnorm_n512.{elf,json}, 8192 rows per launch, 8 rows per DMA, alpha 2.4494897 (bf16 0x401d).
set -euo pipefail
python3 "$(dirname "$0")/build_artifact.py" --m 8192 --n 512 --rows-per-dma 8 --out-dir "$ARTIFACTS_DIR"
