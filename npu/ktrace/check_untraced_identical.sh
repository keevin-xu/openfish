#!/bin/bash
# The ktrace markers must not change default builds: compile kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc as it was before
# the markers (git revision $BASE, default 325c48e) and as it is now, without -DOPENFISH_KTRACE, for every tile setting
# of the default kernel set, and compare the object files (and their disassembly). Run after `source ~/npu-env.sh`.
# Exit 0 = all identical.
set -uo pipefail
NPU="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$NPU/kernels/gemm_bfp16w"
BASE=${BASE:-325c48e}
T=$(mktemp -d "${TMPDIR:-/tmp}/ktrace_ident.XXXX")
mkdir -p "$T/base_src/gemm_bfp16w" "$T/base_src/common"
git -C "$NPU" show "$BASE:npu/kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc" > "$T/base_src/gemm_bfp16w/mm_bf16_x_bfp16.cc"
rc=0
for t in "64 64 64" "64 64 128"; do
    set -- $t
    for which in base now; do
        src=$KDIR/mm_bf16_x_bfp16.cc; [ $which = base ] && src=$T/base_src/gemm_bfp16w/mm_bf16_x_bfp16.cc
        # make -n prints the compile command with backslash-newline continuations: join them
        cmd=$(make -s -n -C "$KDIR" compile-kernel BUILD_DIR="$T/$which" TILE_M=$1 TILE_N=$2 TILE_K_L1=$3 |
              sed -e ':a' -e '/\\$/N; s/\\\n//; ta' | grep clang++)
        cmd=${cmd//"$KDIR/mm_bf16_x_bfp16.cc"/$src}
        mkdir -p "$T/$which"
        rm -f "$T/$which/mm_bf16_x_bfp16.o"
        bash -c "$cmd" || echo "compile failed ($which)"
        "$PEANO_INSTALL_DIR/bin/llvm-objdump" -d --no-show-raw-insn "$T/$which/mm_bf16_x_bfp16.o" 2>/dev/null | tail -n +3 > "$T/$which.dis"
    done
    if [ ! -s "$T/base/mm_bf16_x_bfp16.o" ] || [ ! -s "$T/now/mm_bf16_x_bfp16.o" ] || [ ! -s "$T/now.dis" ]; then
        echo "tiles m/n/k_l1 $1/$2/$3: COMPILE FAILED"; rc=1; continue
    fi
    if cmp -s "$T/base/mm_bf16_x_bfp16.o" "$T/now/mm_bf16_x_bfp16.o"; then r="object identical"
    elif cmp -s "$T/base.dis" "$T/now.dis"; then r="code identical (object differs outside the code)"
    else r="DIFFERENT"; rc=1; fi
    echo "tiles m/n/k_l1 $1/$2/$3: $r"
done
rm -rf "$T"
exit $rc
