#!/bin/bash
# The ktrace markers must not change default builds. For each kernel, compile its microkernel as it is and a copy with
# the markers stripped out (the ktrace.h include and every KTRACE_BEGIN/END line removed; KTRACE_BEGIN_KEEP/END_KEEP,
# which keep upstream's events, replaced by upstream's event0()/event1()), without -DOPENFISH_KTRACE, at every tile
# setting the default kernel sets use, and compare the object files (and their disassembly). Comparing against the
# file itself (not an old git revision) keeps the check valid when the kernel code changes (e.g. 12-24 promotion).
# Run after `source ~/npu-env.sh`.
#   KERNELS="gemm_bfp16w gemm_bf16" check_untraced_identical.sh      (default: both)
# Exit 0 = all identical.
set -uo pipefail
NPU="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T=$(mktemp -d "${TMPDIR:-/tmp}/ktrace_ident.XXXX")
rc=0

# compile <kernel dir> <source file> <object name> <out dir> <flag to drop or ""> <make args...>: the Makefile's
# compile command (backslash-newline continuations joined) with the source swapped
compile() {
    local kdir=$1 src=$2 obj=$3 out=$4 drop=$5
    shift 5
    local cmd
    cmd=$(make -s -n -C "$kdir" compile-kernel BUILD_DIR="$out" "$@" | sed -e ':a' -e '/\\$/N; s/\\\n//; ta' | grep clang++)
    cmd=${cmd//"$kdir/$(basename "$src")"/$src}
    [ -n "$drop" ] && cmd=${cmd//"$drop"/}
    cmd=${cmd//build_peano/$out}
    mkdir -p "$out"
    rm -f "$out/$obj"
    (cd "$kdir" && bash -c "$cmd") || echo "compile failed: $out"
}

check() {  # <label> <kernel subdir> <source name> <object name> <flag to drop or ""> <make args...>
    local label=$1 sub=$2 srcname=$3 obj=$4 drop=$5
    shift 5
    local kdir="$NPU/kernels/$sub" tag
    tag=$(echo "$label" | tr ' /' '_-')  # folder-safe
    mkdir -p "$T/src_$tag"
    # the stripped copy sits next to copies of the kernel's other sources so its includes ("zero.cc", ...) resolve
    for f in "$kdir"/*.cc "$kdir"/*.h; do [ -e "$f" ] && cp "$f" "$T/src_$tag/"; done
    sed -E -e '/#include "\.\.\/common\/ktrace\.h"/d' -e '/^[[:space:]]*KTRACE_(BEGIN|END)\(/d' \
        -e 's/KTRACE_BEGIN_KEEP\([A-Z_]*\);/event0();/' -e 's/KTRACE_END_KEEP\([A-Z_]*\);/event1();/' \
        "$kdir/$srcname" > "$T/src_$tag/$srcname"
    if grep -q KTRACE "$T/src_$tag/$srcname"; then echo "$label: markers left after stripping"; rc=1; return; fi
    compile "$kdir" "$T/src_$tag/$srcname" "$obj" "$T/stripped_$tag" "$drop" "$@"
    compile "$kdir" "$kdir/$srcname" "$obj" "$T/now_$tag" "$drop" "$@"
    local od="$PEANO_INSTALL_DIR/bin/llvm-objdump"
    if [ ! -s "$T/stripped_$tag/$obj" ] || [ ! -s "$T/now_$tag/$obj" ]; then
        echo "$label: COMPILE FAILED"; rc=1; return
    fi
    "$od" -d --no-show-raw-insn "$T/stripped_$tag/$obj" | tail -n +3 > "$T/stripped_$tag.dis"
    "$od" -d --no-show-raw-insn "$T/now_$tag/$obj" | tail -n +3 > "$T/now_$tag.dis"
    if cmp -s "$T/stripped_$tag/$obj" "$T/now_$tag/$obj"; then echo "$label: object identical"
    elif cmp -s "$T/stripped_$tag.dis" "$T/now_$tag.dis"; then echo "$label: code identical (object differs outside the code)"
    else echo "$label: DIFFERENT"; rc=1; fi
}

for k in ${KERNELS:-gemm_bfp16w gemm_bf16}; do
    case $k in
        gemm_bfp16w)  # the default's tuned set: tiles m/n/k_l1 64/64/64 and 64/64/128
            check "gemm_bfp16w 64/64/64" gemm_bfp16w mm_bf16_x_bfp16.cc mm_bf16_x_bfp16.o "" TILE_M=64 TILE_N=64 TILE_K_L1=64
            check "gemm_bfp16w 64/64/128" gemm_bfp16w mm_bf16_x_bfp16.cc mm_bf16_x_bfp16.o "" TILE_M=64 TILE_N=64 TILE_K_L1=128 ;;
        gemm_bf16)  # gemm_native_conv (conv, native: tile_n 16/32/128), gemm_native / gemm_bfp16 (registry tile_n 128)
            for tn in 16 32 128; do
                check "gemm_bf16 native tn$tn" gemm_bf16 mm_aie2p.cc mm.o "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16" TILE_M=64 TILE_N=$tn
            done
            check "gemm_bf16 bfp16-emulation" gemm_bf16 mm_aie2p.cc mm.o "" TILE_M=64 ;;
        *) echo "unknown kernel $k"; rc=1 ;;
    esac
done
rm -rf "$T"
exit $rc
