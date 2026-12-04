#!/bin/bash
# Profiler build check (custom-profiler branch): the trace=1 build flag and the markers (step 1: infer/decode; step 2:
# the full tree, npu-adapting/profiler-plan.md). Usage: run_trace_build_check.sh [tag] (default trace-check).
# Run on zhang-ryzen2 from ~/slorado without ~/npu-env.sh, after
#   OUT=~/p0/bin/custom-profiler VARIANTS="rocm-npu rocm-npu-trace" openfish/npu/scripts/build_slorado_variants.sh
# Checks:
#  1. the normal build (rocm-npu, no trace=1) has no roctx dependency; the trace build has one
#  2. 3 reads, comb12 all zero-copy (R26 setup, -K 3): reference binary, new normal build, trace build run plain,
#     trace build under rocprofv3: every FASTQ bit-identical to the reference; wall times side by side
#  3. the traced run's marker tree (profiler_tree_check.py): nesting, per-op NPU launches / run time vs [nn_npu], stage
#     ranges vs slorado's stage timers
# Output: $OPENFISH_PROF_DIR (default ~/custom-profiling-logs) / <date_time>_<tag>/
set -uo pipefail
cd ~/slorado

if pgrep -f "[s]lorado-rocm|[r]ocprofv3|[r]un_1023" > /dev/null; then
    echo "busy: another slorado / rocprofv3 run is active"; exit 1
fi

ROOT=${OPENFISH_PROF_DIR:-$HOME/custom-profiling-logs}
D=$ROOT/$(date +%Y-%m-%d_%H%M%S)_${1:-trace-check}
mkdir -p "$D"
echo "output: $D"

export LD_LIBRARY_PATH=/opt/rocm/lib
AQL=$(readlink -f ~/tools)/aqlprofile/root/opt/rocm-7.2.4/lib  # rocprofv3 dependency, unpacked without sudo (R27)
[ -e "$AQL/libhsa-amd-aqlprofile64.so.1" ] && export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$AQL
ROCPROF="/opt/rocm/bin/rocprofv3 --marker-trace --kernel-trace --memory-copy-trace -f csv pftrace"

REF=~/p0/bin/slorado-rocm-npu
NEW=~/p0/bin/custom-profiler/slorado-rocm-npu
TR=~/p0/bin/custom-profiler/slorado-rocm-npu-trace

echo "== binaries"
for b in $REF $NEW $TR; do
    printf "%-55s sha256 %s  roctx in ldd: %s  roctx symbols: %s\n" "$b" "$(sha256sum $b | cut -c1-8)" \
        "$(ldd $b | grep -c roctx)" "$(nm -D --undefined-only $b 2>/dev/null | grep -c roctx)"
done

M=models/dna_r10.4.1_e8.2_400bps_sup@v5.0.0; R=test/PGXXXX230339/reads_1k.blow5
export NPU_LOCK=$HOME/.npu.lock OPENFISH_NPU_THREADS=16 \
    OPENFISH_NPU_ARTIFACTS=$HOME/slorado/openfish/npu/artifacts \
    OPENFISH_NPU_GEMM_ARTIFACTS=$HOME/slorado/openfish/npu/artifacts/gemm_f32out_native OPENFISH_NPU_GEMM_OUT=f32 \
    OPENFISH_NPU_OPS=fc1,fc2,silu_mul,wqkv,out_proj,upsample,crf,rmsnorm,rope,conv,residual,rms_qkv_rope \
    OPENFISH_NPU_ZEROCOPY=all
ARGS="basecaller -x cuda:0 -C 128 -K 3 --debug-break 0 $M $R"

run() {  # tag, command...
    local tag=$1; shift
    /usr/bin/time -v "$@" $ARGS -o "$D/$tag.fastq" 2> "$D/$tag.log"
    echo "$tag exit $?"
}
echo; echo "== runs"
run ref $REF
run new $NEW
run trace_plain $TR
mkdir -p "$D/trace"
run trace_rocprof $ROCPROF -d "$D/trace" -o slorado -- $TR

{
    echo "{"
    echo "  \"ref\": \"$(sha256sum $REF | cut -c1-16)\", \"new\": \"$(sha256sum $NEW | cut -c1-16)\", \"trace\": \"$(sha256sum $TR | cut -c1-16)\","
    echo "  \"slorado_commit\": \"$(git rev-parse --short HEAD)\", \"openfish_commit\": \"$(git -C openfish rev-parse --short HEAD)\","
    echo "  \"args\": \"$ARGS\", \"ops\": \"$OPENFISH_NPU_OPS\", \"zerocopy\": \"$OPENFISH_NPU_ZEROCOPY\""
    echo "}"
} > "$D/run.json"

echo; echo "== basecalls vs ref"
for t in new trace_plain trace_rocprof; do
    printf "%-14s " $t; /usr/bin/python3 openfish/npu/test/compare_fastq.py "$D/ref.fastq" "$D/$t.fastq" 2>&1 | grep "exact"
done
echo; echo "== wall time / peak RSS"
for t in ref new trace_plain trace_rocprof; do
    printf "%-14s %s  %s kB\n" $t "$(grep 'Elapsed (wall' $D/$t.log | awk '{print $NF}')" "$(grep 'Maximum resident' $D/$t.log | awk '{print $NF}')"
done
echo; echo "== marker tree (trace_rocprof)"
du -sh "$D/trace"
/usr/bin/python3 openfish/npu/test/profiler_tree_check.py "$D/trace" "$D/trace_rocprof.log"
