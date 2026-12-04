#!/bin/bash
# Profiler smoke test (custom-profiler branch), run on zhang-ryzen2 from ~/slorado without ~/npu-env.sh (ROCm shell).
#  1. roctx_smoke under rocprofv3: markers + iGPU kernel/copy rows on one clock (profiler_smoke_check.py checks it)
#  2. slorado, 3 reads, comb12 all zero-copy (same setup as R26 s6_comb12_zc, -K 3): untraced, then under rocprofv3
#     with kernel, memory-copy and marker tracing; FASTQs compared (rocprofv3 must not change the basecalls)
# Output: $OPENFISH_PROF_DIR (default ~/custom-profiling-logs, a symlink to /srv/storage) / <date_time>_smoke/
set -uo pipefail
cd ~/slorado

if pgrep -f "[s]lorado-rocm|[r]ocprofv3|[r]un_1023" > /dev/null; then
    echo "busy: another slorado / rocprofv3 run is active"; exit 1
fi

STORE=/srv/storage/shared/workspaces/kzx3/custom-profiling-logs
if [ ! -e ~/custom-profiling-logs ]; then
    mkdir -p "$STORE" && ln -s "$STORE" ~/custom-profiling-logs
fi
ROOT=${OPENFISH_PROF_DIR:-$HOME/custom-profiling-logs}
D=$ROOT/$(date +%Y-%m-%d_%H%M%S)_smoke
mkdir -p "$D/roctx" "$D/slorado"
echo "output: $D"

export LD_LIBRARY_PATH=/opt/rocm/lib
# rocprofv3's tool library needs libhsa-amd-aqlprofile64.so.1 (package hsa-amd-aqlprofile, not installed system-wide);
# the same package version unpacked under ~/tools with `apt-get download` + `dpkg -x` (no sudo)
AQL=$(readlink -f ~/tools)/aqlprofile/root/opt/rocm-7.2.4/lib
[ -e "$AQL/libhsa-amd-aqlprofile64.so.1" ] && export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$AQL
ROCPROF="/opt/rocm/bin/rocprofv3 --marker-trace --kernel-trace --memory-copy-trace -f csv pftrace"

# 1. roctx marker smoke
/opt/rocm/bin/hipcc -O2 -I/opt/rocm/include openfish/npu/test/roctx_smoke.cpp \
    -L/opt/rocm/lib -lrocprofiler-sdk-roctx -o ~/p0/bin/roctx_smoke || { echo "roctx_smoke build failed"; exit 1; }
$ROCPROF -d "$D/roctx" -o roctx -- ~/p0/bin/roctx_smoke > "$D/roctx/roctx_smoke.out" 2> "$D/roctx/rocprofv3.log"
echo "roctx_smoke exit $?"

# 2. slorado 3 reads, comb12 zero-copy
BIN=~/p0/bin/slorado-rocm-npu
M=models/dna_r10.4.1_e8.2_400bps_sup@v5.0.0; R=test/PGXXXX230339/reads_1k.blow5
export NPU_LOCK=$HOME/.npu.lock OPENFISH_NPU_THREADS=16 \
    OPENFISH_NPU_ARTIFACTS=$HOME/slorado/openfish/npu/artifacts \
    OPENFISH_NPU_GEMM_ARTIFACTS=$HOME/slorado/openfish/npu/artifacts/gemm_f32out_native OPENFISH_NPU_GEMM_OUT=f32 \
    OPENFISH_NPU_OPS=fc1,fc2,silu_mul,wqkv,out_proj,upsample,crf,rmsnorm,rope,conv,residual,rms_qkv_rope \
    OPENFISH_NPU_ZEROCOPY=all
ARGS="basecaller -x cuda:0 -C 128 -K 3 --debug-break 0 $M $R"

/usr/bin/time -v $BIN $ARGS -o "$D/untraced.fastq" 2> "$D/untraced.log"
echo "untraced exit $?"
/usr/bin/time -v $ROCPROF -d "$D/slorado" -o slorado -- $BIN $ARGS -o "$D/traced.fastq" 2> "$D/traced.log"
echo "traced exit $?"

{
    echo "{"
    echo "  \"binary\": \"$BIN\", \"binary_sha256\": \"$(sha256sum $BIN | cut -c1-16)\","
    echo "  \"slorado_commit\": \"$(git rev-parse --short HEAD)\", \"openfish_commit\": \"$(git -C openfish rev-parse --short HEAD)\","
    echo "  \"rocprofv3\": \"$(/opt/rocm/bin/rocprofv3 --version 2>&1 | awk '/version:/{print $2; exit}')\","
    echo "  \"args\": \"$ARGS\", \"ops\": \"$OPENFISH_NPU_OPS\", \"zerocopy\": \"$OPENFISH_NPU_ZEROCOPY\""
    echo "}"
} > "$D/run.json"

echo; echo "== basecalls traced vs untraced"
/usr/bin/python3 openfish/npu/test/compare_fastq.py "$D/untraced.fastq" "$D/traced.fastq" 2>&1 | tail -5
echo; echo "== wall time"
grep -h "Elapsed (wall" "$D/untraced.log" "$D/traced.log"
grep -h "Maximum resident" "$D/untraced.log" "$D/traced.log"
echo; echo "== nn_npu (traced run)"
grep -A 20 "\[nn_npu\] stats\|\[nn_npu\] op" "$D/traced.log" | head -25
echo; echo "== trace sizes"
du -sh "$D/roctx" "$D/slorado"
find "$D/slorado" -type f | sed "s|$D/||" | head -20
echo
/usr/bin/python3 openfish/npu/test/profiler_smoke_check.py "$D"
