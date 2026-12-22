#!/bin/bash
# Profile one slorado run (custom-profiler branch; npu-adapting/profiler-plan.md). Run on zhang-ryzen2 from anywhere,
# without ~/npu-env.sh (ROCm shell). Runs the trace build under rocprofv3 (markers + iGPU kernels + iGPU copies) and
# writes one folder per run:
#
#   $OPENFISH_PROF_DIR/<YYYY-MM-DD_HHMMSS>_<tag>/
#     trace/        raw rocprofv3 output: slorado_marker_api_trace.csv (CPU + NPU), slorado_kernel_trace.csv (iGPU
#                   kernels and device-to-device copies), slorado_memory_copy_trace.csv (host<->iGPU copies),
#                   slorado_hip_api_trace.csv (HIP calls, links kernels to the op that queued them),
#                   slorado_agent_info.csv; .csv gzipped unless PROF_GZIP=0; slorado_results.pftrace (Perfetto)
#     run.json      tag, times, command, binary + sha256, commits, every OPENFISH_* setting, wall time, peak RSS, power
#     clocks.txt    wall-clock and monotonic (trace) time read together before the run, to place power.log on the trace
#     stdout.log    slorado's output: [nn_npu] stats and stage timers, then /usr/bin/time -v
#     power.log     rocm-smi power and iGPU use, once a second (wall-clock time)
#     reads.fastq   basecalls
#     summary/      tree_check.txt (profiler_tree_check.py) and profile_summary.py's output (summary.md/.json,
#                   timeline.json, *.svg, report.html)
#
# usage: profile_run.sh <tag>
# Settings (environment; defaults in brackets):
#   BIN                    binary [~/p0/bin/custom-profiler/slorado-rocm-npu-trace]
#   READS                  -K reads [50]
#   OPENFISH_NPU_OPS       ops on the NPU [the 12-op comb12 set]; set it empty for an iGPU-only profile
#   OPENFISH_NPU_ZEROCOPY  [all]; empty for the copy path
#   OPENFISH_NPU_GEMM_ARTIFACTS / OPENFISH_NPU_GEMM_OUT  [gemm_f32out_native / f32]
#   OPENFISH_PROF_DIR      output root [~/custom-profiling-logs]
#   PROF_GZIP              gzip the CSVs after the run [1]
#   PROF_PFTRACE           keep the Perfetto file [1]; 0 deletes it (the CSVs hold the same data)
#   PROF_REF_FASTQ         compare reads.fastq with this FASTQ (compare.txt) [none]
#   PROF_TRACE             0: run the same command without rocprofv3 (an unprofiled baseline in the same layout) [1]
#   PROF_HIP_TRACE         also record the HIP runtime calls (--hip-runtime-trace) [1]
#   PROF_SUMMARY           run profile_summary.py on the folder afterwards [1]
#   ROCPROF_EXTRA          extra rocprofv3 options, e.g. a --collection-period window [none]
set -uo pipefail

TAG=${1:-}
if [ -z "$TAG" ] || [[ "$TAG" == */* ]]; then
    echo "usage: profile_run.sh <tag>   (tag without '/')"; exit 2
fi
SLORADO=~/slorado
cd "$SLORADO"

# nobody else on the NPU or running slorado
# a running slorado basecaller, rocprofv3 or run_1023 batch (match the processes themselves, not a shell command line
# that merely mentions their names, e.g. the ssh command that starts this script with BIN=.../slorado-rocm-npu)
if pgrep -f "^[^ ]*slorado[^ ]* basecaller |/rocprofv3 --|^bash [^ ]*run_1023" > /dev/null; then
    echo "busy: another slorado / rocprofv3 run is active"; exit 1
fi
if ! XILINX_XRT=/usr xrt-smi examine --report aie-partitions 2>&1 | grep -q "No hardware contexts running"; then
    echo "busy: the NPU has hardware contexts in use"; XILINX_XRT=/usr xrt-smi examine --report aie-partitions 2>&1 | tail -8
    exit 1
fi

STORE=/srv/storage/shared/workspaces/kzx3/custom-profiling-logs
if [ ! -e ~/custom-profiling-logs ]; then
    mkdir -p "$STORE" && ln -s "$STORE" ~/custom-profiling-logs
fi
ROOT=${OPENFISH_PROF_DIR:-$HOME/custom-profiling-logs}
mkdir -p "$ROOT"
if [ ! -f "$ROOT/README.md" ]; then
    cat > "$ROOT/README.md" <<'EOF'
# custom-profiling-logs

One folder per profiled slorado run, `<YYYY-MM-DD_HHMMSS>_<tag>/`, written by
`~/slorado/openfish/npu/scripts/profile_run.sh <tag>` (branch custom-profiler; plan in npu-adapting/profiler-plan.md).

- `trace/` raw rocprofv3 output. Timestamps are nanoseconds on the host's monotonic clock (time since boot), the
  same clock for every file.
  - `slorado_marker_api_trace.csv.gz`: our markers, CPU side, nested:
    call > part > layer > stage > sub > op > npu > launch > ph (+ setup). The NPU's busy time is `ph:npu_run`.
  - `slorado_kernel_trace.csv.gz`: every iGPU kernel, including device-to-device copies (`__amd_rocclr_copyBuffer`)
    and memsets (`__amd_rocclr_fillBufferAligned`).
  - `slorado_memory_copy_trace.csv.gz`: host <-> iGPU copies.
  - `slorado_results.pftrace`: the same data for ui.perfetto.dev.
- `run.json` settings, binary hash, commits, wall time, peak RSS, power. `stdout.log` slorado's own output.
  `power.log` rocm-smi once a second. `reads.fastq` basecalls. `summary/` checks and summaries.

Older `*_smoke`, `*_trace-step1`, `*_trace-step2` folders are the profiler's own test runs.
EOF
fi
D=$ROOT/$(date +%Y-%m-%d_%H%M%S)_$TAG
mkdir -p "$D/trace" "$D/summary"

BIN=${BIN:-$HOME/p0/bin/custom-profiler/slorado-rocm-npu-trace}
READS=${READS:-50}
ART=$SLORADO/openfish/npu/artifacts
export LD_LIBRARY_PATH=/opt/rocm/lib
AQL=$(readlink -f ~/tools)/aqlprofile/root/opt/rocm-7.2.4/lib  # rocprofv3 dependency, unpacked without sudo (R27)
[ -e "$AQL/libhsa-amd-aqlprofile64.so.1" ] && export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$AQL
export NPU_LOCK=$HOME/.npu.lock OPENFISH_NPU_THREADS=${OPENFISH_NPU_THREADS:-16} OPENFISH_NPU_ARTIFACTS=${OPENFISH_NPU_ARTIFACTS:-$ART}
export OPENFISH_NPU_OPS=${OPENFISH_NPU_OPS-fc1,fc2,silu_mul,wqkv,out_proj,upsample,crf,rmsnorm,rope,conv,residual,rms_qkv_rope}
export OPENFISH_NPU_ZEROCOPY=${OPENFISH_NPU_ZEROCOPY-all}
export OPENFISH_NPU_GEMM_ARTIFACTS=${OPENFISH_NPU_GEMM_ARTIFACTS:-$ART/gemm_f32out_native}
export OPENFISH_NPU_GEMM_OUT=${OPENFISH_NPU_GEMM_OUT:-f32}

M=models/dna_r10.4.1_e8.2_400bps_sup@v5.0.0
R=test/PGXXXX230339/reads_1k.blow5
CMD=($BIN basecaller -x cuda:0 -C 128 -K "$READS" --debug-break 0 $M $R -o "$D/reads.fastq")
ROCPROF=(/opt/rocm/bin/rocprofv3 --marker-trace --kernel-trace --memory-copy-trace -f csv pftrace
         -d "$D/trace" -o slorado ${ROCPROF_EXTRA:-})
[ "${PROF_HIP_TRACE:-1}" = 1 ] && ROCPROF+=(--hip-runtime-trace)
ROCPROF+=(--)
[ "${PROF_TRACE:-1}" = 0 ] && ROCPROF=()

echo "profile: $D"
echo "  ops: ${OPENFISH_NPU_OPS:-(none: iGPU only)}  zero-copy: ${OPENFISH_NPU_ZEROCOPY:-(off)}  reads: $READS" \
     "$([ "${PROF_TRACE:-1}" = 0 ] && echo ' (not profiled)')"
/usr/bin/python3 -c "import time; print('realtime_ns', time.time_ns()); print('monotonic_ns', time.monotonic_ns())" > "$D/clocks.txt"
START=$(date -Is)
(while true; do
    echo "$(date +%s.%N) $(/opt/rocm/bin/rocm-smi --showpower --showuse 2>/dev/null | grep -oE "Power \(W\): [0-9.]+|use \(%\): [0-9]+" | tr "\n" " ")"
    sleep 1
done) > "$D/power.log" & PW=$!
/usr/bin/time -v "${ROCPROF[@]}" "${CMD[@]}" > "$D/stdout.log" 2>&1
RC=$?
kill $PW 2> /dev/null
END=$(date -Is)
echo "  exit $RC"

if [ "${PROF_PFTRACE:-1}" = 0 ]; then rm -f "$D"/trace/*.pftrace; fi
TREE=skipped
if [ "${PROF_TRACE:-1}" != 0 ]; then
    /usr/bin/python3 "$SLORADO/openfish/npu/test/profiler_tree_check.py" "$D/trace" "$D/stdout.log" > "$D/summary/tree_check.txt" 2>&1
    TREE=$?
    if [ "${PROF_GZIP:-1}" = 1 ]; then gzip -f "$D"/trace/*.csv; fi
fi
if [ -n "${PROF_REF_FASTQ:-}" ]; then
    /usr/bin/python3 "$SLORADO/openfish/npu/test/compare_fastq.py" "$PROF_REF_FASTQ" "$D/reads.fastq" > "$D/compare.txt" 2>&1
fi

TAG="$TAG" START="$START" END="$END" RC="$RC" TREE="$TREE" D="$D" BIN="$BIN" READS="$READS" CMD="${ROCPROF[*]} ${CMD[*]}" \
SLORADO="$SLORADO" /usr/bin/python3 - <<'EOF'
import hashlib, json, os, re, subprocess
e = os.environ
d = e["D"]
def git(*a):
    return subprocess.run(["git", "-C", *a, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
log = open(f"{d}/stdout.log", errors="replace").read()
def grab(pat, conv=str):
    m = re.search(pat, log)
    return conv(m.group(1)) if m else None
watts, use = [], []
for line in open(f"{d}/power.log"):
    m = re.search(r"Power \(W\): ([0-9.]+)", line)
    if m: watts.append(float(m.group(1)))
    m = re.search(r"use \(%\): ([0-9]+)", line)
    if m: use.append(int(m.group(1)))
sizes = {f: os.path.getsize(f"{d}/trace/{f}") for f in sorted(os.listdir(f"{d}/trace"))}
run = {
    "tag": e["TAG"], "start": e["START"], "end": e["END"], "exit_code": int(e["RC"]),
    "profiled": e["TREE"] != "skipped",
    "tree_check": {"0": "pass", "skipped": "skipped"}.get(e["TREE"], "fail"),
    "command": e["CMD"], "reads": int(e["READS"]),
    "binary": e["BIN"], "binary_sha256": hashlib.sha256(open(e["BIN"], "rb").read()).hexdigest()[:16],
    "binary_mtime": subprocess.run(["date", "-Is", "-r", e["BIN"]], capture_output=True, text=True).stdout.strip(),
    "slorado_commit": git(e["SLORADO"]), "openfish_commit": git(e["SLORADO"] + "/openfish"),
    "settings": {k: v for k, v in sorted(e.items()) if k.startswith("OPENFISH_") or k in ("NPU_LOCK",)},
    "wall_s": grab(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)"),
    "peak_rss_kb": grab(r"Maximum resident set size \(kbytes\): (\d+)", int),
    "inference_s": grab(r"- inference: ([0-9.]+) sec", float),
    "mean_power_w": round(sum(watts) / len(watts), 1) if watts else None,
    "mean_igpu_use_pct": round(sum(use) / len(use), 1) if use else None,
    "trace_bytes": sizes,
}
json.dump(run, open(f"{d}/run.json", "w"), indent=2)
print(f"  wall {run['wall_s']}  inference {run['inference_s']} s  peak RSS {run['peak_rss_kb']} kB  "
      f"mean {run['mean_power_w']} W  tree check {run['tree_check']}  trace {sum(sizes.values()) / 1e6:.0f} MB")
EOF
[ -f "$D/compare.txt" ] && grep -h "exact" "$D/compare.txt" | sed 's/^/  vs reference: /'
if [ "$TREE" != skipped ] && [ "${PROF_SUMMARY:-1}" = 1 ]; then
    /usr/bin/python3 "$SLORADO/openfish/npu/scripts/profile_summary.py" "$D" > "$D/summary/summary.log" 2>&1 \
        && echo "  summary: $D/summary/report.html" || echo "  summary failed: $D/summary/summary.log"
fi
echo "  $D"
exit $RC
