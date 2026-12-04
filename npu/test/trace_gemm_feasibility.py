#!/usr/bin/env python3
"""NPU hardware-trace feasibility for our GEMM (custom-profiler branch): build the gemm_f32out kernel exactly as
npu/kernels/gemm_f32out/build_artifact.py does (example tiles, herd 8x4, external mm.o) but through mlir-air's XRTRunner
with trace_size set, run one launch on the NPU, save the raw trace and parse it with mlir-aie's aie.utils.trace.parse.

usage (on zhang-ryzen2, after `source ~/npu-env.sh`, under the NPU lock):
  trace_gemm_feasibility.py --out-dir DIR [--m 4096 --k 512 --n 4096] [--mmul native] [--trace-size 16777216]
                            [--format elf|xclbin] [--herd-m 4] [--trace-size 0 --perf-iters 20]

Writes into DIR: build/ (mm.o and the AIR project), trace.txt (raw), trace.json (parsed, Perfetto), result.json.
Nothing is written to the repo tree or to mlir-air. Exit code = the runner's (0 = output matched).
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

KDIR = Path(__file__).resolve().parent.parent / "kernels" / "gemm_f32out"
TILE = dict(tile_m=64, tile_k_l2=256, tile_k_l1=32, tile_n=128, herd_m=8, herd_n=4)

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=4096)
ap.add_argument("--k", type=int, default=512)
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--mmul", choices=["bfp16", "native"], default="native")
ap.add_argument("--trace-size", type=int, default=16 << 20)
ap.add_argument("--format", choices=["elf", "xclbin"], default="elf")
ap.add_argument("--perf-iters", type=int, default=0,
                help="time the kernel over this many launches (mlir-air XRTRunner timing loop, after 10 warmups); use with "
                     "--trace-size 0 for an untraced timing run")
ap.add_argument("--herd-m", type=int, default=8,
                help="herd columns; tracing shifts the cores one column right, so 8 (all columns, production) cannot be traced")
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()

M, K, N = args.m, args.k, args.n
TILE["herd_m"] = args.herd_m
out = Path(args.out_dir).resolve()
build = out / "build"
build.mkdir(parents=True, exist_ok=True)

# mm.o into our build dir: the Makefile's compile-kernel command (native = without the bfp16-emulation define)
mk = subprocess.run(["make", "-s", "-n", "-C", str(KDIR), "compile-kernel", f"TILE_M={TILE['tile_m']}",
                     f"BUILD_DIR={build}"], check=True, capture_output=True, text=True).stdout
flag = "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"
assert flag in mk, "unexpected compile-kernel command"
if args.mmul == "native":
    mk = mk.replace(flag, "")
subprocess.run(mk, shell=True, check=True, cwd=KDIR, executable="/bin/bash")
os.chdir(build)

sys.path.insert(0, str(KDIR))
from air.backend.xrt_runner import XRTRunner  # noqa: E402
import run as gemm  # noqa: E402

module = gemm.build_module(M, K, N, TILE["tile_m"], TILE["tile_k_l2"], TILE["tile_k_l1"], TILE["tile_n"],
                           TILE["herd_m"], TILE["herd_n"], bfloat16, np.float32, arch="aie2p", emit_external_call=True)
rng = np.random.default_rng(0)
A = rng.uniform(-1, 1, (M, K)).astype(bfloat16)
B = rng.uniform(-1, 1, (K, N)).astype(bfloat16)
C = A.astype(np.float32) @ B.astype(np.float32)

runner = XRTRunner(verbose=False, omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2], stack_size=2048,
                   output_format=args.format, instance_name="matmul_bf16" if args.format == "elf" else "",
                   target_device="npu2", trace_size=args.trace_size, trace_offset=C.nbytes,
                   trace_file=str(out / "trace.txt"), n_perf_iters=args.perf_iters, n_warmup_iters=10,
                   perf_flops=2.0 * M * K * N if args.perf_iters else None)
t0 = time.time()
rc = runner.run_test(module, inputs=[A, B], expected_outputs=[C], rtol=0.04, atol=0.05, max_mismatch_percentage=1)
elapsed = time.time() - t0

result = dict(m=M, k=K, n=N, herd=f"{TILE['herd_m']}x{TILE['herd_n']}", mmul=args.mmul, format=args.format, trace_size=args.trace_size, runner_exit=rc,
              compile_and_run_s=round(elapsed, 1), perf_iters=args.perf_iters,
              latency_us=getattr(runner, "last_latency_us", None))
raw = out / "trace.txt"
if raw.exists():
    words = [w.strip() for w in raw.read_text().split()]
    result["trace_words"] = len(words)
    result["trace_nonzero_words"] = sum(1 for w in words if w.strip("0"))
    mlir = next(iter(build.rglob("input_with_addresses.mlir")), None)
    if mlir:
        p = subprocess.run([sys.executable, "-m", "aie.utils.trace.parse", "--input", str(raw), "--mlir", str(mlir),
                            "--output", str(out / "trace.json")], capture_output=True, text=True)
        result["parse_exit"] = p.returncode
        if p.returncode == 0:
            ev = json.load(open(out / "trace.json"))
            ev = ev if isinstance(ev, list) else ev.get("traceEvents", [])
            names = collections.Counter(e.get("name") for e in ev if e.get("ph") in ("B", "E", "X", "i", "I"))
            tiles = sorted({e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"})
            ts = [e["ts"] for e in ev if "ts" in e and e.get("ph") != "M"]
            result.update(events=len(ev), tiles=tiles, event_names=dict(names.most_common(20)),
                          ts_span=(max(ts) - min(ts)) if ts else None)
        else:
            result["parse_error"] = p.stderr[-2000:]
    else:
        result["parse_error"] = "no input_with_addresses.mlir in the build"
json.dump(result, open(out / "result.json", "w"), indent=1)
print(json.dumps(result, indent=1))
sys.exit(rc)
