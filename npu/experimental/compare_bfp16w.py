#!/usr/bin/env python3
"""An experimental bfp16w GEMM kernel (a copy of kernels/gemm_bfp16w under experimental/<name>/, same build_module
interface) vs the default kernel, at the default's five shapes and settings (M and tiles from
artifacts/gemm_bfp16w_tuned manifests), production herd 8x4. Generalized from gemm_bfp16w_vconv/compare.py.

For each op, one worker process per kernel: compile the microkernel (its own Makefile) and the design, run it on the
same seeded random data (bf16 activations, bfp16-packed weights), time 20 launches after 5 warm-ups, and record
the output's sha256 plus the example's gate vs A @ dequant(B). PASS = every op's two outputs are bit-identical (for
changes that keep the math) and the gate passes; --allow-different reports differences without failing.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/compare_bfp16w.py --candidate experimental/<name> [--ops fc1 ...]
        [--out ~/p0/exp/<name>/compare]
Exit 0 = PASS.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPU = HERE.parent
KDIRS = {"default": NPU / "kernels" / "gemm_bfp16w"}
OPS = {"fc1": (512, 4096), "fc2": (2048, 512), "wqkv": (512, 1536), "out_proj": (512, 512), "upsample": (512, 1024)}


def manifest(op):
    K, N = OPS[op]
    art = Path(os.environ.get("OPENFISH_NPU_ARTIFACTS", NPU / "artifacts"))
    p = art / "gemm_bfp16w_tuned" / f"gemm_k{K}_n{N}.json"
    m = json.loads(p.read_text())
    m["_path"] = str(p)
    return m


def worker(op, which, d, iters):
    import numpy as np
    from ml_dtypes import bfloat16
    kdir = KDIRS[which] if which in KDIRS else (NPU / which).resolve()
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt import XRTBackend
    from air.backend.xrt_runner import XRTRunner

    man = manifest(op)
    M, K, N = man["m"], man["k"], man["n"]
    tm, tn, tk1, tk2 = man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={tm}", f"TILE_N={tn}",
                    f"TILE_K_L1={tk1}"], check=True, capture_output=True, text=True)
    os.chdir(d)
    module = mm.build_module(M, K, N, tm, tk2, tk1, tn, 8, 4)
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=iters, n_warmup_iters=5)
    art = be.compile(module)
    compile_s = time.time() - t0
    rng = np.random.default_rng(0)
    a_bf = rng.standard_normal((M, K)).astype(np.float32).astype(bfloat16)
    b_bf = (0.05 * rng.standard_normal((K, N))).astype(np.float32).astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(b_bf, tn, tk1)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a_bf, packed, np.zeros((M, N), bfloat16))[2]).reshape(M, N)
    finally:
        be.unload()
    rec = packed.reshape(N // tn, K // tk1, tn // 8, tk1 // 8, 8, 9)
    e = rec[..., 0].astype(np.int32)
    q = rec[..., 1:].view(np.int8).astype(np.float32)
    bq = np.transpose(q * np.ldexp(1.0, e - 127)[..., None] / 64.0, (1, 3, 5, 0, 2, 4)).reshape(K, N)
    ref = (a_bf.astype(np.float32) @ bq).astype(bfloat16)
    ok = bool(XRTRunner(report_precision=False)._check_outputs([out], [ref], rtol=0.1, atol=0.05,
                                                              max_mismatch_percentage=0.05, min_correlation=0.999))
    ms = be.last_latency_us / 1e3
    return dict(op=op, kernel=which, m=M, k=K, n=N, tiles=f"{tm}/{tn}/{tk1}/{tk2}", herd="8x4", gate="pass" if ok else "FAIL",
                out_sha256=hashlib.sha256(np.ascontiguousarray(out).view(np.uint16).tobytes()).hexdigest(),
                ms_per_launch=round(ms, 4), ms_per_131072_rows=round(ms * 131072 / M, 3),
                tflops=round(2.0 * M * K * N / (ms * 1e-3) / 1e12, 3), compile_s=round(compile_s, 1),
                manifest=man["_path"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", help="experimental/<name> (relative to npu/)")
    ap.add_argument("--ops", nargs="+", default=list(OPS))
    ap.add_argument("--out", default=None, help="default ~/p0/exp/<name>/compare")
    ap.add_argument("--allow-different", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--worker", nargs=3, metavar=("OP", "KERNEL", "DIR"))
    a = ap.parse_args()
    if a.worker:
        op, which, d = a.worker
        r = worker(op, which, Path(d), a.iters)
        (Path(d) / "result.json").write_text(json.dumps(r, indent=1))
        return 0
    name = Path(a.candidate).name
    out = Path(a.out or f"~/p0/exp/{name}/compare").expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    rows, ok = [], True
    for op in a.ops:
        res = {}
        for which in ("default", a.candidate):
            d = out / op / ("default" if which == "default" else name)
            d.mkdir(parents=True)
            p = subprocess.run([sys.executable, __file__, "--worker", op, which, str(d), "--iters", str(a.iters)],
                               capture_output=True, text=True)
            (d / "worker.log").write_text(p.stdout + p.stderr)
            if p.returncode or not (d / "result.json").exists():
                print(f"{op} {which}: worker failed\n{(p.stderr or p.stdout)[-1500:]}")
                res[which] = None
                ok = False
                continue
            res[which] = json.loads((d / "result.json").read_text())
        dflt, new = res["default"], res[a.candidate]
        if not (dflt and new):
            continue
        same = dflt["out_sha256"] == new["out_sha256"]
        ok &= (same or a.allow_different) and dflt["gate"] == "pass" and new["gate"] == "pass"
        rows.append(dict(op=op, shape=f"{dflt['m']}x{dflt['k']}x{dflt['n']}", tiles=dflt["tiles"],
                         default_ms=dflt["ms_per_launch"], new_ms=new["ms_per_launch"],
                         speedup=round(dflt["ms_per_launch"] / new["ms_per_launch"], 2),
                         default_tflops=dflt["tflops"], new_tflops=new["tflops"],
                         bit_identical=same, gates=f"{dflt['gate']}/{new['gate']}"))
        print(json.dumps(rows[-1]), flush=True)
    L = [f"# {name} vs default (herd 8x4, default settings)", "",
         f"| op | M x K x N | tiles m/n/k_l1/k_l2 | default ms/launch | {name} ms/launch | speedup | TFLOP/s default -> new | output bit-identical | gates |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['op']} | {r['shape']} | {r['tiles']} | {r['default_ms']} | {r['new_ms']} | {r['speedup']}x | "
                 f"{r['default_tflops']} -> {r['new_tflops']} | {'yes' if r['bit_identical'] else 'NO'} | {r['gates']} |")
    L += ["", f"RESULT: {'PASS' if ok else 'FAIL'}"]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
