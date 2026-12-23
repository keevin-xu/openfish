#!/usr/bin/env python3
"""Rows-per-launch and tile sweep for the bfp16w GEMM (kernels/gemm_bfp16w = mlir-air bf16_x_bfp16, unmodified) at
SUP's GEMM shapes. Only build settings change (M, tile_m, tile_n, tile_k_l1, tile_k_l2); kernel code and mlir-air do not.

Run on zhang-ryzen2 after `source ~/npu-env.sh`, NPU idle, holding the NPU lock:
  flock -x -w 1800 $NPU_LOCK python3 bench/gemm_sweep.py --stage rows                       # M x{1,2,4}, default tiles
  flock -x -w 1800 $NPU_LOCK python3 bench/gemm_sweep.py --stage tiles --m fc1=16384 fc2=8192   # tiles at a chosen M
  python3 bench/gemm_sweep.py --report <out>                                                  # rewrite results.md
  python3 bench/gemm_sweep.py --assemble <out> --into <artifact dir>   # fastest passing build per shape -> kernel set

Each point runs in its own worker process (a failed compile or a hung launch is recorded, the sweep continues):
compile mm_bf16_x_bfp16.o and the AIR design into <out>/<shape>/<setting>/, run it on random bf16 activations and
bfp16-packed random weights, time 20 launches after 5 warm-up ones (XRTBackend n_perf_iters, wall clock per launch
as seen from the host), check the output against A @ dequant(B) (the example's gate: rtol 0.1, atol 0.05, <= 0.05%
mismatches, correlation >= 0.999), keep the ELF + manifest. One line per point goes to <out>/results.jsonl.
The comparable number across M is ms per 131,072 rows: the rows of one SUP op call at batch 128 (128 chunks x 1024).
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent / "kernels" / "gemm_bfp16w"
ROWS_PER_CALL = 128 * 1024
# shape name -> (K, N, M of the current gemm_bfp16w artifact); crf shares fc1's K x N kernel
SHAPES = {"fc1": (512, 4096, 4096), "fc2": (2048, 512, 4096), "wqkv": (512, 1536, 8192),
          "out_proj": (512, 512, 16384), "upsample": (512, 1024, 8192)}
DEFAULT_TILE = (64, 64, 128, None)  # tile_m, tile_n, tile_k_l1, tile_k_l2 (None = K): the example's llama q-proj tiles
HERD = (8, 4)


def setting_name(m, t):
    return f"m{m}_tm{t[0]}_tn{t[1]}_k1{t[2]}_k2{t[3]}"


def tile_candidates(K):
    """Default first; then larger/smaller output tiles, deeper/shallower K per microkernel call, and half-K L2 staging."""
    c = [(64, 64, 128, K), (64, 128, 128, K), (128, 64, 128, K), (32, 128, 128, K), (64, 64, 256, K), (64, 64, 64, K)]
    if K // 2 >= 128 and K % (K // 2) == 0:
        c.append((64, 64, 128, K // 2))
    return [t for t in c if K % t[3] == 0 and t[3] % t[2] == 0]


# ---------------------------------------------------------------------------------------------------------- worker

def worker(a):
    import numpy as np
    from ml_dtypes import bfloat16

    sys.path.insert(0, str(KDIR))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt import XRTBackend
    from air.backend.xrt_runner import XRTRunner

    K, N = SHAPES[a.shape][:2]
    M = a.m
    tm, tn, tk1, tk2 = a.tile
    d = Path(a.point_dir)
    d.mkdir(parents=True, exist_ok=True)
    res = dict(shape=a.shape, M=M, K=K, N=N, tile_m=tm, tile_n=tn, tile_k_l1=tk1, tile_k_l2=tk2,
               herd=f"{HERD[0]}x{HERD[1]}", setting=setting_name(M, a.tile), status="started")
    t0 = time.time()
    try:
        subprocess.run(["make", "-s", "-C", str(KDIR), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={tm}",
                        f"TILE_N={tn}", f"TILE_K_L1={tk1}"], check=True, capture_output=True, text=True)
        os.chdir(d)
        module = mm.build_module(M, K, N, tm, tk2, tk1, tn, HERD[0], HERD[1])
        be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                        instance_name="matmul_bf16_x_bfp16", n_perf_iters=a.iters, n_warmup_iters=5)
        artifact = be.compile(module)
        res["compile_s"] = round(time.time() - t0, 1)
    except Exception as e:  # noqa: BLE001
        res.update(status="compile failed", error=str(e)[-1500:], compile_s=round(time.time() - t0, 1))
        return res
    rng = np.random.default_rng(0)
    a_bf = rng.standard_normal((M, K)).astype(np.float32).astype(bfloat16)
    b_bf = (0.05 * rng.standard_normal((K, N))).astype(np.float32).astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(b_bf, tn, tk1)
    try:
        invoke = be.load(artifact)
        try:
            out = np.asarray(invoke(a_bf, packed, np.zeros((M, N), bfloat16))[2]).reshape(M, N)
        finally:
            be.unload()
    except Exception as e:  # noqa: BLE001
        res.update(status="run failed", error=str(e)[-1500:])
        return res
    ms = be.last_latency_us / 1e3
    # reference: A @ dequant(B), dequantized from the same packed bytes the kernel got
    rec = packed.reshape(N // tn, K // tk1, tn // 8, tk1 // 8, 8, 9)
    e = rec[..., 0].astype(np.int32)
    q = rec[..., 1:].view(np.int8).astype(np.float32)
    bq = np.transpose(q * np.ldexp(1.0, e - 127)[..., None] / 64.0, (1, 3, 5, 0, 2, 4)).reshape(K, N)
    ref = a_bf.astype(np.float32) @ bq
    ok = bool(XRTRunner(report_precision=False)._check_outputs([out], [ref.astype(bfloat16)], rtol=0.1, atol=0.05,
                                                              max_mismatch_percentage=0.05, min_correlation=0.999))
    o = out.astype(np.float32)
    shutil.copyfile(artifact.output_binary, d / "gemm.elf")
    res.update(status="pass" if ok else "wrong output", ms_per_launch=round(ms, 4),
               ms_per_131072_rows=round(ms * ROWS_PER_CALL / M, 3), tflops=round(2.0 * M * K * N / (ms * 1e-3) / 1e12, 3),
               mean_rel_l1=float(abs(o - ref).mean() / abs(ref).mean()), kernel_name=artifact.kernel,
               elf_sha256=hashlib.sha256((d / "gemm.elf").read_bytes()).hexdigest(),
               tile_bytes=mm.bfp_tile_bytes(tn, tk1))
    return res


# ---------------------------------------------------------------------------------------------------------- driver

def run_points(out, points, iters, timeout):
    out.mkdir(parents=True, exist_ok=True)
    log = out / "results.jsonl"
    for shape, m, tile in points:
        d = out / shape / setting_name(m, tile)
        if (d / "point.json").exists():  # resume
            print(f"skip (done) {shape} {setting_name(m, tile)}")
            continue
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--shape", shape, "--m-one", str(m),
               "--tile", ",".join(map(str, tile)), "--point-dir", str(d), "--iters", str(iters)]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            (d / "worker.log").write_text(p.stdout + p.stderr)
            r = json.loads((d / "point.json").read_text()) if (d / "point.json").exists() else dict(
                status="worker crashed", error=(p.stderr or p.stdout)[-1500:])
        except subprocess.TimeoutExpired:
            r = dict(status=f"timeout after {timeout} s")
        r.update(shape=shape, M=m, setting=setting_name(m, tile), wall_s=round(time.time() - t0, 1),
                 when=datetime.datetime.now().isoformat(timespec="seconds"))
        (d / "point.json").write_text(json.dumps(r, indent=1))
        with open(log, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{shape:9s} {r['setting']:34s} {r['status']:14s} "
              f"{r.get('ms_per_launch', '')!s:>9} ms/launch  {r.get('ms_per_131072_rows', '')!s:>8} ms/call  "
              f"{r.get('tflops', '')!s:>6} TFLOP/s", flush=True)
    report(out)


def load_results(out):
    rows = {}
    for line in open(out / "results.jsonl"):
        r = json.loads(line)
        rows[(r["shape"], r["setting"])] = r  # last record per point wins
    return list(rows.values())


def report(out):
    res = load_results(out)
    lines = [f"# bfp16w GEMM sweep: {out}", "",
             "Build settings only (mlir-air bf16_x_bfp16, unmodified). Standalone NPU runs: random bf16 A, random bfp16-packed "
             "weights, 5 warm-up + timed launches, host wall clock per launch. ms/call = per 131,072 rows (one SUP op call "
             "at batch 128). Check: the example's gate vs A @ dequant(B).", ""]
    for shape in SHAPES:
        rs = [r for r in res if r["shape"] == shape]
        if not rs:
            continue
        K, N, m0 = SHAPES[shape]
        base = next((r for r in rs if r.get("M") == m0 and r.get("tile_m") == 64 and r.get("tile_n") == 64
                     and r.get("tile_k_l1") == 128 and r.get("tile_k_l2") == K and r["status"] == "pass"), None)
        lines += [f"## {shape} (K={K}, N={N}; current M={m0})", "",
                  "| setting | status | ms/launch | ms/call | TFLOP/s | vs current | mean_rel_L1 | compile s |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: r.get("ms_per_131072_rows", 1e9)):
            sp = f"{base['ms_per_131072_rows'] / r['ms_per_131072_rows']:.2f}x" if base and r.get("ms_per_131072_rows") else ""
            lines.append(f"| {r['setting']} | {r['status']} | {r.get('ms_per_launch', '')} | {r.get('ms_per_131072_rows', '')} | "
                         f"{r.get('tflops', '')} | {sp} | {r.get('mean_rel_l1', '') and f'{r['mean_rel_l1']:.2e}'} | "
                         f"{r.get('compile_s', '')} |")
        lines.append("")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'results.md'}")


def assemble(out, into):
    """Fastest passing build per shape -> <into>/gemm_k<K>_n<N>.json + ELF, in gemm_bfp16w's manifest format."""
    res = [r for r in load_results(out) if r["status"] == "pass"]
    into.mkdir(parents=True, exist_ok=True)
    for shape, (K, N, _) in SHAPES.items():
        rs = [r for r in res if r["shape"] == shape]
        if not rs:
            continue
        b = min(rs, key=lambda r: r["ms_per_131072_rows"])
        name = f"gemm_bfp16w_{b['setting']}_k{K}_n{N}.elf"
        shutil.copyfile(out / shape / b["setting"] / "gemm.elf", into / name)
        manifest = {"kernel": "gemm_bf16_x_bfp16", "method": "bfp16w", "mmul": "bfp16ebs8-weights", "file": name,
                    "format": "elf", "kernel_name": b["kernel_name"], "m": b["M"], "k": K, "n": N, "tile_m": b["tile_m"],
                    "tile_k_l2": b["tile_k_l2"], "tile_k_l1": b["tile_k_l1"], "tile_n": b["tile_n"],
                    "tile_bytes": b["tile_bytes"], "herd": b["herd"], "args": "A_bf16,B_bfp16ebs8_packed,C_bf16",
                    "sha256": b["elf_sha256"], "sweep": str(out), "ms_per_131072_rows": b["ms_per_131072_rows"]}
        (into / f"gemm_k{K}_n{N}.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{shape:9s} -> {b['setting']} ({b['ms_per_131072_rows']} ms per 131,072 rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rows", "tiles"])
    ap.add_argument("--shapes", nargs="+", default=None)
    ap.add_argument("--m", nargs="+", default=[], help="tiles stage: shape=M (default: the current M)")
    ap.add_argument("--points", nargs="+", default=[],
                    help="hand-picked points instead of a stage: shape:M:tile_m,tile_n,tile_k_l1,tile_k_l2")
    ap.add_argument("--out", default=None, help="default ~/p0/gemm-sweep/<date>")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--report", default=None)
    ap.add_argument("--assemble", default=None)
    ap.add_argument("--into", default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--shape")
    ap.add_argument("--m-one", type=int, dest="m_one")
    ap.add_argument("--tile")
    ap.add_argument("--point-dir")
    a = ap.parse_args()
    if a.worker:
        a.m = a.m_one
        a.tile = tuple(int(x) for x in a.tile.split(","))
        r = worker(a)
        Path(a.point_dir, "point.json").write_text(json.dumps(r, indent=1))
        return 0
    if a.report:
        report(Path(a.report).expanduser())
        return 0
    if a.assemble:
        assemble(Path(a.assemble).expanduser(), Path(a.into).expanduser())
        return 0
    out = Path(a.out or f"~/p0/gemm-sweep/{datetime.date.today().isoformat()}").expanduser()
    shapes = a.shapes or list(SHAPES)
    points = []
    if a.points:
        for p in a.points:
            s, m, t = p.split(":")
            points.append((s, int(m), tuple(int(x) for x in t.split(","))))
    elif a.stage == "rows":
        for s in shapes:
            K, N, m0 = SHAPES[s]
            for f in (1, 2, 4):
                points.append((s, m0 * f, (64, 64, 128, K)))
    elif a.stage == "tiles":
        ms = dict(x.split("=") for x in a.m)
        for s in shapes:
            K, N, m0 = SHAPES[s]
            for t in tile_candidates(K):
                points.append((s, int(ms.get(s, m0)), t))
    else:
        ap.error("--stage, --points, --report or --assemble required")
    print(f"{len(points)} points -> {out}")
    run_points(out, points, a.iters, a.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
