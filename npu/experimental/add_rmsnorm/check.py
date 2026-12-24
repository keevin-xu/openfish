#!/usr/bin/env python3
"""add_rmsnorm vs today's two NPU kernels (kernels/axpy: k = alpha * x + y, then kernels/rmsnorm on k), on real SUP
layer-0 data from a CPU dump: norm1 and norm2 (x = L0_normX_residual, y = L0_normX_in, weight, deepnorm alpha;
16 x 1024 = 16,384 rows of 512, bf16), 8192 rows per launch as in the artifacts.
PASS = the fused output is bit-identical to axpy + rmsnorm for both norms. Also: correlation with the CPU fp32 dump
(L0_normX_out) and the kernel time per 8192 rows (10 launches after 3 warm-ups; the fused kernel runs 4096 rows per
launch, see MF).

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/add_rmsnorm/check.py [--omit-pingpong L1]
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPU = HERE.parent.parent
M, N, ALPHA = 8192, 512, 2.4494897
MF = int(os.environ.get("FUSED_M", 4096))  # fused rows per launch (--m); v1-v3 at 8192: DMA repeat 511 > 255
NORMS = ["norm1", "norm2"]


def data(dump, norm):
    import numpy as np
    d = Path(dump)
    x = np.load(d / f"L0_{norm}_residual.npy").reshape(-1, N).astype(np.float32)
    y = np.load(d / f"L0_{norm}_in.npy").reshape(-1, N).astype(np.float32)
    w = np.load(d / f"L0_{norm}_weight.npy").astype(np.float32)
    ref = np.load(d / f"L0_{norm}_out.npy").reshape(-1, N).astype(np.float32)
    alpha = float(np.load(d / "L0_norm_deepnorm_alpha.npy"))
    return x, y, w, ref, alpha


def run(be, module, calls):
    """compile + load once, run each argument tuple, return outputs (last arg) and median latency (us)."""
    import numpy as np
    art = be.compile(module)
    inv = be.load(art)
    outs, lat = [], []
    try:
        for args in calls:
            outs.append(np.asarray(inv(*args)[-1]).copy())
            lat.append(be.last_latency_us)
    finally:
        be.unload()
    return outs, float(np.median(lat))


def worker(kind, d, dump):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)
    sys.path.insert(0, str(NPU / "kernels"))
    kw = dict(target_device="npu2", omit_while_true_loop=False, output_format="elf", n_perf_iters=10, n_warmup_iters=3)
    ins = {}
    for norm in NORMS:
        x, y, w, _, alpha = data(dump, norm)
        assert abs(alpha - ALPHA) < 1e-6, alpha
        ins[norm] = (x.astype(bfloat16), y.astype(bfloat16), w.astype(bfloat16))
    res = {}
    if kind == "default":
        sys.path.insert(0, str(NPU / "kernels" / "axpy"))
        sys.path.insert(0, str(NPU / "kernels" / "rmsnorm"))
        from axpy import build_axpy
        from weighted_rms_norm import build_module as rms_module
        from air.api.types import bf16
        calls = [(xb[b:b + M].reshape(-1), yb[b:b + M].reshape(-1), np.zeros(M * N, bfloat16))
                 for norm in NORMS for xb, yb, _ in [ins[norm]] for b in range(0, xb.shape[0], M)]
        ks, us_axpy = run(XRTBackend(instance_name="axpy", runtime_loop_tiling_sizes=[4, 4], **kw),
                          build_axpy(n=M * N, tile_n=1024, alpha=ALPHA, dtype=bf16).build(target="npu2"), calls)
        i = 0
        calls = []
        for norm in NORMS:
            w = ins[norm][2]
            for b in range(0, ins[norm][0].shape[0], M):
                calls.append((ks[i], w, np.zeros(M * N, bfloat16)))
                i += 1
        outs, us_rms = run(XRTBackend(instance_name="weighted_rms_norm", **kw), rms_module(M, N, bfloat16, 16, herd_x=8),
                           calls)
        res = {"us_axpy": us_axpy, "us_rmsnorm": us_rms, "us_total": us_axpy + us_rms}
    else:
        sys.path.insert(0, str(HERE))
        from add_rmsnorm import build_module
        design = os.environ.get("FUSED_DESIGN", "xy")
        if design in ("xy", "blk"):  # (XY = [x | y] per row, W, O)
            calls = [(np.concatenate([xb[b:b + MF], yb[b:b + MF]], 1).reshape(-1), w, np.zeros(MF * N, bfloat16))
                     for norm in NORMS for xb, yb, w in [ins[norm]] for b in range(0, xb.shape[0], MF)]
        elif design == "ch":  # (X, Y, W, O)
            calls = [(xb[b:b + MF].reshape(-1), yb[b:b + MF].reshape(-1), w, np.zeros(MF * N, bfloat16))
                     for norm in NORMS for xb, yb, w in [ins[norm]] for b in range(0, xb.shape[0], MF)]
        else:  # v1: (X, [w | Y], O)
            calls = [(xb[b:b + MF].reshape(-1), np.concatenate([w[None, :], yb[b:b + MF]]).reshape(-1),
                      np.zeros(MF * N, bfloat16))
                     for norm in NORMS for xb, yb, w in [ins[norm]] for b in range(0, xb.shape[0], MF)]
        # FUSED_OMIT_PINGPONG (--omit-pingpong): aircc's omit_pingpong for the fused kernel ("" = compiler default)
        op = os.environ.get("FUSED_OMIT_PINGPONG", "")
        outs, us = run(XRTBackend(instance_name="add_rmsnorm", omit_pingpong=op, **kw), build_module(MF, N, ALPHA, herd_x=8, design=design,
                                                                                      rows_per_dma=int(os.environ.get("FUSED_RPD", 4))),
                       calls)
        res = {"us_per_launch": us, "rows_per_launch": MF, "us_total": us * M / MF}  # us_total: per 8192 rows
    i = 0
    mr = M if kind == "default" else MF
    for norm in NORMS:
        n_l = ins[norm][0].shape[0] // mr
        o = np.concatenate([outs[i + j].reshape(mr, N) for j in range(n_l)])
        i += n_l
        np.save(d / f"{norm}.npy", o.view(np.uint16))
    (d / "ms.json").write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/add_rmsnorm/check")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--design", default="xy", choices=["blk", "xy", "ch", "v1"], help="fused kernel design (add_rmsnorm.py)")
    ap.add_argument("--rows-per-dma", type=int, default=4, help="design blk: rows per transfer")
    ap.add_argument("--m", type=int, default=4096, help="fused kernel rows per launch")
    ap.add_argument("--omit-pingpong", default="", help='fused kernel only: "", "L1", "L2" or "all"')
    a = ap.parse_args()
    if not a.worker:  # the parent only: a worker re-parses its own (default) arguments and must keep the parent's
        os.environ["FUSED_OMIT_PINGPONG"] = a.omit_pingpong
        os.environ["FUSED_DESIGN"] = a.design
        os.environ["FUSED_RPD"] = str(a.rows_per_dma)
        os.environ["FUSED_M"] = str(a.m)
    if a.worker:
        worker(a.worker[0], Path(a.worker[1]), a.dump_dir)
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    t = {}
    for kind in ["default", "fused"]:
        d = out / kind
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--dump-dir", a.dump_dir, "--worker", kind, str(d)],
                           capture_output=True, text=True)
        d.mkdir(exist_ok=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{kind:8s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2500:])
            return 1
        t[kind] = json.loads((d / "ms.json").read_text())
    rows = {}
    for norm in NORMS:
        base, fu = np.load(out / "default" / f"{norm}.npy"), np.load(out / "fused" / f"{norm}.npy")
        ref = data(a.dump_dir, norm)[3].ravel()
        f32 = lambda v: v.view(bfloat16).astype(np.float32).ravel()
        rows[norm] = dict(differing_values=int((fu != base).sum()), of=int(fu.size),
                          max_abs_diff=float(np.abs(f32(fu) - f32(base)).max()),
                          corr_vs_cpu_fused=float(np.corrcoef(f32(fu), ref)[0, 1]),
                          corr_vs_cpu_default=float(np.corrcoef(f32(base), ref)[0, 1]))
        print(norm, json.dumps(rows[norm]), flush=True)
    ok = all(r["differing_values"] == 0 for r in rows.values())
    res = {"m": M, "n": N, "alpha": ALPHA, "design": a.design, "rows_per_dma": a.rows_per_dma, "fused_m": a.m, "omit_pingpong": a.omit_pingpong, "us_per_launch": t, "norms": rows, "result": "PASS" if ok else "FAIL"}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"us_per_launch": t, "result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
