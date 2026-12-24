#!/usr/bin/env python3
"""add_rmsnorm channel designs (--design xy = v3, ch = v2) debug: each stage on random data, M = 4096, N = 512, herd 8, vs numpy.
  copy_x / copy_y / copy_w: out row i should equal x[i] / y[i] / w exactly; add: bf16(alpha * x + y); full: rmsnorm.
Prints exact-row matches, correlation, and for wrong rows the input row that matches best.
  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/add_rmsnorm/debug_stages.py [--stages ...] [--omit-pingpong all]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M, N, A = 4096, 512, 2.4494897

ap = argparse.ArgumentParser()
ap.add_argument("--stages", nargs="+", default=["copy_x", "copy_y", "copy_w", "add", "full"])
ap.add_argument("--omit-pingpong", default="")
ap.add_argument("--design", default="xy", choices=["xy", "ch"])
ap.add_argument("--out", default="~/p0/exp/add_rmsnorm/debug_ch")
a = ap.parse_args()
from add_rmsnorm import build_module  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402

rng = np.random.default_rng(0)
x = rng.standard_normal((M, N)).astype(np.float32).astype(bfloat16)
y = rng.standard_normal((M, N)).astype(np.float32).astype(bfloat16)
w = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32).astype(bfloat16)
xf, yf, wf = (v.astype(np.float32) for v in (x, y, w))
k = (A * xf + yf).astype(bfloat16).astype(np.float32)
exp = {"copy_x": xf, "copy_y": yf, "copy_w": np.broadcast_to(wf, (M, N)), "add": k,
       "full": k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-5) * wf}
root = Path(a.out).expanduser()
for st in a.stages:
    d = root / (f"{a.design}_{st}" + (f"_omit{a.omit_pingpong}" if a.omit_pingpong else ""))
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", instance_name="add_rmsnorm",
                    omit_pingpong=a.omit_pingpong)
    art = be.compile(build_module(M, N, A, herd_x=8, stage=st, design=a.design))
    inv = be.load(art)
    try:
        if a.design == "xy":
            xy = np.concatenate([x, y], 1)
            o = np.asarray(inv(xy.reshape(-1), w, np.zeros(M * N, bfloat16))[2])
        else:
            o = np.asarray(inv(x.reshape(-1), y.reshape(-1), w, np.zeros(M * N, bfloat16))[3])
        o = o.reshape(M, N).astype(np.float32)
    finally:
        be.unload()
    e = exp[st]
    exact = (o == e.astype(bfloat16).astype(np.float32)).all(1)
    corr = float(np.corrcoef(o.ravel(), e.ravel())[0, 1])
    bufs = (d / "air_project" / "aie.air.mlir").read_text().count("aie.buffer(%tile_0_2)")
    print(f"{st:7s} exact rows {int(exact.sum())}/{M}  corr {corr:.5f}  core-0 buffers {bufs}", flush=True)
    if st in ("copy_x", "copy_y") and not exact.all():
        src = xf if st == "copy_x" else yf
        for i in [0, 1, 2, 3, 4, 5, 511, 512]:
            m = [j for j in range(M) if (o[i] == src[j]).all()]
            print(f"   out row {i}: equals input rows {m[:4]}; first 4 values {o[i, :4]} vs expected {src[i, :4]}")
