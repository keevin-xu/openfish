#!/usr/bin/env python3
"""Packing error of the bfp16ebs8 weight packer (src/npu_bfp16_pack.h) on real SUP weights, truncating (the
example's) vs round-to-nearest (C7). For each weight: share of values moved down / up, mean error and each output
channel's sum shift (% of its sum of |w|). Exit 0 iff the rounding packer is unbiased (|mean error| < 0.05% and every
channel within +-0.5%).
  cd ~/slorado/openfish/npu && python3 test/check_bfp16_round.py --dump-dir ~/p0/dump_sup16"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--dump-dir", required=True)
a = ap.parse_args()
tmp = Path(tempfile.mkdtemp())
exe = tmp / "round"
subprocess.run(["g++", "-O2", "-std=c++17", str(HERE / "check_bfp16_round.cpp"), "-o", str(exe)], check=True)
ok = True
print(f"{'weight':26s} {'rounding':9s} {'down%':>6s} {'up%':>6s} {'mean err%':>10s} {'channel sum shift % (min/mean/max)':>36s}")
for name in ["L0_ff_fc1_weight", "L0_ff_fc2_weight", "L0_attn_wqkv_weight", "L0_attn_out_proj_weight",
             "L99_tail_up_weight", "L99_tail_crf_weight"]:
    w = np.load(Path(a.dump_dir) / f"{name}.npy").astype(np.float32)  # [N, K]
    N, K = w.shape
    w.tofile(tmp / "w.f32")
    out = subprocess.run([str(exe), str(tmp / "w.f32"), str(N), str(K)], check=True, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        r = json.loads(line)
        c = r["channel_sum_shift_pct"]
        print(f"{name:26s} {r['rounding']:9s} {r['moved_down_pct']:6.1f} {r['moved_up_pct']:6.1f} "
              f"{r['mean_err_pct_of_mean_abs']:10.4f} {c['min']:12.3f} {c['mean']:10.3f} {c['max']:10.3f}")
        if r["rounding"] == "nearest":
            ok &= abs(r["mean_err_pct_of_mean_abs"]) < 0.05 and max(abs(c["min"]), abs(c["max"])) < 0.5
print("RESULT:", "PASS (rounding packer unbiased)" if ok else "FAIL")
sys.exit(0 if ok else 1)
