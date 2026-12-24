#!/usr/bin/env python3
"""rope_rows vs the default rope kernel (kernels/rope, 8192 rows per launch, one row per DMA), on real SUP layer-0
q / k rows from a CPU dump (L0_attn_qkv_linear_out -> [N, 2, T, H, D] = 262,144 rows of 64, bf16) with SUP's own
cos / sin table (T * H = 8192-row LUT, repeated to fill a launch, as nn_npu does).
For each config, one worker process: build, run every launch over all rows, time the launch (10 after 3 warm-ups).
PASS = every config's output is bit-identical to the default kernel's. Also: correlation with the CPU fp32 dump.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/rope_rows/check.py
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
D, LUT_ROWS = 64, 8192
CONFIGS = {"default": (8192, None), "r65536_b32": (65536, 32), "r65536_b64": (65536, 64), "r262144_b32": (262144, 32)}


def data(dump):
    import numpy as np
    d = Path(dump)
    qkv = np.load(d / "L0_attn_qkv_linear_out.npy").astype(np.float32)  # [N, T, 3, H, D]
    rot = np.load(d / "L0_attn_qkv_rotary_out.npy").astype(np.float32)
    T, H = qkv.shape[1], qkv.shape[3]
    assert T * H == LUT_ROWS and qkv.shape[4] == D
    rows = np.ascontiguousarray(qkv[:, :, 0:2].transpose(0, 2, 1, 3, 4)).reshape(-1, D)
    ref = np.ascontiguousarray(rot[:, :, 0:2].transpose(0, 2, 1, 3, 4)).reshape(-1, D)
    cos = np.load(d / "L0_attn_rotary_cos.npy")[:T, : D // 2]
    sin = np.load(d / "L0_attn_rotary_sin.npy")[:T, : D // 2]
    lut = np.repeat(np.concatenate([cos, sin], 1)[:, None, :], H, axis=1).reshape(T * H, D)
    return rows, lut, ref


def worker(name, d, dump):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    m, rpd = CONFIGS[name]
    kdir = NPU / "kernels" / "rope" if rpd is None else HERE
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}"], check=True, capture_output=True,
                   text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    if rpd is None:
        from rope_halfsplit import build_module
        module = build_module(m, D, herd_x=8).build(target="npu2")
        inst = "rope_halfsplit"
    else:
        from rope_rows import build_module
        module = build_module(m, D, herd_x=8, rows_per_dma=rpd).build(target="npu2")
        inst = "rope_blocks"
    rows, lut, _ = data(dump)
    x = rows.astype(bfloat16)
    lut_l = np.tile(lut, (m // LUT_ROWS, 1)).astype(bfloat16).reshape(-1)
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", instance_name=inst,
                    n_perf_iters=10, n_warmup_iters=3)
    art = be.compile(module)
    inv = be.load(art)
    out = np.zeros_like(x)
    lat = []
    try:
        for b in range(0, x.shape[0], m):
            r = inv(np.ascontiguousarray(x[b : b + m]).reshape(-1), lut_l, np.zeros(m * D, bfloat16))
            out[b : b + m] = np.asarray(r[2]).reshape(m, D)
            lat.append(be.last_latency_us)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    us = float(np.median(lat))
    (d / "ms.json").write_text(json.dumps({"rows_per_launch": m, "rows_per_dma": rpd, "us_per_launch": us,
                                           "us_per_8192_rows": us * 8192 / m, "launches": len(lat)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/rope_rows/check")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker[0], Path(a.worker[1]), a.dump_dir)
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    cfgs = ["default"] + [c for c in a.configs if c != "default"]
    res = {}
    for c in cfgs:
        d = out / c
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--dump-dir", a.dump_dir, "--worker", c, str(d)],
                           capture_output=True, text=True)
        d.mkdir(exist_ok=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{c:14s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2500:])
            res[c] = {"result": "build/run failed"}
            if c == "default":
                return 1
            continue
        res[c] = json.loads((d / "ms.json").read_text())
    _, _, ref = data(a.dump_dir)
    base = np.load(out / "default" / "out.npy")
    refb = ref.astype(bfloat16).astype(np.float32).ravel()
    for c in cfgs:
        if "us_per_launch" not in res[c]:
            continue
        o = np.load(out / c / "out.npy")
        res[c]["differing_values"] = int((o != base).sum())
        res[c]["bit_identical"] = res[c]["differing_values"] == 0
        res[c]["corr_vs_cpu"] = float(np.corrcoef(o.view(bfloat16).astype(np.float32).ravel(), refb)[0, 1])
        print(c, json.dumps(res[c]), flush=True)
    ok = all(r.get("bit_identical") for r in res.values())
    (out / "result.json").write_text(json.dumps({"configs": res, "result": "PASS" if ok else "FAIL"}, indent=1))
    print("PASS" if ok else "FAIL", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
