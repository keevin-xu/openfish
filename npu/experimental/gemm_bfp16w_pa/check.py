#!/usr/bin/env python3
"""gemm_bfp16w_pa (I: fc2 reads bfp16 activations written by fc1's epilogue) vs today's fc1 -> fc2, same seeded
inputs, slorado's launch sizes (M 32,768), herd 8x4.

  default: fc1 = kernels/gemm_bfp16w silu_mul, resident A (tiles 64/64/64, 4 column blocks per segment) -> C bf16
           [M, 2048]; fc2 = kernels/gemm_bfp16w (tiles 64/64/128/512) on C
  packed:  fc1 = the same with epilogue silu_mul_bfp16 -> C as fc2's packed A tiles [M/64, 16, 9216] bytes (row-block pairs);
           fc2 = a_bfp16 (pops A blocks; B in column-block pairs) on those bytes
PASS = fc2's output is bit-identical. Also: kernel ms per launch of all four, and the bytes between the two.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bfp16w_pa/check.py [--compile-only]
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
M, K1, N1, K2, N2 = 32768, 512, 4096, 2048, 512
FC1 = dict(tm=64, tn=64, tk1=64, nps=4)  # the default fc1 kernel (artifacts/gemm_bfp16w_silu_ares)
FC2 = dict(tm=64, tn=64, tk1=128, tk2=512)  # the default fc2 kernel (artifacts/gemm_bfp16w_tuned)


def weights():
    import numpy as np
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((M, K1), dtype=np.float32).astype(bfloat16)
    w1 = (rng.standard_normal((K1, N1), dtype=np.float32) / np.sqrt(K1)).astype(bfloat16)
    w2 = (rng.standard_normal((K2, N2), dtype=np.float32) / np.sqrt(K2)).astype(bfloat16)
    return x, w1, w2


def worker(kind, d, compile_only):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    packed = kind.endswith("_pa")
    fc1 = kind.startswith("fc1")
    kdir = HERE if packed else NPU / "kernels" / "gemm_bfp16w"
    cfg = FC1 if fc1 else FC2
    defs = ("-DOPENFISH_EPILOGUE_SILU_MUL" + (" -DOPENFISH_OUT_BFP16" if packed else "")) if fc1 else \
        ("-DOPENFISH_A_BFP16" if packed else "")
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={cfg['tm']}",
                    f"TILE_N={cfg['tn']}", f"TILE_K_L1={cfg['tk1']}", f"KERNEL_DEFS={defs}"], check=True,
                   capture_output=True, text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    if fc1:
        module = mm.build_module(M, K1, N1, cfg["tm"], K1, cfg["tk1"], cfg["tn"], 8, 4,
                                 epilogue="silu_mul_bfp16" if packed else "silu_mul", a_resident=True,
                                 n_per_seg=cfg["nps"])
    else:
        module = mm.build_module(M, K2, N2, cfg["tm"], cfg["tk2"], cfg["tk1"], cfg["tn"], 8, 4,
                                 **({"a_bfp16": True} if packed else {}))
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    t0 = time.time()
    art = be.compile(module)
    r = {"compile_s": round(time.time() - t0, 1)}
    if compile_only:
        return r
    x, w1, w2 = weights()
    if fc1:
        a, b = x, mm.pack_b_bfp16ebs8(w1, cfg["tn"], cfg["tk1"])
        out0 = np.zeros(M * (N1 // 2) * 9 // 8, np.uint8) if packed else np.zeros((M, N1 // 2), bfloat16)
    else:
        src = d.parent / ("fc1_pa" if packed else "fc1_default") / "out.npy"
        a = np.load(src)
        a = a if packed else a.view(bfloat16)
        b = mm.pack_b_bfp16ebs8(w2, cfg["tn"], cfg["tk1"])
        if packed:
            b = mm.pairs_b(b, cfg["tn"], cfg["tk1"])  # the packed-A kernel reads B in column-block pairs
        out0 = np.zeros((M, N2), bfloat16)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, b, out0)[2]).reshape(out0.shape)
    finally:
        be.unload()
    np.save(d / "out.npy", out if packed and fc1 else out.view(np.uint16))
    r["gemm_ms"] = be.last_latency_us / 1e3
    r["out_bytes"] = int(out.nbytes)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/p0/exp/gemm_bfp16w_pa/check")
    ap.add_argument("--compile-only", action="store_true", help="build the two packed kernels only, no NPU")
    ap.add_argument("--worker", nargs=2, metavar=("KIND", "DIR"))
    a = ap.parse_args()
    if a.worker:
        d = Path(a.worker[1])
        (d / "ms.json").write_text(json.dumps(worker(a.worker[0], d, a.compile_only)))
        return 0
    import numpy as np
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    kinds = ["fc1_pa", "fc2_pa"] if a.compile_only else ["fc1_default", "fc2_default", "fc1_pa", "fc2_pa"]
    ms = {}
    for kind in kinds:
        d = out / kind
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--worker", kind, str(d)] + (["--compile-only"] if a.compile_only else []),
                           capture_output=True, text=True)
        d.mkdir(parents=True, exist_ok=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{kind:12s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2500:], flush=True)
            return 1
        ms[kind] = json.loads((d / "ms.json").read_text())
        print(kind, json.dumps(ms[kind]), flush=True)
    if a.compile_only:
        print(out)
        return 0
    base, pa = np.load(out / "fc2_default" / "out.npy"), np.load(out / "fc2_pa" / "out.npy")
    diff = int((base != pa).sum())
    res = {"m": M, "fc1": FC1, "fc2": FC2, "ms": ms, "fc2_differing_values": diff, "of": int(base.size),
           "speedup_fc1": round(ms["fc1_default"]["gemm_ms"] / ms["fc1_pa"]["gemm_ms"], 3),
           "speedup_fc2": round(ms["fc2_default"]["gemm_ms"] / ms["fc2_pa"]["gemm_ms"], 3),
           "result": "PASS" if diff == 0 else "FAIL"}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "ms"}))
    print(out)
    return 0 if diff == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
