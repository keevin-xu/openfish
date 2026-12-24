#!/usr/bin/env python3
"""gemm_bfp16w_silu (fc1 GEMM with a silu_mul epilogue) vs today's two NPU kernels (the default fc1 kernel, then
kernels/silu_mul), on real SUP layer-0 data from a CPU dump (L0_ff_in rows, L0_ff_fc1_weight), at the default fc1
tiles (artifacts/gemm_bfp16w_tuned/gemm_k512_n4096.json), M = 4096 rows, herd 8x4.

  separate: default kernel -> C [M, 4096] bf16 = [y | gate]; silu_mul NPU kernel(gate = C[:, 2048:], up = C[:, :2048])
  fused:    fc1 weight rows interleaved per 32 ([y rows 32g.. | gate rows 32g..] for g = 0..63), fused kernel
            -> [M, 2048] directly; built once per --roundings value (SILU_ROUNDING, the silu part's rounding mode)
PASS = some rounding gives output bit-identical to the separate path. Also reported: correlation with the CPU fp32
dump (L0_ff_silu_mul_out).

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bfp16w_silu/check.py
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
M, K, N, H = 4096, 512, 4096, 2048


def perm_rows(n=N, group=32):
    import numpy as np
    h = n // 2
    g = np.arange(h // group)[:, None] * group + np.arange(group)
    return np.stack([g, h + g], axis=1).reshape(-1)  # [y 32g.., gate 32g..] per g


def tiles():
    man = json.loads((Path(os.environ.get("OPENFISH_NPU_ARTIFACTS", NPU / "artifacts")) / "gemm_bfp16w_tuned"
                      / f"gemm_k{K}_n{N}.json").read_text())
    return man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]


def data(dump):
    import numpy as np
    d = Path(dump)
    a = np.load(d / "L0_ff_in.npy").reshape(-1, K)[:M].astype(np.float32)
    w = np.load(d / "L0_ff_fc1_weight.npy").astype(np.float32)
    ref = np.load(d / "L0_ff_silu_mul_out.npy").reshape(-1, H)[:M].astype(np.float32)
    return a, w, ref


def run_gemm(kdir, w, a32, out_npy, d, extra_flags=""):
    import numpy as np
    from ml_dtypes import bfloat16
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt import XRTBackend
    tm, tn, tk1, tk2 = tiles()
    d.mkdir(parents=True, exist_ok=True)
    cmd = subprocess.run(["make", "-s", "-n", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={tm}",
                          f"TILE_N={tn}", f"TILE_K_L1={tk1}"], check=True, capture_output=True, text=True).stdout
    cmd = "\n".join(l for l in cmd.replace("\\\n", " ").splitlines() if "clang++" in l)
    if extra_flags:
        cmd = cmd.replace("clang++", f"clang++ {extra_flags}", 1)
    subprocess.run(cmd, shell=True, check=True, cwd=kdir, executable="/bin/bash")
    os.chdir(d)
    module = mm.build_module(M, K, N, tm, tk2, tk1, tn, 8, 4)
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    art = be.compile(module)
    a = a32.astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(np.ascontiguousarray(w.T).astype(bfloat16), tn, tk1)
    out_cols = N // 2 if "silu" in str(kdir) else N
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, packed, np.zeros((M, out_cols), bfloat16))[2]).reshape(M, out_cols)
    finally:
        be.unload()
    np.save(out_npy, out.view(np.uint16))
    return be.last_latency_us / 1e3


def run_silu(c_npy, out_npy, d):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    kdir = NPU / "kernels" / "silu_mul"
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}"], check=True, capture_output=True,
                   text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    from silu_and_mul import build_module
    c = np.load(c_npy).view(bfloat16).reshape(M, N)
    up = np.ascontiguousarray(c[:, :H]).reshape(-1)
    gate = np.ascontiguousarray(c[:, H:]).reshape(-1)
    module = build_module(M * H, 4096, bfloat16, herd_x=8, herd_y=1)
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", instance_name="silu_and_mul",
                    n_perf_iters=10, n_warmup_iters=3)
    art = be.compile(module)
    inv = be.load(art)
    try:
        out = np.asarray(inv(gate, up, np.zeros(M * H, bfloat16))[2]).reshape(M, H)
    finally:
        be.unload()
    np.save(out_npy, out.view(np.uint16))
    return be.last_latency_us / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/gemm_bfp16w_silu/check")
    ap.add_argument("--roundings", nargs="+", default=["floor", "conv_even"])
    ap.add_argument("--worker", nargs="+")
    a = ap.parse_args()
    if a.worker:
        kind, d = a.worker[0], Path(a.worker[1])
        import numpy as np
        if kind == "silu":
            ms = run_silu(d.parent / "default" / "out.npy", d / "out.npy", d)
        else:
            act, w, _ = data(a.dump_dir)
            if kind == "default":
                ms = run_gemm(NPU / "kernels" / "gemm_bfp16w", w, act, d / "out.npy", d)
            else:  # fused_<rounding>
                ms = run_gemm(HERE, w[perm_rows()], act, d / "out.npy", d,
                              f"-DSILU_ROUNDING=aie::rounding_mode::{kind.split('_', 1)[1]}")
        (d / "ms.json").write_text(json.dumps({"ms_per_launch": ms}))
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    kinds = ["default", "silu"] + [f"fused_{r}" for r in a.roundings]
    ms = {}
    for kind in kinds:
        d = out / kind
        d.mkdir()
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--dump-dir", a.dump_dir, "--worker", kind, str(d)],
                           capture_output=True, text=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{kind:18s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2000:])
            if kind in ("default", "silu"):
                return 1
            continue
        ms[kind] = json.loads((d / "ms.json").read_text())["ms_per_launch"]
    _, _, ref = data(a.dump_dir)
    sep = np.load(out / "silu" / "out.npy")
    rows = []
    for r in a.roundings:
        f = out / f"fused_{r}" / "out.npy"
        if not f.exists():
            rows.append(dict(rounding=r, result="build/run failed"))
            continue
        fu = np.load(f)
        diff = int((fu != sep).sum())
        fo, so = fu.view(bfloat16).astype(np.float32), sep.view(bfloat16).astype(np.float32)
        rows.append(dict(rounding=r, bit_identical=diff == 0, differing_values=diff, of=int(fu.size),
                         max_abs_diff=float(np.abs(fo - so).max()),
                         corr_vs_cpu_fused=float(np.corrcoef(fo.ravel(), ref.ravel())[0, 1]),
                         corr_vs_cpu_separate=float(np.corrcoef(so.ravel(), ref.ravel())[0, 1]),
                         fused_ms=ms.get(f"fused_{r}")))
        print(json.dumps(rows[-1]), flush=True)
    ok = any(r.get("bit_identical") for r in rows)
    res = dict(m=M, k=K, n=N, tiles=tiles(), ms=ms, rows=rows, result="PASS" if ok else "FAIL")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ms": ms, "result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
