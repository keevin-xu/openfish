#!/usr/bin/env python3
"""gemm_bfp16w_rope (wqkv GEMM with a rope epilogue) vs today's two NPU kernels (the default wqkv kernel, then the
default rope kernel kernels/rope rope_rows design), on real SUP layer-0 data from a CPU dump (L0_attn_in rows,
L0_attn_wqkv_weight, SUP's cos / sin tables), at the default wqkv tiles (artifacts/gemm_bfp16w_tuned/gemm_k512_n1536.json),
M = 16,384 rows (16 chunks x T 1024), herd 8x4.

  separate: default kernel -> C [M, 1536] bf16 = [q | k | v] (8 heads x 64 each); q and k rows -> [N, 2, T, H, D]
            -> rope kernel (262,144 rows per launch, 32 rows per DMA, the T * H LUT repeated) -> back into C
  fused:    one GEMM with the rope table as a 4th input (per column slab of 256 columns: [cos | sin] for q / k,
            cos 1 / sin 0 for v, in the drain's blocked layout) -> [M, 1536] already rotated; built once per
            --roundings value (ROPE_ROUNDING, the rope part's rounding mode)
PASS = some rounding gives output bit-identical to the separate path. Also: correlation with the CPU fp32 dump
(L0_attn_qkv_rotary_out) and kernel times.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bfp16w_rope/check.py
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
K, N, D, HERD_M, HERD_N = 512, 1536, 64, 8, 4
ROPE_ROWS, ROPE_RPD, ROPE_LUT_ROWS = 262144, 32, 8192


def tiles():
    man = json.loads((Path(os.environ.get("OPENFISH_NPU_ARTIFACTS", NPU / "artifacts")) / "gemm_bfp16w_tuned"
                      / f"gemm_k{K}_n{N}.json").read_text())
    return man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]


def data(dump):
    import numpy as np
    d = Path(dump)
    x = np.load(d / "L0_attn_in.npy").astype(np.float32)  # [N, T, C]
    nb, T, C = x.shape
    w = np.load(d / "L0_attn_wqkv_weight.npy").astype(np.float32)  # [3C, C]
    ref = np.load(d / "L0_attn_qkv_rotary_out.npy").astype(np.float32).reshape(nb * T, N)
    cos = np.load(d / "L0_attn_rotary_cos.npy")[:T, : D // 2].astype(np.float32)
    sin = np.load(d / "L0_attn_rotary_sin.npy")[:T, : D // 2].astype(np.float32)
    return x.reshape(nb * T, C), w, ref, np.concatenate([cos, sin], 1), nb, T


def gemm_lut(table, tm, tn, rope_cols=1024):
    """[N / (tn * HERD_N), T * tn] bf16: per column slab, [cos | sin] rows (identity past rope_cols), in tm-row blocks
    of [tn/8][tm/8][8][8] (the drain's layout)."""
    import numpy as np
    from ml_dtypes import bfloat16
    T = table.shape[0]
    assert tn == D and T % tm == 0
    ident = np.concatenate([np.ones((T, D // 2), np.float32), np.zeros((T, D // 2), np.float32)], 1)
    slabs = []
    for lj in range(N // (tn * HERD_N)):
        tab = table if lj * tn * HERD_N < rope_cols else ident
        blk = tab.reshape(T // tm, tm // 8, 8, tn // 8, 8).transpose(0, 3, 1, 2, 4)
        slabs.append(np.ascontiguousarray(blk).reshape(-1))
    return np.concatenate(slabs).astype(bfloat16)


def compile_gemm(kdir, d, M, defs=""):
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt import XRTBackend
    tm, tn, tk1, tk2 = tiles()
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={tm}", f"TILE_N={tn}",
                    f"TILE_K_L1={tk1}", f"KERNEL_DEFS={defs}"], check=True, capture_output=True, text=True)
    os.chdir(d)
    kw = {"epilogue": "rope", "lut_rows": 1024} if defs else {}
    module = mm.build_module(M, K, N, tm, tk2, tk1, tn, HERD_M, HERD_N, **kw)
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    return mm, be, be.compile(module)


def run_default(d, dump):
    import numpy as np
    from ml_dtypes import bfloat16
    a32, w, _, _, _, _ = data(dump)
    M = a32.shape[0]
    tm, tn, tk1, _ = tiles()
    mm, be, art = compile_gemm(NPU / "kernels" / "gemm_bfp16w", d, M)
    packed = mm.pack_b_bfp16ebs8(np.ascontiguousarray(w.T).astype(bfloat16), tn, tk1)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a32.astype(bfloat16), packed, np.zeros((M, N), bfloat16))[2]).reshape(M, N)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    return {"gemm_ms": be.last_latency_us / 1e3}


def run_rope(d, dump):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    _, _, _, table, nb, T = data(dump)
    H = 8
    c = np.load(d.parent / "default" / "out.npy").view(bfloat16).reshape(nb, T, 3, H, D)
    rows = np.ascontiguousarray(c[:, :, 0:2].transpose(0, 2, 1, 3, 4)).reshape(-1, D)
    assert rows.shape[0] == ROPE_ROWS
    kdir = NPU / "kernels" / "rope"
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", "KERNEL_SRC=rope_rows.cc"],
                   check=True, capture_output=True, text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    from rope_rows import build_module
    module = build_module(ROPE_ROWS, D, herd_x=8, rows_per_dma=ROPE_RPD).build(target="npu2")
    lut = np.repeat(table[:, None, :], H, axis=1).reshape(T * H, D)
    lut_l = np.tile(lut, (ROPE_ROWS // ROPE_LUT_ROWS, 1)).astype(bfloat16).reshape(-1)
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", instance_name="rope_blocks",
                    n_perf_iters=10, n_warmup_iters=3)
    art = be.compile(module)
    inv = be.load(art)
    try:
        r = np.asarray(inv(rows.reshape(-1), lut_l, np.zeros(ROPE_ROWS * D, bfloat16))[2]).reshape(nb, 2, T, H, D)
    finally:
        be.unload()
    c = c.copy()
    c[:, :, 0:2] = r.transpose(0, 2, 1, 3, 4)
    np.save(d / "out.npy", c.reshape(nb * T, N).view(np.uint16))
    return {"rope_ms": be.last_latency_us / 1e3}


def run_fused(d, dump, rounding):
    import numpy as np
    from ml_dtypes import bfloat16
    a32, w, _, table, _, _ = data(dump)
    M = a32.shape[0]
    tm, tn, tk1, _ = tiles()
    mm, be, art = compile_gemm(HERE, d, M, f"-DOPENFISH_EPILOGUE_ROPE -DROPE_ROUNDING=aie::rounding_mode::{rounding}")
    packed = mm.pack_b_bfp16ebs8(np.ascontiguousarray(w.T).astype(bfloat16), tn, tk1)
    lut = gemm_lut(table, tm, tn)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a32.astype(bfloat16), packed, lut, np.zeros((M, N), bfloat16))[3]).reshape(M, N)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    return {"gemm_ms": be.last_latency_us / 1e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/gemm_bfp16w_rope/check")
    ap.add_argument("--roundings", nargs="+", default=["floor", "conv_even"])
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        kind, d = a.worker[0], Path(a.worker[1])
        r = (run_default(d, a.dump_dir) if kind == "default" else run_rope(d, a.dump_dir) if kind == "rope"
             else run_fused(d, a.dump_dir, kind.split("_", 1)[1]))
        (d / "ms.json").write_text(json.dumps(r))
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    kinds = ["default", "rope"] + [f"fused_{r}" for r in a.roundings]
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
            print((p.stderr or p.stdout)[-2500:])
            if kind in ("default", "rope"):
                return 1
            continue
        ms[kind] = json.loads((d / "ms.json").read_text())
    _, _, ref, _, _, _ = data(a.dump_dir)
    sep = np.load(out / "rope" / "out.npy")
    so = sep.view(bfloat16).astype(np.float32)
    rows = []
    for r in a.roundings:
        f = out / f"fused_{r}" / "out.npy"
        if not f.exists():
            rows.append(dict(rounding=r, result="build/run failed"))
            continue
        fu = np.load(f)
        fo = fu.view(bfloat16).astype(np.float32)
        diff = fu != sep
        rows.append(dict(rounding=r, bit_identical=int(diff.sum()) == 0, differing_values=int(diff.sum()), of=int(fu.size),
                         differing_qk=int(diff[:, :1024].sum()), differing_v=int(diff[:, 1024:].sum()),
                         max_abs_diff=float(np.abs(fo - so).max()),
                         corr_vs_cpu_fused=float(np.corrcoef(fo.ravel(), ref.ravel())[0, 1]),
                         corr_vs_cpu_separate=float(np.corrcoef(so.ravel(), ref.ravel())[0, 1]),
                         fused_ms=ms.get(f"fused_{r}", {}).get("gemm_ms")))
        print(json.dumps(rows[-1]), flush=True)
    ok = any(r.get("bit_identical") for r in rows)
    res = dict(m=int(sep.shape[0]), k=K, n=N, tiles=tiles(), ms=ms, rows=rows, result="PASS" if ok else "FAIL")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ms": ms, "result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
