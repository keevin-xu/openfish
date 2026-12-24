#!/usr/bin/env python3
"""gemm_bfp16w_ropea (wqkv + rope, rope table carried in A) vs today's two NPU kernels (default wqkv kernel, then the
default rope kernel = kernels/rope rope_rows design), on real SUP layer-0 data (L0_attn_in, L0_attn_wqkv_weight, SUP's
cos / sin), M = 16,384 rows (16 x T 1024), herd 8x4, tiles m/n/k_l1 64/64/64 (the default wqkv's).

  separate: experimental/gemm_bfp16w_rope/check.py's default + rope workers (same reference as the first D attempt)
  fused:    A' = [x | table row (t = row % T) | 64 zeros] (K + 128 columns), B' = pack([W.T ; 128 zero rows]) with
            the table chunk's exponent bytes set to 1 (q / k column tiles) or 2 (v) and the pad chunk's to 3 (skip),
            one GEMM -> [M, 1536] rotated
PASS = some rounding (ROPE_ROUNDING) gives output bit-identical to the separate path.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bfp16w_ropea/check.py \
      [--tile-k-l2 192] [--roundings floor conv_even] [--compile-only]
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
sys.path.insert(0, str(HERE.parent / "gemm_bfp16w_rope"))
import check as ref  # noqa: E402  (the first D attempt's check: data(), run_default(), run_rope())

K, N, D, TM, TN, TK1 = 512, 1536, 64, 64, 64, 64
ROPE_COLS = 1024  # q and k
MARK_ROT, MARK_PLAIN, MARK_SKIP = 1, 2, 3
EXTRA = 2 * TK1  # extra K columns: the table step + a skip step (an even K-step count; odd overflows L1)


def build_inputs(dump):
    import numpy as np
    from ml_dtypes import bfloat16
    sys.path.insert(0, str(HERE))
    import matmul_bf16_x_bfp16 as mm
    a32, w, _, table, _, T = ref.data(dump)
    M = a32.shape[0]
    a = np.concatenate([a32, table[np.arange(M) % T], np.zeros((M, TK1), np.float32)], 1).astype(bfloat16)
    bt = np.concatenate([np.ascontiguousarray(w.T), np.zeros((EXTRA, N), np.float32)], 0).astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(bt, TN, TK1)  # [N / TN, (K + EXTRA) / TK1, tile_bytes]
    assert not (packed[:, -2:, :].reshape(-1, 9)[:, 1:]).any(), "the marked K chunks must have zero mantissas"
    for nb in range(N // TN):
        packed[nb, -2, ::9] = MARK_ROT if nb * TN < ROPE_COLS else MARK_PLAIN
        packed[nb, -1, ::9] = MARK_SKIP
    return mm, a, packed


def run_fused(d, dump, rounding, tk2, compile_only=False):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    mm, a, packed = build_inputs(dump)
    M, KP = a.shape
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={TM}", f"TILE_N={TN}",
                    f"TILE_K_L1={TK1}",
                    f"KERNEL_DEFS=-DOPENFISH_EPILOGUE_ROPE_A -DROPE_ROUNDING=aie::rounding_mode::{rounding}"],
                   check=True, capture_output=True, text=True)
    os.chdir(d)
    module = mm.build_module(M, KP, N, TM, tk2, TK1, TN, 8, 4, epilogue="rope_a")
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    art = be.compile(module)
    if compile_only:
        return {}
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, packed, np.zeros((M, N), bfloat16))[2]).reshape(M, N)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    return {"gemm_ms": be.last_latency_us / 1e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/gemm_bfp16w_ropea/check")
    ap.add_argument("--roundings", nargs="+", default=["floor", "conv_even"])
    ap.add_argument("--tile-k-l2", type=int, default=128)
    ap.add_argument("--compile-only", action="store_true", help="build the fused kernel once (floor), no NPU")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:  # settings come from this process's own arguments, which the parent passes explicitly
        kind, d = a.worker[0], Path(a.worker[1])
        r = (ref.run_default(d, a.dump_dir) if kind == "default" else ref.run_rope(d, a.dump_dir) if kind == "rope"
             else run_fused(d, a.dump_dir, kind.split("_", 1)[1], a.tile_k_l2, a.compile_only))
        (d / "ms.json").write_text(json.dumps(r))
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    kinds = ["fused_floor"] if a.compile_only else ["default", "rope"] + [f"fused_{r}" for r in a.roundings]
    ms = {}
    for kind in kinds:
        d = out / kind
        d.mkdir()
        t0 = time.time()
        cmd = [sys.executable, __file__, "--dump-dir", a.dump_dir, "--tile-k-l2", str(a.tile_k_l2), "--worker", kind, str(d)]
        p = subprocess.run(cmd + (["--compile-only"] if a.compile_only else []), capture_output=True, text=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{kind:18s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2500:])
            if kind in ("default", "rope") or a.compile_only:
                return 1
            continue
        ms[kind] = json.loads((d / "ms.json").read_text())
    if a.compile_only:
        print(out)
        return 0
    _, _, refcpu, _, _, _ = ref.data(a.dump_dir)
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
                         differing_qk=int(diff[:, :ROPE_COLS].sum()), differing_v=int(diff[:, ROPE_COLS:].sum()),
                         max_abs_diff=float(np.abs(fo - so).max()),
                         corr_vs_cpu_fused=float(np.corrcoef(fo.ravel(), refcpu.ravel())[0, 1]),
                         corr_vs_cpu_separate=float(np.corrcoef(so.ravel(), refcpu.ravel())[0, 1]),
                         fused_ms=ms.get(f"fused_{r}", {}).get("gemm_ms")))
        print(json.dumps(rows[-1]), flush=True)
    ok = any(r.get("bit_identical") for r in rows)
    res = dict(m=int(sep.shape[0]), k=K, n=N, tile_k_l2=a.tile_k_l2, ms=ms, rows=rows, result="PASS" if ok else "FAIL")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ms": ms, "result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
