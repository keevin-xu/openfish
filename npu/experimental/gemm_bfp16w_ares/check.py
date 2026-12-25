#!/usr/bin/env python3
"""gemm_bfp16w_ares (G: A rows kept in L2 across all column blocks) vs the default bfp16w GEMM (kernels/gemm_bfp16w at
the tuned tiles 64/64/64/256, herd 8x4), same seeded inputs, at the slorado launch sizes.

  default: launch grid (M / 512, N / 256); every segment loads its A rows again for each 256-column block
  ares:    launch grid (M / 512, N / 256 / n_per_seg); A [512, K] loaded once, n_per_seg column blocks against it
           (tile_k_l2 = K)
PASS = output bit-identical to the default kernel for every case. Also: kernel ms per launch (10 timed iterations
after 3 warm-up) and, for the plain cases, correlation of the first 1,024 rows with A @ dequant(B) on the CPU.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bfp16w_ares/check.py [--cases plain_4096 silu_4096 ...]
      [--n-per-seg CAP] [--compile-only]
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
TM, TN, TK1, TK2, HERD_M, HERD_N = 64, 64, 64, 256, 8, 4
# case: (M, K, N, epilogue); M = the slorado artifact's rows per launch
CASES = {
    "plain_4096": (32768, 512, 4096, None),        # crf (and fc1 without its epilogue)
    "silu_4096": (32768, 512, 4096, "silu_mul"),   # fc1 + silu_mul (the default fc1 kernel)
    "plain_1536": (32768, 512, 1536, None),        # wqkv's shape without the rope epilogue
    "plain_1024": (32768, 512, 1024, None),        # upsample
    "plain_512": (65536, 512, 512, None),          # out_proj (2 column blocks)
    "plain_2048": (32768, 512, 2048, None),        # repro only (8 column blocks)
    "plain_1792": (32768, 512, 1792, None),        # repro only (7 column blocks: A-slab lock 56 <= 63)
    "ropea_1536": (32768, 640, 1536, "rope_a"),    # wqkv + rope (the default wqkv kernel): K' = 512 + 128, tk2 128
}
ROPE_COLS, MARK_ROT, MARK_PLAIN, MARK_SKIP = 1024, 1, 2, 3


def inputs(M, K, N):
    import numpy as np
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((M, K), dtype=np.float32).astype(bfloat16)
    b = (rng.standard_normal((K, N), dtype=np.float32) / np.sqrt(K)).astype(bfloat16)
    return a, b


def rope_inputs(mm, M, KP, N):
    """A' = [x | random [cos | sin] row | zeros], B' = pack([W.T ; zeros]) with the marked exponent bytes (as nn_npu)."""
    import numpy as np
    from ml_dtypes import bfloat16
    K = KP - 2 * TK1
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((M, K), dtype=np.float32)
    table = rng.uniform(-1, 1, (1024, TK1)).astype(np.float32)
    a = np.concatenate([x, table[np.arange(M) % 1024], np.zeros((M, TK1), np.float32)], 1).astype(bfloat16)
    w = rng.standard_normal((K, N), dtype=np.float32) / np.sqrt(K)
    b = np.concatenate([w, np.zeros((2 * TK1, N), np.float32)], 0).astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(b, TN, TK1)
    assert not (packed[:, -2:, :].reshape(-1, 9)[:, 1:]).any()
    for nb in range(N // TN):
        packed[nb, -2, ::9] = MARK_ROT if nb * TN < ROPE_COLS else MARK_PLAIN
        packed[nb, -1, ::9] = MARK_SKIP
    return a, packed


def worker(kind, case, d, n_per_seg, compile_only, n_inner=None, ares_tk1=None):
    import numpy as np
    from ml_dtypes import bfloat16
    M, K, N, epi = CASES[case]
    ares = kind == "ares"
    tk1 = (ares_tk1 or TK1) if ares else TK1  # the ares kernel's tile_k_l1 (G follow-up: 128 halves its K steps)
    kdir = HERE if ares else NPU / "kernels" / "gemm_bfp16w"
    d.mkdir(parents=True, exist_ok=True)
    defs = {"silu_mul": "-DOPENFISH_EPILOGUE_SILU_MUL", "rope_a": "-DOPENFISH_EPILOGUE_ROPE_A"}.get(epi, "")
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={TM}", f"TILE_N={TN}",
                    f"TILE_K_L1={tk1}", f"KERNEL_DEFS={defs}"], check=True, capture_output=True, text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt import XRTBackend
    kw = dict(epilogue=epi)
    if ares:
        blocks = N // (TN * HERD_N)
        nps = max(x for x in range(1, min(n_per_seg, blocks) + 1) if blocks % x == 0)
        ks = 1  # smallest A split along K whose sub-slabs are read <= 63 times per segment (6-bit memtile lock)
        while nps * (K // tk1) // ks > 63:
            ks *= 2
        kw.update(a_resident=True, n_per_seg=nps, n_inner=n_inner, a_ksplit=ks)
    tk2 = K if ares else (128 if epi == "rope_a" else TK2)  # the default rope_a kernel uses tk2 128
    module = mm.build_module(M, K, N, TM, tk2, tk1, TN, HERD_M, HERD_N, **kw)
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    t0 = time.time()
    art = be.compile(module)
    r = {"compile_s": round(time.time() - t0, 1), "n_per_seg": kw.get("n_per_seg"), "n_inner": kw.get("n_inner"), "a_ksplit": kw.get("a_ksplit"), "tile_k_l1": tk1}
    if compile_only:
        return r
    if epi == "rope_a":
        a, packed = rope_inputs(mm, M, K, N)
    else:
        a, b = inputs(M, K, N)
        packed = mm.pack_b_bfp16ebs8(b, TN, tk1)
    n_out = N // 2 if epi == "silu_mul" else N
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, packed, np.zeros((M, n_out), bfloat16))[2]).reshape(M, n_out)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    r["gemm_ms"] = be.last_latency_us / 1e3
    if epi is None:
        rows = 1024
        ref = mm.cpu_reference_from_bfp_packed(packed, a[:rows], rows, K, N, TN, tk1).astype(np.float32)
        r["corr_vs_cpu_1024rows"] = float(np.corrcoef(out[:rows].astype(np.float32).ravel(), ref.ravel())[0, 1])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/p0/exp/gemm_bfp16w_ares/check")
    ap.add_argument("--cases", nargs="+", default=["plain_4096", "silu_4096", "plain_1536"], choices=list(CASES))
    ap.add_argument("--n-per-seg", type=int, default=6,
                    help="cap on column blocks per segment (largest divisor of the case's block count <= cap). At 8+ trips "
                         "hang (ERT timeout): 16 trips also get an A-slab lock sized for one trip (8 instead of 128); 8 trips get "
                         "the right lock (64) and still hang. 2-6 trips run bit-identical")
    ap.add_argument("--n-inner", type=int, default=None,
                    help="split the column sweep into nested loops of n_inner (G follow-up: 16 blocks as 4 x 4)")
    ap.add_argument("--ares-tk1", type=int, default=None, help="tile_k_l1 of the ares kernel (default 64, as the default)")
    ap.add_argument("--compile-only", action="store_true", help="build the ares kernels only, no NPU")
    ap.add_argument("--worker", nargs=3, metavar=("KIND", "CASE", "DIR"))
    a = ap.parse_args()
    if a.worker:  # settings come from this process's own arguments, which the parent passes explicitly
        kind, case, d = a.worker[0], a.worker[1], Path(a.worker[2])
        r = worker(kind, case, d, a.n_per_seg, a.compile_only, a.n_inner, a.ares_tk1)
        (d / "ms.json").write_text(json.dumps(r))
        return 0
    import numpy as np
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    kinds = ["ares"] if a.compile_only else ["default", "ares"]
    rows, ok = [], True
    for case in a.cases:
        ms = {}
        for kind in kinds:
            d = out / f"{case}_{kind}"
            t0 = time.time()
            cmd = [sys.executable, __file__, "--worker", kind, case, str(d)]
            cmd += ["--n-per-seg", str(a.n_per_seg)] + (["--compile-only"] if a.compile_only else [])
            cmd += ["--n-inner", str(a.n_inner)] if a.n_inner else []
            cmd += ["--ares-tk1", str(a.ares_tk1)] if a.ares_tk1 else []
            p = subprocess.run(cmd, capture_output=True, text=True)
            d.mkdir(parents=True, exist_ok=True)
            (d / "worker.log").write_text(p.stdout + p.stderr)
            print(f"{case:12s} {kind:8s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
            if p.returncode:
                print((p.stderr or p.stdout)[-2500:], flush=True)
                ms[kind] = None
                continue
            ms[kind] = json.loads((d / "ms.json").read_text())
        if a.compile_only:
            rows.append(dict(case=case, ares=ms.get("ares")))
            ok &= ms.get("ares") is not None
            continue
        row = dict(case=case, m=CASES[case][0], k=CASES[case][1], n=CASES[case][2], epilogue=CASES[case][3],
                   default=ms.get("default"), ares=ms.get("ares"))
        if ms.get("default") and ms.get("ares"):
            dv, av = np.load(out / f"{case}_default" / "out.npy"), np.load(out / f"{case}_ares" / "out.npy")
            diff = int((dv != av).sum())
            row.update(bit_identical=diff == 0, differing_values=diff, of=int(dv.size),
                       speedup=round(ms["default"]["gemm_ms"] / ms["ares"]["gemm_ms"], 3))
            ok &= diff == 0
        else:
            ok = False
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = dict(n_per_seg=a.n_per_seg, tiles=dict(tm=TM, tn=TN, tk1=TK1, tk2_default=TK2, herd=f"{HERD_M}x{HERD_N}"),
               rows=rows, result="PASS" if ok else "FAIL")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
