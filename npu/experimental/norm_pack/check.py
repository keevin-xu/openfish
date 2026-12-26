#!/usr/bin/env python3
"""norm_pack (I part 2: the fused norm writes packed bfp16 A for wqkv / fc1) vs today's chain, same inputs.

  default: addrmsnorm (kernels/add_rmsnorm) -> bf16 rows; fc1 = gemm_bfp16w silu_mul_bfp16 resident (the default fc1);
           wqkv = gemm_bfp16w rope_a resident on A' = [rows | table row | zeros] (the default wqkv)
  pack:    this folder's addrmsnorm_pack -> the same bf16 rows + the rows as packed blocks in row-group order
           P [M / 8, 80, 72] bytes (blocks 64..79 of each row group: the rope table, placed by the host);
           fc1 / wqkv = this folder's gemm with a_bfp16 + a_rg_blocks 80 (+ resident, B in column-block pairs)
Data: real SUP layer-0 norm1 (-> fc1) and norm2 (-> wqkv) inputs from a CPU dump (16,384 rows each; the GEMMs run
them twice to fill M = 32,768). PASS = the norm's bf16 rows identical, fc1's output bytes and wqkv's output identical
to the default chain. Also: kernel ms per launch (median of 10 after 3 warm-up).

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/norm_pack/check.py [--only fc1]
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
N, MN, MG, KBT = 512, 8192, 32768, 80  # row width, norm rows per launch, GEMM rows per launch, blocks per row group
TM, TN, TK1 = 64, 64, 64
LUT_ROWS, ROPE_COLS, MARK_ROT, MARK_PLAIN, MARK_SKIP = 1024, 1024, 1, 2, 3
NORM_OF = {"fc1": "norm1", "wqkv": "norm2"}


def alpha_bits(alpha):
    import numpy as np
    from ml_dtypes import bfloat16
    return int(np.array([alpha], np.float32).astype(bfloat16).view(np.uint16)[0])


def norm_data(dump, norm):
    sys.path.insert(0, str(HERE.parent / "add_rmsnorm"))
    import check as bref  # B's loader: x (residual), y (sublayer out), w, ref, alpha
    from ml_dtypes import bfloat16
    x, y, w, _, alpha = bref.data(dump, norm)
    return x.astype(bfloat16), y.astype(bfloat16), w.astype(bfloat16), alpha


def worker_norm(kind, norm, d, dump):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    pack = kind == "pack"
    kdir = HERE if pack else NPU / "kernels" / "add_rmsnorm"
    mk = ["-f", str(kdir / ("norm.mk" if pack else "Makefile"))]
    subprocess.run(["make", "-s", "-C", str(kdir), *mk, "compile-kernel", f"BUILD_DIR={d}", f"DIM_N={N}"], check=True,
                   capture_output=True, text=True)
    os.chdir(d)
    x, y, w, alpha = norm_data(dump, norm)
    ab = alpha_bits(alpha)
    sys.path.insert(0, str(kdir))
    if pack:
        from add_rmsnorm_pack import build_module
        module = build_module(MN, N, ab, herd_x=8, rows_per_dma=4, kbt=KBT)
    else:
        from add_rmsnorm_cc import build_module
        module = build_module(MN, N, ab, herd_x=8, rows_per_dma=8)
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", n_perf_iters=10,
                    n_warmup_iters=3, instance_name="add_rmsnorm_pack" if pack else "add_rmsnorm_cc")
    t0 = time.time()
    art = be.compile(module)
    r = {"compile_s": round(time.time() - t0, 1), "alpha_bits": hex(ab)}
    inv = be.load(art)
    outs, packs, lat = [], [], []
    try:
        for b in range(0, x.shape[0], MN):
            args = [np.concatenate([x[b:b + MN], y[b:b + MN]], 1).reshape(-1), w, np.zeros(MN * N, bfloat16)]
            if pack:
                args.append(np.full(MN // 8 * KBT * 72, 0xA5, np.uint8))  # sentinel: blocks 64..79 must stay
            res = inv(*args)
            outs.append(np.asarray(res[2]).copy().reshape(MN, N))
            if pack:
                packs.append(np.asarray(res[3]).copy().reshape(MN // 8, KBT, 72))
            lat.append(be.last_latency_us)
    finally:
        be.unload()
    np.save(d / "out.npy", np.concatenate(outs).view(np.uint16))
    if pack:
        p = np.concatenate(packs)
        r["table_blocks_untouched"] = bool((p[:, N // 8:, :] == 0xA5).all())
        np.save(d / "pack.npy", p)
    r["us_per_launch"] = float(np.median(lat))
    return r


def table_tiles(M):
    """[M / 64, 8192] bytes: per 64-row tile the bf16 table rows (row % LUT_ROWS: [cos 32 | sin 32]) in the bf16
    kernel's L1 A order [m_b][k_b][r][s] (what its rope step copies into lut)."""
    import numpy as np
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(99)
    table = rng.uniform(-1, 1, (LUT_ROWS, TK1)).astype(bfloat16)
    rows = table[np.arange(M) % LUT_ROWS]  # [M, 64]
    t = rows.reshape(M // 64, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4)  # [tile, m_b, k_b, r, s]
    return rows, np.ascontiguousarray(t).view(np.uint8).reshape(M // 64, 8192)


def place_table_rg(p, tiles):
    """Write each tile's 8 KB (padded to 2 x 4608) into blocks 64..79 of its 8 row groups so that the L2 -> L1 gather
    of K chunks 8 and 9 ([m_b / 2][k_b][m_b % 2] blocks) yields bytes [0, 4608) and [4608, 9216)."""
    import numpy as np
    nt = tiles.shape[0]
    pad = np.zeros((nt, 2 * 4608), np.uint8)
    pad[:, :8192] = tiles
    v = p.reshape(nt, 4, 2, KBT, 72)  # [tile, m_b / 2, m_b % 2, block, byte]
    for j in range(2):
        lj = pad[:, j * 4608:(j + 1) * 4608].reshape(nt, 4, 8, 2, 72)  # [tile, mp, kbi, h, byte]
        v[:, :, :, 64 + 8 * j:72 + 8 * j, :] = lj.transpose(0, 1, 3, 2, 4)


def gemm_weights(mm, op, a_pairs):
    import numpy as np
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(1234)
    if op == "fc1":
        w = (rng.standard_normal((N, 4096), dtype=np.float32) / np.sqrt(N)).astype(bfloat16)
        packed = mm.pack_b_bfp16ebs8(w, TN, TK1)
    else:
        w = rng.standard_normal((N, 1536), dtype=np.float32) / np.sqrt(N)
        b = np.concatenate([w, np.zeros((2 * TK1, 1536), np.float32)], 0).astype(bfloat16)
        packed = mm.pack_b_bfp16ebs8(b, TN, TK1)
        for nb in range(1536 // TN):
            packed[nb, -2, ::9] = MARK_ROT if nb * TN < ROPE_COLS else MARK_PLAIN
            packed[nb, -1, ::9] = MARK_SKIP
    return mm.pairs_b(packed, TN, TK1) if a_pairs else packed


def worker_gemm(kind, op, d, src):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    pack = kind == "pack"
    kdir = HERE if pack else NPU / "kernels" / "gemm_bfp16w"
    defs = ["-DOPENFISH_EPILOGUE_SILU_MUL", "-DOPENFISH_OUT_BFP16"] if op == "fc1" else ["-DOPENFISH_EPILOGUE_ROPE_A"]
    defs += ["-DOPENFISH_A_BFP16"] if pack else []
    subprocess.run(["make", "-s", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={d}", f"TILE_M={TM}", f"TILE_N={TN}",
                    f"TILE_K_L1={TK1}", f"KERNEL_DEFS={' '.join(defs)}"], check=True, capture_output=True, text=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    import matmul_bf16_x_bfp16 as mm
    K, Nn = (N, 4096) if op == "fc1" else (N + 2 * TK1, 1536)
    nps = 4 if op == "fc1" else 6
    kw = dict(epilogue="silu_mul_bfp16" if op == "fc1" else "rope_a", a_resident=True, n_per_seg=nps)
    if pack:
        kw.update(a_bfp16=True, a_rg_blocks=KBT)
    module = mm.build_module(MG, K, Nn, TM, K, TK1, TN, 8, 4, **kw)
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                    instance_name="matmul_bf16_x_bfp16", n_perf_iters=10, n_warmup_iters=3)
    t0 = time.time()
    art = be.compile(module)
    r = {"compile_s": round(time.time() - t0, 1)}
    reps = MG // 16384
    if pack:
        p = np.load(src / "pack.npy")  # [16384 / 8, KBT, 72]
        a = np.ascontiguousarray(np.concatenate([p] * reps))
        if op == "wqkv":
            place_table_rg(a, table_tiles(MG)[1])
        a = a.reshape(-1)
    else:
        rows = np.concatenate([np.load(src / "out.npy").view(bfloat16)] * reps)  # [MG, N]
        if op == "wqkv":
            a = np.concatenate([rows, table_tiles(MG)[0], np.zeros((MG, TK1), bfloat16)], 1)
        else:
            a = rows
    b = gemm_weights(mm, op, pack)
    out0 = np.zeros(MG * 2048 * 9 // 8, np.uint8) if op == "fc1" else np.zeros((MG, Nn), bfloat16)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, b, out0)[2]).reshape(out0.shape)
    finally:
        be.unload()
    np.save(d / "out.npy", out if op == "fc1" else out.view(np.uint16))
    r["gemm_ms"] = be.last_latency_us / 1e3
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/p0/exp/norm_pack/check")
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--only", nargs="+", default=["fc1", "wqkv"], choices=["fc1", "wqkv"])
    ap.add_argument("--worker", nargs=4, metavar=("STAGE", "KIND", "OP", "DIR"))
    a = ap.parse_args()
    if a.worker:
        stage, kind, op, d = a.worker[0], a.worker[1], a.worker[2], Path(a.worker[3])
        d.mkdir(parents=True, exist_ok=True)
        if stage == "norm":
            r = worker_norm(kind, NORM_OF[op], d, a.dump_dir)
        else:
            r = worker_gemm(kind, op, d, d.parent / f"norm_{op}_{kind}")
        (d / "ms.json").write_text(json.dumps(r))
        return 0
    import numpy as np
    assert a.dump_dir, "--dump-dir or OPENFISH_DUMP_DIR"
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    res, ok = {}, True
    for op in a.only:
        ms = {}
        for stage in ["norm", "gemm"]:
            for kind in ["default", "pack"]:
                name = f"{stage}_{op}_{kind}"
                d = out / name
                t0 = time.time()
                p = subprocess.run([sys.executable, __file__, "--dump-dir", a.dump_dir, "--worker", stage, kind, op,
                                    str(d)], capture_output=True, text=True)
                d.mkdir(parents=True, exist_ok=True)
                (d / "worker.log").write_text(p.stdout + p.stderr)
                print(f"{name:20s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
                if p.returncode:
                    print((p.stderr or p.stdout)[-3000:], flush=True)
                    ok = False
                    ms[name] = None
                    continue
                ms[name] = json.loads((d / "ms.json").read_text())
                print(name, json.dumps(ms[name]), flush=True)
        row = {"ms": ms}
        for stage in ["norm", "gemm"]:
            if ms.get(f"{stage}_{op}_default") and ms.get(f"{stage}_{op}_pack"):
                dv = np.load(out / f"{stage}_{op}_default" / "out.npy")
                pv = np.load(out / f"{stage}_{op}_pack" / "out.npy")
                diff = int((dv != pv).sum())
                row[f"{stage}_differing"] = diff
                row[f"{stage}_of"] = int(dv.size)
                ok &= diff == 0
            else:
                ok = False
        if ms.get(f"norm_{op}_pack"):
            ok &= ms[f"norm_{op}_pack"].get("table_blocks_untouched", False)
        res[op] = row
        print(op, json.dumps({k: v for k, v in row.items() if k != "ms"}), flush=True)
    res["result"] = "PASS" if ok else "FAIL"
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
