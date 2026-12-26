#!/usr/bin/env python3
"""conv_win (J): conv's NPU GEMM reading each output row's window straight out of the padded time-major conv input
X [chunks, tpad, C] (no im2col on the iGPU) vs the default conv kernel (kernels/gemm_bf16 fused-cast, the
artifacts/gemm_native_conv tiles) fed host-built im2col rows in the same [tap][channel] K order.
PASS per layer = output bit-identical to the default kernel on the same rows, and correlation >= 0.9999 with an f32
numpy conv (checks that the window really is the conv). Also kernel ms per launch and per 1,000 rows.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/conv_win/check.py [--layers 2 3 4 5]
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
CHUNK_T = 12288
# layer: Cin, Cout, k, s, Tin, default kernel (m, tile_n, tile_k_l2), window kernel m
LAYERS = {
    2: (64, 64, 5, 1, 12288, (32768, 16, 64), 24576),
    3: (64, 128, 9, 3, 12288, (32768, 32, 192), 32768),
    4: (128, 128, 9, 2, 4096, (16384, 32, 192), 16384),
    5: (128, 512, 5, 2, 2048, (16384, 128, 128), 16384),
}


def geom(layer):
    cin, cout, k, s, tin, (mdef, tn, tk2), mwin = LAYERS[layer]
    p = k // 2
    tout = (tin + 2 * p - k) // s + 1
    tpad = tin + 2 * p
    return cin, cout, k, s, tin, p, tout, tpad, mdef, tn, tk2, mwin


def data(layer):
    import numpy as np
    from ml_dtypes import bfloat16
    cin, cout, k, s, tin, p, tout, tpad, mdef, tn, tk2, mwin = geom(layer)
    chunks = max(mdef, mwin) // tout + 1
    rng = np.random.default_rng(layer)
    x = np.zeros((chunks, tpad, cin), np.float32)
    x[:, p:p + tin, :] = rng.standard_normal((chunks, tin, cin), dtype=np.float32)
    x = x.astype(bfloat16)
    w = (rng.standard_normal((cout, cin, k), dtype=np.float32) / np.sqrt(cin * k)).astype(bfloat16)
    b = np.ascontiguousarray(w.transpose(2, 1, 0).reshape(k * cin, cout))  # B[j * C + c, o] = W[o, c, j]
    return x, w, b


def im2col(x, layer, rows):
    import numpy as np
    cin, cout, k, s, tin, p, tout, tpad, *_ = geom(layer)
    n = np.arange(rows) // tout
    t = np.arange(rows) % tout
    idx = t[:, None] * s + np.arange(k)[None, :]  # [rows, k] time rows
    return x[n[:, None], idx, :].reshape(rows, k * cin)  # [tap][channel]


def worker(kind, layer, d):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    cin, cout, k, s, tin, p, tout, tpad, mdef, tn, tk2, mwin = geom(layer)
    win = kind == "win"
    kdir = HERE if win else NPU / "kernels" / "gemm_bf16"
    M, K, N = (mwin if win else mdef), k * cin, cout
    mk = subprocess.run(["make", "-s", "-n", "-C", str(kdir), "compile-kernel", "TILE_M=64", f"TILE_N={tn}",
                         "TILE_K_L1=32", f"TILE_K_L2={tk2}"], check=True, capture_output=True, text=True).stdout
    mk = mk.replace("-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16", "").replace("build_peano", str(d))
    subprocess.run(mk, shell=True, check=True, cwd=kdir, executable="/bin/bash", capture_output=True)
    os.chdir(d)
    sys.path.insert(0, str(kdir))
    import run as gemm
    kw = {"conv_x": (tpad, cin, s, tout)} if win else {}
    module = gemm.build_module_gemm_cast(M, K, N, 64, tk2, 32, tn, 8, 4, arch="aie2p", **kw)
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2], stack_size=2048,
                    output_format="elf", instance_name="gemm_cast_bf16", n_perf_iters=10, n_warmup_iters=3)
    t0 = time.time()
    art = be.compile(module)
    r = {"compile_s": round(time.time() - t0, 1), "m": M, "k": K, "n": N}
    x, w, b = data(layer)
    a = x[:M // tout].reshape(-1) if win else im2col(x, layer, M)
    inv = be.load(art)
    try:
        res = inv(a, b, np.zeros((M, N), np.float32), np.zeros((M, N), bfloat16))
        out = np.asarray(res[3]).reshape(M, N)
    finally:
        be.unload()
    np.save(d / "out.npy", out.view(np.uint16))
    r["gemm_ms"] = be.last_latency_us / 1e3
    r["ms_per_1k_rows"] = r["gemm_ms"] / M * 1000
    if win:  # f32 conv reference on the first 2 chunks' worth of rows (the [channel][tap] conv, as torch)
        rows = min(M, 2 * tout)
        xf = x.astype(np.float32)
        ref = im2col(xf, layer, rows) @ b.astype(np.float32)
        r["corr_vs_f32_conv"] = float(np.corrcoef(out[:rows].astype(np.float32).ravel(), ref.ravel())[0, 1])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/p0/exp/conv_win/check")
    ap.add_argument("--layers", nargs="+", type=int, default=[2, 3, 4, 5])
    ap.add_argument("--worker", nargs=3, metavar=("KIND", "LAYER", "DIR"))
    a = ap.parse_args()
    if a.worker:
        d = Path(a.worker[2])
        d.mkdir(parents=True, exist_ok=True)
        (d / "ms.json").write_text(json.dumps(worker(a.worker[0], int(a.worker[1]), d)))
        return 0
    import numpy as np
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    rows, ok = [], True
    for layer in a.layers:
        ms = {}
        for kind in ["default", "win"]:
            d = out / f"L{layer}_{kind}"
            t0 = time.time()
            p = subprocess.run([sys.executable, __file__, "--worker", kind, str(layer), str(d)], capture_output=True,
                               text=True)
            d.mkdir(parents=True, exist_ok=True)
            (d / "worker.log").write_text(p.stdout + p.stderr)
            print(f"L{layer} {kind:8s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
            if p.returncode:
                print((p.stderr or p.stdout)[-3000:], flush=True)
                ms[kind] = None
                continue
            ms[kind] = json.loads((d / "ms.json").read_text())
            print(f"L{layer} {kind}", json.dumps(ms[kind]), flush=True)
        row = {"layer": layer, "ms": ms}
        if ms.get("default") and ms.get("win"):
            dv = np.load(out / f"L{layer}_default" / "out.npy")
            wv = np.load(out / f"L{layer}_win" / "out.npy")
            n = min(len(dv), len(wv))
            diff = int((dv[:n] != wv[:n]).sum())
            row.update(differing=diff, of=int(dv[:n].size),
                       speedup_per_row=round(ms["default"]["ms_per_1k_rows"] / ms["win"]["ms_per_1k_rows"], 3))
            ok &= diff == 0 and ms["win"]["corr_vs_f32_conv"] >= 0.9999
        else:
            ok = False
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "ms"}), flush=True)
    (out / "result.json").write_text(json.dumps({"rows": rows, "result": "PASS" if ok else "FAIL"}, indent=1))
    print("PASS" if ok else "FAIL")
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
