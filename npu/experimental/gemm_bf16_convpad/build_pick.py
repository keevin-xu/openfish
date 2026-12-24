#!/usr/bin/env python3
"""conv's native fused-cast GEMM (kernels/gemm_bf16, microkernel unchanged) built at the conv layers' real K and N
instead of K padded to 256 and N to 512 (step 2 of npu/ktrace/README.md "Proposed steps").

slorado pads conv's im2col GEMM to multiples of OPENFISH_NPU_CONV_PAD_K / _N (thirdparty/dorado/CRFModel.cpp). With
32 / 64 the SUP conv layers become (K x N): conv1 32x64 (real 5x64), conv2 320x64, conv3 576x128, conv4 1152x128,
conv5 640x512, instead of 256x512, 512x512, 768x512, 1280x512, 768x512.

For each layer this builds candidates (tile_n x herd_n = N: N 64 -> 16x4, 32x2, 64x1; N 128 -> 32x4, 64x2, 128x1;
N 512 -> 128x4; tile_m 64, herd_m 8, tile_k_l1 32, tile_k_l2 = the largest of 256/192/128/64/32 dividing K), checks
each against an fp32 reference (XRTRunner check rtol 0.04 / atol 0.05 / <= 1% mismatches, correlation >= 0.9999), times
20 launches, keeps the fastest passing one as <out>/artifacts/gemm_k<K>_n<N>.json + ELF (gemm_bf16 manifest format),
and also times today's padded kernels (artifacts/gemm_native settings) for a per-layer before/after.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  flock -x -w 1800 $NPU_LOCK python3 experimental/gemm_bf16_convpad/build_pick.py [--out ~/p0/exp/gemm_bf16_convpad]
Use in slorado: OPENFISH_NPU_GEMM_ARTIFACTS_CONV=<out>/artifacts OPENFISH_NPU_CONV_PAD_K=32 OPENFISH_NPU_CONV_PAD_N=64
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPU = HERE.parent.parent
KDIR = NPU / "kernels" / "gemm_bf16"
EMU = "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"
# layer: real K, real N, rows per slorado NPU call (8 chunks x T_out), new M per launch, old padded K x N and old M
LAYERS = {
    "conv1": dict(k=5, n=64, rows=98304, m=32768, old=(256, 512, 32768)),
    "conv2": dict(k=320, n=64, rows=98304, m=32768, old=(512, 512, 16384)),
    "conv3": dict(k=576, n=128, rows=32768, m=32768, old=(768, 512, 16384)),
    "conv4": dict(k=1152, n=128, rows=16384, m=16384, old=(1280, 512, 16384)),
    "conv5": dict(k=640, n=512, rows=16384, m=16384, old=(768, 512, 16384)),
}
PAD_K, PAD_N = 32, 64
SPLITS = {64: [(16, 4), (32, 2), (64, 1)], 128: [(32, 4), (64, 2), (128, 1)], 512: [(128, 4)]}


def k_l2(K):
    return next(t for t in (256, 192, 128, 64, 32) if K % t == 0)


def worker(M, K, N, tn, hn, tk2, d, iters):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    from air.backend.xrt_runner import XRTRunner
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = subprocess.run(["make", "-s", "-n", "-C", str(KDIR), "compile-kernel", f"BUILD_DIR={d}", "TILE_M=64",
                          f"TILE_N={tn}", "TILE_K_L1=32", f"TILE_K_L2={tk2}"], check=True, capture_output=True, text=True).stdout
    cmd = "\n".join(l for l in cmd.replace("\\\n", " ").splitlines() if "clang++" in l)
    assert EMU in cmd, cmd
    subprocess.run(cmd.replace(EMU, "").replace("build_peano", str(d)), shell=True, check=True, cwd=KDIR,
                   executable="/bin/bash")
    os.chdir(d)
    sys.path.insert(0, str(KDIR))
    import run as gemm
    module = gemm.build_module_gemm_cast(M, K, N, 64, tk2, 32, tn, 8, hn, arch="aie2p")
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2], stack_size=2048,
                    output_format="elf", instance_name="gemm_cast_bf16", n_perf_iters=iters, n_warmup_iters=5)
    art = be.compile(module)
    compile_s = time.time() - t0
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (M, K)).astype(bfloat16)
    b = rng.uniform(-1, 1, (K, N)).astype(bfloat16)
    ref = a.astype(np.float32) @ b.astype(np.float32)
    inv = be.load(art)
    try:
        out = np.asarray(inv(a, b, np.zeros((M, N), np.float32), np.zeros((M, N), bfloat16))[3]).reshape(M, N)
    finally:
        be.unload()
    o = out.astype(np.float32)
    corr = float(np.corrcoef(o.ravel(), ref.ravel())[0, 1])
    ok = bool(XRTRunner(report_precision=False)._check_outputs([o], [ref], rtol=0.04, atol=0.05,
                                                              max_mismatch_percentage=1)) and corr >= 0.9999
    shutil.copyfile(art.output_binary, d / "gemm.elf")
    return dict(m=M, k=K, n=N, tile_m=64, tile_k_l2=tk2, tile_k_l1=32, tile_n=tn, herd=f"8x{hn}",
                check="pass" if ok else "FAIL", corr=corr, mean_rel_l1=float(abs(o - ref).mean() / abs(ref).mean()),
                ms_per_launch=round(be.last_latency_us / 1e3, 4), compile_s=round(compile_s, 1), kernel_name=art.kernel,
                elf_sha256=hashlib.sha256((d / "gemm.elf").read_bytes()).hexdigest())


def run_point(M, K, N, tn, hn, tk2, d, iters):
    p = subprocess.run([sys.executable, __file__, "--worker", json.dumps([M, K, N, tn, hn, tk2]), str(d), "--iters",
                        str(iters)], capture_output=True, text=True)
    (d / "worker.log").write_text(p.stdout + p.stderr)
    f = d / "point.json"
    if p.returncode == 0 and f.exists():
        return json.loads(f.read_text())
    return dict(m=M, k=K, n=N, tile_n=tn, herd=f"8x{hn}", tile_k_l2=tk2, check="build/run failed",
                error=(p.stderr or p.stdout)[-1200:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/p0/exp/gemm_bf16_convpad")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--layers", nargs="+", default=list(LAYERS))
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        M, K, N, tn, hn, tk2 = json.loads(a.worker[0])
        d = Path(a.worker[1])
        r = worker(M, K, N, tn, hn, tk2, d, a.iters)
        (d / "point.json").write_text(json.dumps(r, indent=1))
        return 0
    root = Path(a.out).expanduser()
    run = root / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    art = root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True)
    rows, ok = [], True
    for name in a.layers:
        L = LAYERS[name]
        K = math.ceil(L["k"] / PAD_K) * PAD_K
        N = math.ceil(L["n"] / PAD_N) * PAD_N
        tk2 = k_l2(K)
        pts = []
        for tn, hn in SPLITS[N]:
            r = run_point(L["m"], K, N, tn, hn, tk2, run / name / f"tn{tn}_hn{hn}", a.iters)
            r["layer"] = name
            pts.append(r)
            print(json.dumps({k: r.get(k) for k in ("layer", "m", "k", "n", "tile_n", "herd", "tile_k_l2", "check",
                                                     "ms_per_launch", "corr", "compile_s")}), flush=True)
        ko, no, mo = L["old"]
        old = run_point(mo, ko, no, 128, 4, 256, run / name / "old_padded", a.iters)
        print(json.dumps({"layer": name, "old": [mo, ko, no], "check": old.get("check"),
                          "ms_per_launch": old.get("ms_per_launch")}), flush=True)
        good = [p for p in pts if p["check"] == "pass"]
        if not good or old.get("check") != "pass":
            ok = False
            rows.append(dict(layer=name, k=K, n=N, best=None, old=old))
            continue
        best = min(good, key=lambda p: p["ms_per_launch"])
        d = run / name / f"tn{best['tile_n']}_hn{best['herd'].split('x')[1]}"
        fname = f"gemm_m{best['m']}_k{K}_n{N}_native_tn{best['tile_n']}_h{best['herd']}.elf"
        shutil.copyfile(d / "gemm.elf", art / fname)
        man = {"kernel": "gemm_bf16", "variant": "convpad (experimental): real conv K/N", "method": "fused-cast",
               "mmul": "native", "file": fname, "format": "elf", "kernel_name": best["kernel_name"], "m": best["m"],
               "k": K, "n": N, "tile_m": 64, "tile_k_l2": tk2, "tile_k_l1": 32, "tile_n": best["tile_n"],
               "herd": best["herd"], "args": "A_bf16,B_bf16,C_f32,C_bf16", "sha256": best["elf_sha256"]}
        (art / f"gemm_k{K}_n{N}.json").write_text(json.dumps(man, indent=2) + "\n")
        new_call = math.ceil(L["rows"] / best["m"]) * best["ms_per_launch"]
        old_call = math.ceil(L["rows"] / mo) * old["ms_per_launch"]
        rows.append(dict(layer=name, real=f"{L['k']}x{L['n']}", new=f"{K}x{N}", old=f"{ko}x{no}", best=best, old_r=old,
                         new_ms_per_call=round(new_call, 3), old_ms_per_call=round(old_call, 3),
                         speedup=round(old_call / new_call, 2), candidates=pts))
    T = ["# conv GEMMs at the real K and N (gemm_bf16 native fused-cast, microkernel unchanged), herd 8 x herd_n", "",
         "| layer | real K x N | computed before -> now | best split tile_n x herd_n | tile_k_l2 | M | ms/launch before -> now | ms per slorado call before -> now | speedup | check | corr |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot_old = tot_new = 0.0
    for r in rows:
        if not r.get("best"):
            T.append(f"| {r['layer']} | | | FAILED | | | | | | | |")
            continue
        b, o = r["best"], r["old_r"]
        tot_old += r["old_ms_per_call"]
        tot_new += r["new_ms_per_call"]
        T.append(f"| {r['layer']} | {r['real']} | {r['old']} -> {r['new']} | {b['tile_n']} x {b['herd'].split('x')[1]} | "
                 f"{b['tile_k_l2']} | {b['m']} | {o['ms_per_launch']} -> {b['ms_per_launch']} | {r['old_ms_per_call']} -> "
                 f"{r['new_ms_per_call']} | {r['speedup']}x | {b['check']} | {b['corr']:.6f} |")
    if tot_new:
        T += ["", f"All five layers, per slorado conv call group (one call per layer): {tot_old:.2f} -> {tot_new:.2f} ms "
              f"({tot_old / tot_new:.2f}x). Candidates per layer: `{run}/<layer>/*/point.json`."]
    T += ["", f"RESULT: {'PASS' if ok else 'FAIL'}"]
    (run / "summary.md").write_text("\n".join(T) + "\n")
    (run / "rows.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(T))
    print(run)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
