#!/usr/bin/env python3
"""add_rmsnorm_cc (H: fused residual + rmsnorm, C++ microkernel) vs today's two NPU kernels (kernels/axpy: k = alpha *
x + y, then kernels/rmsnorm on k), on real SUP layer-0 data from a CPU dump (norm1 and norm2, 16,384 rows of 512 each;
experimental/add_rmsnorm/check.py's data() and default worker). One or more settings M:R (rows per launch : rows per
transfer) of the fused kernel.
PASS = some setting gives output bit-identical to axpy + rmsnorm for both norms (every setting is reported). Also:
correlation with the CPU fp32 dump (L0_normX_out) and kernel us per 8,192 rows.

  source ~/npu-env.sh && cd ~/slorado/openfish/npu
  OPENFISH_DUMP_DIR=~/p0/dump_sup16 flock -x -w 1800 $NPU_LOCK python3 experimental/add_rmsnorm_cc/check.py \
      [--settings 8192:1 8192:4] [--compile-only]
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
sys.path.insert(0, str(HERE.parent / "add_rmsnorm"))
import check as bref  # noqa: E402  (B's check: data(), run(), the default worker)

M, N, NORMS = bref.M, bref.N, bref.NORMS


def alpha_bits(alpha):
    import numpy as np
    from ml_dtypes import bfloat16
    return int(np.array([alpha], np.float32).astype(bfloat16).view(np.uint16)[0])


def worker_cc(d, dump, mf, rpd, compile_only, defs=""):
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel", f"BUILD_DIR={d}", f"DIM_N={N}",
                    f"KERNEL_DEFS={defs}"], check=True, capture_output=True, text=True)
    subprocess.run(["make", "-s", "-C", str(HERE), "emit-ll", f"BUILD_DIR={d}", f"DIM_N={N}"], check=True,
                   capture_output=True, text=True)
    os.chdir(d)
    sys.path.insert(0, str(HERE))
    from add_rmsnorm_cc import build_module
    ab = alpha_bits(bref.ALPHA)
    module = build_module(mf, N, ab, herd_x=8, rows_per_dma=rpd)
    (d / "air.mlir").write_text(str(module))
    be = XRTBackend(target_device="npu2", omit_while_true_loop=False, output_format="elf", n_perf_iters=10,
                    n_warmup_iters=3, instance_name="add_rmsnorm_cc")
    if compile_only:
        be.compile(module)
        return {"alpha_bits": hex(ab)}
    ins = {}
    for norm in NORMS:
        x, y, w, _, alpha = bref.data(dump, norm)
        assert abs(alpha - bref.ALPHA) < 1e-6, alpha
        ins[norm] = (x.astype(bfloat16), y.astype(bfloat16), w.astype(bfloat16))
    calls = [(np.concatenate([xb[b:b + mf], yb[b:b + mf]], 1).reshape(-1), w, np.zeros(mf * N, bfloat16))
             for norm in NORMS for xb, yb, w in [ins[norm]] for b in range(0, xb.shape[0], mf)]
    outs, us = bref.run(be, module, calls)
    i = 0
    for norm in NORMS:
        n_l = ins[norm][0].shape[0] // mf
        np.save(d / f"{norm}.npy", np.concatenate([outs[i + j].reshape(mf, N) for j in range(n_l)]).view(np.uint16))
        i += n_l
    return {"alpha_bits": hex(ab), "us_per_launch": us, "rows_per_launch": mf, "rows_per_dma": rpd,
            "us_total": us * M / mf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=os.environ.get("OPENFISH_DUMP_DIR"))
    ap.add_argument("--out", default="~/p0/exp/add_rmsnorm_cc/check")
    ap.add_argument("--settings", nargs="+", default=["8192:1", "8192:4"],
                    help="M:R[:copy], rows per launch : rows per DMA [: data movement only, out = x (diagnosis)]")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--worker", nargs=4, metavar=("KIND", "DIR", "M", "R"))
    ap.add_argument("--defs", default="")
    a = ap.parse_args()
    if a.worker:  # settings come from this process's own arguments, which the parent passes explicitly
        kind, d, mf, rpd = a.worker[0], Path(a.worker[1]), int(a.worker[2]), int(a.worker[3])
        if kind == "default":
            bref.worker("default", d, a.dump_dir)  # writes ms.json and norm*.npy itself
        else:
            (d / "ms.json").write_text(json.dumps(worker_cc(d, a.dump_dir, mf, rpd, a.compile_only, a.defs)))
        return 0
    import numpy as np
    from ml_dtypes import bfloat16
    out = Path(a.out).expanduser() / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    jobs = ([] if a.compile_only else [("default", "default", M, 1)]) + \
        [(f"cc_m{s.split(':')[0]}_r{s.split(':')[1]}" + ("_copy" if s.endswith(":copy") else ""), "cc",
          int(s.split(":")[0]), int(s.split(":")[1])) for s in a.settings]
    t = {}
    for name, kind, mf, rpd in jobs:
        d = out / name
        t0 = time.time()
        cmd = [sys.executable, __file__, "--dump-dir", str(a.dump_dir), "--worker", kind, str(d), str(mf), str(rpd),
               "--defs=" + ("-DOPENFISH_COPY_ONLY" if name.endswith("_copy") else "")]
        p = subprocess.run(cmd + (["--compile-only"] if a.compile_only else []), capture_output=True, text=True)
        d.mkdir(parents=True, exist_ok=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        print(f"{name:14s} exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            print((p.stderr or p.stdout)[-2500:], flush=True)
            if kind == "default":
                return 1
            continue
        t[name] = json.loads((d / "ms.json").read_text())
    if a.compile_only:
        print(json.dumps(t))
        print(out)
        return 0
    f32 = lambda v: v.view(bfloat16).astype(np.float32).ravel()
    rows, ok = {}, False
    for name, kind, _, _ in jobs[1:]:
        if name not in t:
            rows[name] = {"result": "build/run failed"}
            continue
        r = {"us_total_per_8192_rows": t[name]["us_total"], "default_us_total": t["default"]["us_total"]}
        same = True
        for norm in NORMS:
            base, fu = np.load(out / "default" / f"{norm}.npy"), np.load(out / name / f"{norm}.npy")
            ref = bref.data(a.dump_dir, norm)[3].ravel()
            diff = int((fu != base).sum())
            same &= diff == 0
            r[norm] = dict(differing_values=diff, of=int(fu.size), max_abs_diff=float(np.abs(f32(fu) - f32(base)).max()),
                           corr_vs_cpu=float(np.corrcoef(f32(fu), ref)[0, 1]),
                           corr_vs_cpu_default=float(np.corrcoef(f32(base), ref)[0, 1]))
        r["bit_identical"] = same
        r["speedup"] = round(t["default"]["us_total"] / t[name]["us_total"], 3)
        ok |= same
        rows[name] = r
        print(name, json.dumps(r), flush=True)
    res = {"m": M, "n": N, "alpha": bref.ALPHA, "us": t, "rows": rows, "result": "PASS" if ok else "FAIL"}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"result": res["result"]}))
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
