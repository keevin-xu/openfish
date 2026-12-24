#!/usr/bin/env python3
"""openfish experiment add_rmsnorm -> <out-dir>/add_rmsnorm_n<N>.elf + .json (args X residual, Y sublayer output,
W weight, O out; m rows per launch). nn_npu uses it for SUP's norm1 / norm2 when OPENFISH_NPU_ARTIFACTS_ADD_RMSNORM
=<out-dir> (in place of the residual axpy + rmsnorm launches)."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "kernels"))
from add_rmsnorm import build_module  # noqa: E402
from elf_artifact import compile_elf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=4096)  # 8192: DMA repeat count 511 > 255, does not compile
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--alpha", type=float, default=2.4494897)  # SUP deepnorm alpha (kernels/axpy's default)
ap.add_argument("--herd-x", type=int, default=8)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
build = HERE / f"build_m{a.m}"
build.mkdir(exist_ok=True)
os.chdir(build)
module = build_module(a.m, a.n, a.alpha, herd_x=a.herd_x)
compile_elf(module, f"add_rmsnorm_n{a.n}", a.out_dir,
            {"m": a.m, "n": a.n, "alpha": a.alpha, "herd": f"{a.herd_x}x1", "eps": "1e-5",
             "args": "X_residual,Y_sublayer,W,O", "variant": "add_rmsnorm (experimental): rmsnorm(alpha*x + y) * w"})
