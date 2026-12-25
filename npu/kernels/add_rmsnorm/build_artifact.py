#!/usr/bin/env python3
"""openfish add_rmsnorm (promoted 2026-12-25 from experimental/add_rmsnorm_cc) -> <out-dir>/addrmsnorm_n<N>.elf + .json (args XY [m, 2N] = [residual row |
sublayer row], W [N], O [m, N]; alpha compiled in, manifest alpha_bits). nn_npu runs SUP's norm1 / norm2 with it when
"addrmsnorm" is in OPENFISH_NPU_OPS and OPENFISH_NPU_ZEROCOPY (kernel folder OPENFISH_NPU_ARTIFACTS_ADDRMSNORM or
OPENFISH_NPU_ARTIFACTS)."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from add_rmsnorm_cc import build_module  # noqa: E402
from elf_artifact import compile_elf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=8192)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--alpha", type=float, default=2.4494897)  # SUP deepnorm alpha (kernels/axpy's default)
ap.add_argument("--rows-per-dma", type=int, default=8)
ap.add_argument("--herd-x", type=int, default=8)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()

import numpy as np  # noqa: E402
from ml_dtypes import bfloat16  # noqa: E402
alpha_bits = int(np.array([a.alpha], np.float32).astype(bfloat16).view(np.uint16)[0])
build = HERE / f"build_m{a.m}_r{a.rows_per_dma}"
subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel", f"BUILD_DIR={build}", f"DIM_N={a.n}"], check=True)
os.chdir(build)
module = build_module(a.m, a.n, alpha_bits, herd_x=a.herd_x, rows_per_dma=a.rows_per_dma)
compile_elf(module, f"addrmsnorm_n{a.n}", a.out_dir,
            {"m": a.m, "n": a.n, "a": a.m * 2 * a.n, "b": a.n, "c": a.m * a.n, "alpha": a.alpha,
             "alpha_bits": hex(alpha_bits), "rows_per_dma": a.rows_per_dma, "herd": f"{a.herd_x}x1", "eps": "1e-5",
             "args": "XY [m, 2n] = [residual | sublayer] per row, W, O",
             "variant": "add_rmsnorm: rmsnorm(alpha * x + y) * w, C++ microkernel (kernels/add_rmsnorm)"},
            instance_name="add_rmsnorm_cc")
