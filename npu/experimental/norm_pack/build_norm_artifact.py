#!/usr/bin/env python3
"""norm_pack (I part 2): addrmsnorm that also writes the packed bfp16 A rows -> <out-dir>/addrmspack_n<N>.elf + .json
(args XY [m, 2N], W [N], O [m, N], P [m / 8, kbt, 72] bytes; nn_npu addrmsnorm_npu_dev_xy_pack, folder
OPENFISH_NPU_ARTIFACTS_ADDRMSPACK or OPENFISH_NPU_ARTIFACTS)."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "kernels"))
from add_rmsnorm_pack import build_module  # noqa: E402
from elf_artifact import compile_elf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=8192)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--alpha", type=float, default=2.4494897)
ap.add_argument("--rows-per-dma", type=int, default=4)
ap.add_argument("--kbt", type=int, default=80, help="blocks per row group of P (wqkv's K 512 + 128 rope columns) / 8")
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()

import numpy as np  # noqa: E402
from ml_dtypes import bfloat16  # noqa: E402
alpha_bits = int(np.array([a.alpha], np.float32).astype(bfloat16).view(np.uint16)[0])
build = HERE / f"build_norm_m{a.m}_r{a.rows_per_dma}_kbt{a.kbt}"
subprocess.run(["make", "-s", "-C", str(HERE), "-f", str(HERE / "norm.mk"), "compile-kernel", f"BUILD_DIR={build}",
                f"DIM_N={a.n}"], check=True)
os.chdir(build)
module = build_module(a.m, a.n, alpha_bits, herd_x=8, rows_per_dma=a.rows_per_dma, kbt=a.kbt)
compile_elf(module, f"addrmspack_n{a.n}", a.out_dir,
            {"m": a.m, "n": a.n, "a": a.m * 2 * a.n, "b": a.n, "c": a.m * a.n, "kbt": a.kbt, "p_bytes": a.m // 8 * a.kbt * 72,
             "alpha": a.alpha, "alpha_bits": hex(alpha_bits), "rows_per_dma": a.rows_per_dma, "herd": "8x1", "eps": "1e-5",
             "args": "XY [m, 2n] = [residual | sublayer] per row, W, O, P [m / 8, kbt, 72] (packed A rows, row-group order)",
             "variant": "add_rmsnorm + packed bfp16 A output (experimental/norm_pack)"},
            instance_name="add_rmsnorm_pack")
