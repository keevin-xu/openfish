#!/usr/bin/env python3
"""openfish experiment rope_rows -> <out-dir>/rope_d<D>.elf + .json for nn_npu.cpp (same name and args as
kernels/rope, so nn_npu loads it in place of the default when OPENFISH_NPU_ARTIFACTS_ROPE=<out-dir>).
--rows = rows per launch (default kernel: 8192 = T * H); --lut-rows = the period of the caller's LUT (SUP: T * H = 8192):
nn_npu repeats the caller's lut_rows-row LUT to fill the launch (manifest "lut_rows")."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "kernels"))

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=65536)
ap.add_argument("--rows-per-dma", type=int, default=32)
ap.add_argument("--lut-rows", type=int, default=8192)
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--herd-x", type=int, default=8)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
assert a.rows % a.lut_rows == 0
build = HERE / f"build_r{a.rows}_b{a.rows_per_dma}"
subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel", f"BUILD_DIR={build}"], check=True)
os.chdir(build)
from rope_rows import build_module  # noqa: E402
from elf_artifact import compile_elf  # noqa: E402

module = build_module(a.rows, a.head_dim, herd_x=a.herd_x, rows_per_dma=a.rows_per_dma).build(target="npu2")
n = a.rows * a.head_dim
compile_elf(module, f"rope_d{a.head_dim}", a.out_dir,
            {"m": a.rows, "n": a.head_dim, "a": n, "b": n, "c": n, "herd": f"{a.herd_x}x1", "rows_per_dma": a.rows_per_dma,
             "lut_rows": a.lut_rows, "variant": "rope_rows (experimental): rows_per_dma rows per DMA and call"})
