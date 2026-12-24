#!/usr/bin/env python3
"""Half-split RoPE (registry rope_halfsplit + rope.o) for rows of head_dim: out = rot(x, LUT[row] = [cos..., sin...]).
Args (src[rows*D], lut[rows*D], dst[rows*D]); manifest rope_d<D>.json.

--rows-per-dma 0 (default): the upstream design (one row per DMA and call, rows interleaved over the herd).
--rows-per-dma N: the openfish block-of-rows design (rope_rows.py + rope_rows.cc, from experimental/rope_rows): each
core owns a contiguous row range and moves N rows per DMA and call. With --lut-rows L the manifest records the period
of the caller's LUT (SUP: T * H = 8192) and nn_npu repeats it to fill the launch."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=8192)
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--herd-x", type=int, default=8)
ap.add_argument("--rows-per-dma", type=int, default=0)
ap.add_argument("--lut-rows", type=int, default=0)
ap.add_argument("--out-dir", default=os.environ.get("ARTIFACTS_DIR"))
a = ap.parse_args()
n = a.rows * a.head_dim
meta = {"m": a.rows, "n": a.head_dim, "a": n, "b": n, "c": n, "herd": f"{a.herd_x}x1"}
if a.rows_per_dma:
    if a.lut_rows:
        assert a.rows % a.lut_rows == 0
        meta["lut_rows"] = a.lut_rows
    meta["rows_per_dma"] = a.rows_per_dma
    build = HERE / f"build_rows_r{a.rows}_b{a.rows_per_dma}"
    subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel", f"BUILD_DIR={build}", "KERNEL_SRC=rope_rows.cc"],
                   check=True)
else:
    assert not a.lut_rows, "--lut-rows needs --rows-per-dma"
    build = HERE / "build_peano"
    subprocess.run(["make", "-s", "-C", str(HERE), "compile-kernel"], check=True)
os.chdir(build)
from elf_artifact import compile_elf  # noqa: E402

if a.rows_per_dma:
    from rope_rows import build_module  # noqa: E402
    module = build_module(a.rows, a.head_dim, herd_x=a.herd_x, rows_per_dma=a.rows_per_dma).build(target="npu2")
else:
    from rope_halfsplit import build_module  # noqa: E402
    module = build_module(a.rows, a.head_dim, herd_x=a.herd_x).build(target="npu2")
compile_elf(module, f"rope_d{a.head_dim}", a.out_dir, meta)
