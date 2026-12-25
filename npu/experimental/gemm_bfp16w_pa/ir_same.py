#!/usr/bin/env python3
"""Promotion check (I part 1): the non-packed designs from kernels/gemm_bfp16w/matmul_bf16_x_bfp16.py give the same
MLIR as an older copy of that file. Usage: ir_same.py OLD_matmul_bf16_x_bfp16.py   (exit 1 on any difference)"""
import importlib.util
import sys
from pathlib import Path

NEW = Path(__file__).resolve().parents[2] / "kernels/gemm_bfp16w/matmul_bf16_x_bfp16.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old, new = load(sys.argv[1], "mm_old"), load(NEW, "mm_new")
#        M      K     N     tm  tk2  tk1  tn  epilogue   kwargs
CASES = [(4096, 512, 4096, 64, 512, 128, 64, None, {}),                                       # example tiles
         (32768, 2048, 512, 64, 512, 128, 64, None, {}),                                      # fc2 tuned
         (65536, 512, 512, 64, 256, 64, 64, None, {}),                                        # out_proj tuned
         (32768, 512, 4096, 64, 256, 64, 64, "silu_mul", {}),                                 # fc1 silu
         (32768, 640, 1536, 64, 128, 64, 64, "rope_a", {}),                                   # wqkv rope
         (32768, 512, 4096, 64, 512, 64, 64, None, {"a_resident": True, "n_per_seg": 4}),     # crf ares
         (32768, 512, 1024, 64, 512, 64, 64, None, {"a_resident": True, "n_per_seg": 4}),     # upsample ares
         (32768, 512, 4096, 64, 512, 64, 64, "silu_mul", {"a_resident": True, "n_per_seg": 4}),  # fc1 ares
         (32768, 640, 1536, 64, 640, 64, 64, "rope_a", {"a_resident": True, "n_per_seg": 6})]    # wqkv ares
bad = 0
for M, K, N, tm, tk2, tk1, tn, ep, kw in CASES:
    a = str(old.build_module(M, K, N, tm, tk2, tk1, tn, 8, 4, epilogue=ep, **kw))
    b = str(new.build_module(M, K, N, tm, tk2, tk1, tn, 8, 4, epilogue=ep, **kw))
    same = a == b
    bad += not same
    print(f"{'SAME' if same else 'DIFF'}  M{M} K{K} N{N} tiles {tm}/{tn}/{tk1}/{tk2} {ep} {kw}  ({len(a)} chars)")
sys.exit(1 if bad else 0)
