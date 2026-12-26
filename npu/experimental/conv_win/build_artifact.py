#!/usr/bin/env python3
"""Compile one registry fused-cast bf16 GEMM (no NPU needed) into an ELF + gemm_k<K>_n<N>.json for nn_npu.cpp.

--mmul bfp16: registry build (AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16; fast, lossy on heavy-tailed data)
--mmul native: the same mm_aie2p.cc without that define (accurate, ~CPU speed); see npu/bench/results.md.
Same module/backend settings as test/test_gemm_npu.py (the Phase-1 path).
--tile-n / --herd-n / --tile-k-l2 (2026-12-24, from npu/experimental/gemm_bf16_convpad): conv's GEMMs at the real conv
K and N (e.g. N 64 = tile_n 16 x herd_n 4); defaults are the registry tiling above. The M*K*N >= 4e9 check (registry
regime) only applies to the default tiling.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

KDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KDIR))

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=4096)
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--mmul", choices=["bfp16", "native"], required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tile-n", type=int, default=128)
ap.add_argument("--herd-n", type=int, default=4)
ap.add_argument("--tile-k-l2", type=int, default=256)
ap.add_argument("--conv-x", default=None, help="J (conv_win): tpad,c,s,tout -- A is the padded conv input X, windows read by the DMA")
args = ap.parse_args()
CX = tuple(int(v) for v in args.conv_x.split(",")) if args.conv_x else None
if CX:  # nn_npu binds each launch's chunks as a pool sub-buffer (4 KB-aligned offsets)
    assert (args.m // CX[3]) * CX[0] * CX[1] * 2 % 4096 == 0, "conv_x: a launch's chunks must be a multiple of 4 KB"

TILE = dict(tile_m=64, tile_k_l2=args.tile_k_l2, tile_k_l1=32, tile_n=args.tile_n, herd_m=8, herd_n=args.herd_n)
M, K, N = args.m, args.k, args.n
registry = (TILE["tile_n"], TILE["herd_n"], TILE["tile_k_l2"]) == (128, 4, 256)
assert not registry or M * K * N >= 4e9, "fused-cast is the registry choice only for M*K*N >= 4e9"
for c in (M % (TILE["tile_m"] * TILE["herd_m"]), K % TILE["tile_k_l2"], N % (TILE["tile_n"] * TILE["herd_n"])):
    assert c == 0, f"illegal tiling for {M}x{K}x{N}"

tag = ("" if registry else f"_tn{TILE['tile_n']}_h{TILE['herd_m']}x{TILE['herd_n']}_k2{TILE['tile_k_l2']}") + ("_win" if CX else "")
build = KDIR / f"build_{args.mmul}_m{M}_k{K}_n{N}{tag}"
mk = subprocess.run(["make", "-s", "-n", "-C", str(KDIR), "compile-kernel", f"TILE_M={TILE['tile_m']}",
                     f"TILE_N={TILE['tile_n']}", f"TILE_K_L1={TILE['tile_k_l1']}", f"TILE_K_L2={TILE['tile_k_l2']}"],
                    check=True, capture_output=True, text=True).stdout
flag = "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"
assert flag in mk
if args.mmul == "native":
    mk = mk.replace(flag, "")
mk = mk.replace("build_peano", build.name)
subprocess.run(mk, shell=True, check=True, cwd=KDIR, executable="/bin/bash")
os.chdir(build)

from air.backend.xrt import XRTBackend  # noqa: E402
import run as gemm  # noqa: E402

module = gemm.build_module_gemm_cast(M, K, N, TILE["tile_m"], TILE["tile_k_l2"], TILE["tile_k_l1"], TILE["tile_n"],
                                     TILE["herd_m"], TILE["herd_n"], arch="aie2p", **({"conv_x": CX} if CX else {}))
backend = XRTBackend(target_device="npu2", omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2],
                     stack_size=2048, output_format="elf", instance_name="gemm_cast_bf16")
artifact = backend.compile(module)

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
name = f"gemm_m{M}_k{K}_n{N}_{args.mmul}{tag}.elf"
shutil.copyfile(artifact.output_binary, out / name)
manifest = {
    "kernel": "gemm_bf16", "method": "fused-cast", "mmul": args.mmul, "file": name, "format": "elf",
    "kernel_name": artifact.kernel, "m": M, "k": K, "n": N, **{k: v for k, v in TILE.items() if k.startswith("tile")},
    "herd": f"{TILE['herd_m']}x{TILE['herd_n']}", "args": "A_bf16,B_bf16,C_f32,C_bf16",
    **({"conv_x": "x".join(str(v) for v in CX), "a_layout": "X [m / tout, tpad, c] bf16 (padded, time-major); K = tap * c + channel"} if CX else {}),
    "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest(),
}
(out / f"gemm_k{K}_n{N}.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest))
