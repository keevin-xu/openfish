#!/usr/bin/env python3
"""Compile one bf16 A x bfp16ebs8 B -> bf16 C GEMM (mlir-air matrix_multiplication/bf16_x_bfp16, copied unmodified)
into an ELF + gemm_k<K>_n<N>.json for nn_npu.cpp. Args (A_bf16[M,K], B_packed u8[N/tile_n, K/tile_k_l1, tile_bytes],
C_bf16[M,N]); B is the weight block-quantized offline (8 K-contiguous values share one exponent, 8-bit mantissas),
A stays bf16, accumulation is f32 in L1 and C is narrowed to bf16.
Tiles: default the example's llama q-proj lit (TILE_M 64, TILE_N 64, TILE_K_L1 128, TILE_K_L2 = K, herd 8x4); --tile-*
override them (the tuned set from bench/gemm_sweep.py, see build_artifacts.sh).
Backend settings: the example's common_kwargs, with output_format elf.
--epilogue silu_mul (fc1 + silu_mul fused, promoted 2026-12-24 from experimental/gemm_bfp16w_silu): C has N/2 columns,
out = silu(gate) * y; the manifest gets epilogue / out_n and slorado (TxModel) interleaves fc1's
weight rows per tile_n/2 when openfish_npu_gemm_out_n() reports N/2. File gemm_bfp16w_silu_*.elf.
--epilogue rope_a (wqkv + rope fused, promoted 2026-12-24 from experimental/gemm_bfp16w_ropea): the kernel is built at
K + 2 * tile_k_l1 (A' = [x | rope table row | zeros]; B' = weights + two marked zero K chunks, see the manifest), C is
q / k rotated + v; nn_npu builds A' and B', TxModel skips rotary_emb. File gemm_bfp16w_ropea_*.elf.
--a-resident (promoted 2026-12-25 from experimental/gemm_bfp16w_ares): A rows stay in L2 while the segment sweeps up to
--n-per-seg column blocks (tile_k_l2 = K); same args and layouts, bit-identical output. File gemm_bfp16w*_ares_*.elf,
manifest a_resident / n_per_seg.
--epilogue silu_mul_bfp16 / --a-bfp16 (I part 1, promoted 2026-12-25 from experimental/gemm_bfp16w_pa): fc1's silu drain
writes fc2's packed bfp16 A tiles (fc2's own in-kernel conversion; manifest pack_out / out_layout, file *_pack_*) and fc2
pops them instead of converting (B in column-block pairs; manifest a_bfp16 / b_pairs / in_layout, file *_abfp16_*);
bit-identical to silu_mul -> plain fc2. nn_npu moves packed rows as bytes; TxModel uses the pair only when both kernels have it.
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
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tile-m", type=int, default=64)
ap.add_argument("--tile-n", type=int, default=64)
ap.add_argument("--tile-k-l1", type=int, default=128)
ap.add_argument("--tile-k-l2", type=int, default=None, help="default K")
ap.add_argument("--epilogue", choices=["none", "silu_mul", "rope_a", "silu_mul_bfp16"], default="none")
ap.add_argument("--a-bfp16", action="store_true", help="A is packed bfp16 tiles (from a silu_mul_bfp16 producer)")
ap.add_argument("--a-rg-blocks", type=int, default=None,
                help="norm_pack (I part 2): with --a-bfp16 --a-resident, A in row-group order [M / 8, blocks, 72] bytes "
                     "(written by addrmspack)")
ap.add_argument("--lut-rows", type=int, default=1024, help="rope_a: rows of the rope table (SUP T); launches T-aligned")
ap.add_argument("--rope-cols", type=int, default=1024, help="rope_a: leading output columns rotated (q, k)")
ap.add_argument("--a-resident", action="store_true",
                help="A rows resident in L2 across column blocks (tile_k_l2 = the kernel's K; --tile-k-l2 is ignored)")
ap.add_argument("--n-per-seg", type=int, default=6,
                help="--a-resident: cap on column blocks per segment (largest divisor <= cap); blocks x K steps "
                     "(K / tile_k_l1) must be <= 63 (6-bit memtile lock)")
args = ap.parse_args()

TILE = dict(tile_m=args.tile_m, tile_k_l2=args.tile_k_l2 or args.k, tile_k_l1=args.tile_k_l1, tile_n=args.tile_n,
            herd_m=8, herd_n=4)
M, K, N = args.m, args.k, args.n
assert K <= 2048, "tile_k_l2 = K is only exercised upstream up to K = 2048"

default_tiles = (TILE["tile_m"], TILE["tile_n"], TILE["tile_k_l1"], TILE["tile_k_l2"]) == (64, 64, 128, K)
silu = args.epilogue in ("silu_mul", "silu_mul_bfp16")
pack = args.epilogue == "silu_mul_bfp16"
ropea = args.epilogue == "rope_a"
# rope_a: the kernel's K is K + 2 * tile_k_l1 (A' = [x | table row | zeros]); the manifest keeps the real K (nn_npu looks
# kernels up by the op's shape) and records k_ext
K_EXT = K + 2 * TILE["tile_k_l1"] if ropea else K
# --a-resident (promoted 2026-12-25 from experimental/gemm_bfp16w_ares): one K chunk (tile_k_l2 = K_EXT), n_per_seg
# column blocks of herd_n * tile_n per segment
NPS = None
if args.a_resident:
    TILE["tile_k_l2"] = K_EXT
    blocks = N // (TILE["tile_n"] * TILE["herd_n"])
    NPS = max(x for x in range(1, min(args.n_per_seg, blocks) + 1) if blocks % x == 0)
    assert NPS * (K_EXT // TILE["tile_k_l1"]) <= 63, "--a-resident: blocks x K steps > 63 (6-bit memtile lock)"
if ropea:
    assert TILE["tile_n"] == TILE["tile_k_l1"], "rope_a: tile_n must equal tile_k_l1 (one head)"
    assert K_EXT % TILE["tile_k_l2"] == 0 and (TILE["tile_k_l2"] // TILE["tile_k_l1"]) % 2 == 0, \
        "rope_a: tile_k_l2 must split K + 2 * tile_k_l1 into an even number of K steps (an odd count overflows L1)"
    assert M % args.lut_rows == 0
build = KDIR / ((f"build_m{M}_k{K}_n{N}" if default_tiles else
                 f"build_m{M}_k{K}_n{N}_tm{TILE['tile_m']}_tn{TILE['tile_n']}_k1{TILE['tile_k_l1']}_k2{TILE['tile_k_l2']}")
                + ("_silu" if silu else "_ropea" if ropea else "") + (f"_ares{NPS}" if NPS else "")
                + ("_pack" if pack else "") + ("_abfp16" if args.a_bfp16 else "") + ("_rg" if args.a_rg_blocks else ""))
subprocess.run(["make", "-s", "-C", str(KDIR), "compile-kernel", f"BUILD_DIR={build.name}",
                f"TILE_M={TILE['tile_m']}", f"TILE_N={TILE['tile_n']}", f"TILE_K_L1={TILE['tile_k_l1']}"]
               + ["KERNEL_DEFS=" + " ".join((["-DOPENFISH_EPILOGUE_SILU_MUL"] if silu else [])
                                            + (["-DOPENFISH_OUT_BFP16"] if pack else [])
                                            + (["-DOPENFISH_EPILOGUE_ROPE_A"] if ropea else [])
                                            + (["-DOPENFISH_A_BFP16"] if args.a_bfp16 else []))], check=True)
os.chdir(build)

from air.backend.xrt import XRTBackend  # noqa: E402
import matmul_bf16_x_bfp16 as mm  # noqa: E402

module = mm.build_module(M, K_EXT, N, TILE["tile_m"], TILE["tile_k_l2"], TILE["tile_k_l1"], TILE["tile_n"],
                         TILE["herd_m"], TILE["herd_n"], epilogue=None if args.epilogue == "none" else args.epilogue,
                         **({"a_resident": True, "n_per_seg": NPS} if NPS else {}),
                         **({"a_bfp16": True} if args.a_bfp16 else {}),
                         **({"a_rg_blocks": args.a_rg_blocks} if args.a_rg_blocks else {}))
backend = XRTBackend(omit_while_true_loop=False, output_format="elf", stack_size=2048, runtime_loop_tiling_sizes=[2, 2],
                     instance_name="matmul_bf16_x_bfp16")
artifact = backend.compile(module)

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
name = (f"gemm_bfp16w{'_silu' if silu else '_ropea' if ropea else ''}{'_ares' if NPS else ''}{'_pack' if pack else ''}"
        f"{'_abfp16' if args.a_bfp16 else ''}{'_rg' if args.a_rg_blocks else ''}_m{M}_k{K}_n{N}.elf")
shutil.copyfile(artifact.output_binary, out / name)
manifest = {
    "kernel": "gemm_bf16_x_bfp16", "method": "bfp16w", "mmul": "bfp16ebs8-weights", "file": name, "format": "elf",
    "kernel_name": artifact.kernel, "m": M, "k": K, "n": N, **{k: v for k, v in TILE.items() if k.startswith("tile")},
    "tile_bytes": mm.bfp_tile_bytes(TILE["tile_n"], TILE["tile_k_l1"]),
    "herd": f"{TILE['herd_m']}x{TILE['herd_n']}",
    **({"a_resident": True, "n_per_seg": NPS} if NPS else {}),
    **({"pack_out": True, "out_layout": "bfp16 A tiles of the next GEMM: [m / tile_m, out_n / (herd_n * tile_n / 2), "
        "tile_m / 16, herd_n, row-block pairs]; tile_k_l1 of the consumer = herd_n * tile_n / 2"} if pack else {}),
    **({"a_bfp16": True, "b_pairs": True,
        "in_layout": "bfp16 A tiles [m / tile_m, k / tile_k_l1, row-block pairs]; B blocks in column-block pairs"}
       if args.a_bfp16 else {}),
    **({"a_rg_blocks": args.a_rg_blocks,
        "in_layout": f"bfp16 A blocks in row-group order [m / 8, {args.a_rg_blocks}, 72] bytes (addrmspack); B blocks in "
                     "column-block pairs" + ("; rope table tile bytes in blocks k / 8 .. (two packed tiles)" if ropea else "")}
       if args.a_rg_blocks else {}),
    "args": "A_bf16,B_bfp16ebs8_packed,C_bf16" + (" (N/2 columns)" if silu else ""),
    **({"epilogue": "silu_mul", "out_n": N // 2, "weight_rows": f"interleaved [y | gate] per {TILE['tile_n'] // 2}"}
       if silu else {}),
    **({"epilogue": "rope_a", "k_ext": K_EXT, "lut_rows": args.lut_rows, "rope_cols": args.rope_cols,
        "a_layout": f"[m, {K_EXT}] = [x (K) | rope table row (row % lut_rows): cos {TILE['tile_n'] // 2} | sin "
                    f"{TILE['tile_n'] // 2} | {TILE['tile_k_l1']} zeros]",
        "b_layout": "weights + 2 zero K chunks; exponent bytes: chunk K/tk: 1 (column tile < rope_cols) or 2; chunk "
                    "K/tk + 1: 3"} if ropea else {}),
    "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest(),
}
(out / f"gemm_k{K}_n{N}.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest))
