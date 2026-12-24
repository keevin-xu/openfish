# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""openfish experiment add_rmsnorm: SUP's deepnorm residual and RMSNorm in one launch,

    k   = alpha * x + y            (x = residual stream, y = the sublayer's output; bf16, rounded once)
    out = rmsnorm(k) * weight      (kernels/rmsnorm = mlir-air weighted_rms_norm, unchanged)

Today these are two NPU ops (kernels/axpy, op "residual", then kernels/rmsnorm), with k written to memory between
them. Step 1 is axpy's own expression (`ops.fma(alpha, x, y)`, its vectorized bf16 path) and steps 2-3 are
weighted_rms_norm's lines, so the output should be bit-identical to the two kernels.

Arguments: X [M, N], YW [M + 1, N] = [weight row | the M rows of y], O [M, N]. The weight rides in y's buffer because
each core can only take 2 input streams from the shim: 8 cores x (x, y) uses all 16 shim channels that feed the
array, and a separate weight input silently produced wrong output at herd 8 and 4 (debug 2026-12-24; through L2:
"no ShimNOCTile has 1 output channel free" at herd 8, a routing conflict at herd 4).
Rows: one row per DMA as in weighted_rms_norm, contiguous ranges across herd_x cores. M <= 4096 at herd 8 (8192
gives a DMA repeat count of 511, limit 255).
"""
from air import api as air
from air.api import ops
from air.api.types import bf16, f32

EPS = 1e-5


def build_launch(M, N, alpha, dtype=bf16, vector=16, herd_x=8, stage="full"):
    """stage (debug): "full"; "add" = out is k only; "norm_x" = rmsnorm(x) * w; "rms_only" = norm_x without the y load
    (= weighted_rms_norm with the weight in row 0 of YW)."""
    if N % vector:
        raise ValueError(f"N ({N}) must be divisible by the vector width ({vector})")
    if M % herd_x:
        raise ValueError(f"M ({M}) must be divisible by herd_x ({herd_x})")
    rows_per_tile = M // herd_x

    X = air.tensor([M, N], dtype)  # residual stream
    YW = air.tensor([M + 1, N], dtype)  # row 0: weight; rows 1..M: sublayer output
    O = air.tensor([M, N], dtype)

    with air.launch(name="add_rmsnorm") as launch:

        @launch.body
        def _():
            with air.herd([range(herd_x)], name="herd_0", shape=(herd_x,)) as herd:

                @herd.body
                def _(tx):
                    xrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                    yrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                    row = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                    out = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                    weight = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                    acc = air.alloc([1, 1], f32, scope=herd.private(), vector=vector)
                    rstd = air.alloc([1, 1], dtype, scope=herd.private(), vector=vector)

                    ops.load(weight, YW[0:1, :])

                    for it in air.sequential(rows_per_tile):
                        r = it + tx * rows_per_tile
                        ops.load(xrow, X[r : r + 1, :])
                        if stage != "rms_only":
                            ops.load(yrow, YW[r + 1 : r + 2, :])
                            row[:] = ops.fma(alpha, xrow[:], yrow[:])
                        src = xrow if stage in ("norm_x", "rms_only") else row
                        if stage == "add":
                            out[:] = row[:]
                        else:
                            acc[:] = ops.reduce_add(ops.cast(src[:] * src[:], f32))
                            rstd[:] = ops.cast(ops.rsqrt(acc[:] * (1.0 / N) + EPS), dtype)
                            out[:] = src[:] * rstd[:] * weight[:]

                        ops.store(out, O[r : r + 1, :])

    return launch


def build_module(M, N, alpha, herd_x=8, stage="full", target="npu2"):
    return build_launch(M, N, alpha, bf16, 16, herd_x, stage).build(target=target)
