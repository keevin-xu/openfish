# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""openfish experiment add_rmsnorm: SUP's deepnorm residual and RMSNorm in one launch,

    k   = alpha * x + y            (x = residual stream, y = the sublayer's output; bf16, rounded once)
    out = rmsnorm(k) * weight      (kernels/rmsnorm = mlir-air weighted_rms_norm, unchanged)

Today these are two NPU ops (kernels/axpy, op "residual", then kernels/rmsnorm), with k written to memory between
them. Step 1 is axpy's own expression (`ops.fma(alpha, x, y)`, its vectorized bf16 path) and steps 2-3 are
weighted_rms_norm's lines, so the output should be bit-identical to the two kernels. Rows: one row per DMA as in
weighted_rms_norm, rows split into contiguous ranges across herd_x cores.
"""
from air import api as air
from air.api import ops
from air.api.types import bf16, f32

EPS = 1e-5


def build_launch(M, N, alpha, dtype=bf16, vector=16, herd_x=8, chunk=0, form="fma", stage="full", w_l2=True):
    """w_l2: load the weight through L2 (see below).
    stage (debug): "full"; "add" = out is k only; "norm_x" = rmsnorm(x) * w (y loaded, unused).
    chunk > 0: the row loop as (rows_per_tile // chunk) x chunk nested loops (DMA repeat counts are limited to 255)."""
    if N % vector:
        raise ValueError(f"N ({N}) must be divisible by the vector width ({vector})")
    if M % herd_x:
        raise ValueError(f"M ({M}) must be divisible by herd_x ({herd_x})")
    rows_per_tile = M // herd_x
    if chunk and rows_per_tile % chunk:
        raise ValueError(f"rows per tile ({rows_per_tile}) must be divisible by chunk ({chunk})")

    X = air.tensor([M, N], dtype)  # residual stream
    Y = air.tensor([M, N], dtype)  # sublayer output
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)

    with air.launch(name="add_rmsnorm") as launch:

        @launch.body
        def _():
            with air.segment(name="add_rmsnorm_seg") as seg:

                @seg.body
                def _():
                    # The weight goes through the memory tile (L2): each column's shim has 2 input DMA channels, and
                    # x, y and the weight straight from DDR would need 3 per core (debug 12-24: wrong output, no error).
                    l2_w = air.alloc([N], dtype, scope=seg.private())
                    if w_l2:
                        ops.load(l2_w, W[:])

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

                            ops.load(weight, l2_w[:] if w_l2 else W[:])

                            def row_body(r):
                                ops.load(xrow, X[r : r + 1, :])
                                ops.load(yrow, Y[r : r + 1, :])

                                if form == "fma":
                                    row[:] = ops.fma(alpha, xrow[:], yrow[:])
                                else:  # debug: separate multiply and add
                                    row[:] = alpha * xrow[:] + yrow[:]

                                src = xrow if stage == "norm_x" else row
                                if stage == "add":
                                    out[:] = row[:]
                                else:
                                    acc[:] = ops.reduce_add(ops.cast(src[:] * src[:], f32))
                                    rstd[:] = ops.cast(ops.rsqrt(acc[:] * (1.0 / N) + EPS), dtype)
                                    out[:] = src[:] * rstd[:] * weight[:]

                                ops.store(out, O[r : r + 1, :])

                            if chunk:
                                for c in air.sequential(rows_per_tile // chunk):
                                    for it in air.sequential(chunk):
                                        row_body(it + c * chunk + tx * rows_per_tile)
                            else:
                                for it in air.sequential(rows_per_tile):
                                    row_body(it + tx * rows_per_tile)

    return launch


def build_module(M, N, alpha, herd_x=8, chunk=0, form="fma", stage="full", w_l2=True, target="npu2"):
    return build_launch(M, N, alpha, bf16, 16, herd_x, chunk, form, stage, w_l2).build(target=target)
