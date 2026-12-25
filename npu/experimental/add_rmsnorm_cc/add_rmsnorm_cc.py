# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""openfish experiment add_rmsnorm_cc (H): experimental/add_rmsnorm's v3 data movement with the per-row math in a
hand-written microkernel (add_rmsnorm.cc, `add_rmsnorm_rows`) instead of DSL ops.

Streams per core (as v3): XYIn (rows of XY [M, 2N] = [x_row | y_row], rows_per_dma rows per transfer), WIn (the
weight, once, its own channel: a one-off get cannot share a channel with per-row gets), OOut (rows_per_dma output
rows per transfer). Each core owns a contiguous range of M / herd_x rows. Args: XY [M, 2N], W [N], O [M, N].
L1: xy 2 * R * 4 N bytes + out 2 * R * 2 N bytes (double-buffered) + w 2 N bytes; R <= 8 at N = 512.
"""
from air import api as air
from air.api.types import bf16, i32


def build_module(M, N, alpha_bits, herd_x=8, rows_per_dma=1, dtype=bf16):
    R = rows_per_dma
    if M % (herd_x * R):
        raise ValueError(f"M ({M}) must be divisible by herd_x * rows_per_dma ({herd_x * R})")
    rpt = M // herd_x

    XY = air.tensor([M, 2 * N], dtype)
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)
    xyin = air.channel("XYIn", size=[herd_x])
    win = air.channel("WIn", size=[herd_x])
    oout = air.channel("OOut", size=[herd_x])
    kernel = air.extern("add_rmsnorm_rows", link_with="add_rmsnorm.o", scalars=[i32, i32])

    with air.launch(name="add_rmsnorm_cc") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for t in air.parallel(herd_x):
                        win.put(W[:], indices=[t])
                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt // R):
                            r = it * R + t * rpt
                            xyin.put(XY[r : r + R, :], indices=[t])

                    with air.herd([range(herd_x)], name="herd_0", shape=(herd_x,)) as herd:

                        @herd.body
                        def _(tx):
                            xy = air.alloc([R, 2 * N], dtype, scope=herd.private())
                            out = air.alloc([R, N], dtype, scope=herd.private())
                            weight = air.alloc([N], dtype, scope=herd.private())
                            win.get(weight, indices=[tx])
                            for it in air.sequential(rpt // R):
                                xyin.get(xy, indices=[tx])
                                kernel(xy, weight, out, R, alpha_bits)
                                oout.put(out, indices=[tx])

                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt // R):
                            r = it * R + t * rpt
                            oout.get(O[r : r + R, :], indices=[t])

    return launch.build(target="npu2")
