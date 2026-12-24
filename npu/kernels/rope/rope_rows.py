# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""openfish experiment rope_rows: half-split RoPE (kernels/rope = mlir-air rope_halfsplit) with blocks of rows.

Upstream moves one head_dim row (64 values, 128 bytes) per DMA and per kernel call, rows interleaved across the herd
(tile t: rows t, t + 8, ...). Here each core owns a contiguous range of rows and moves `rows_per_dma` rows per DMA
(input, LUT, output), calling `rope_rows` (rope_rows.cc) once per block: the same per-row math, 1/rows_per_dma of
the DMAs and calls. Upstream's note on batched DMAs (half the rows wrong at rows_per_dma 2 / 4) was about per-row
subview kernel calls under one bulk DMA; here the kernel takes the whole block, so there are no subviews.
"""
from air import api as air
from air.api import ops
from air.api.types import bf16, i32


def build_module(rows, head_dim, herd_x=8, rows_per_dma=32, dtype=bf16):
    if head_dim % 16:
        raise ValueError(f"head_dim ({head_dim}) must be divisible by 16")
    if rows % (herd_x * rows_per_dma):
        raise ValueError(f"rows ({rows}) must be divisible by herd_x * rows_per_dma ({herd_x * rows_per_dma})")
    rows_per_tile = rows // herd_x
    blk = rows_per_dma * head_dim
    total = rows * head_dim

    src = air.tensor([total], dtype)
    lut = air.tensor([total], dtype)
    dst = air.tensor([total], dtype)
    rope = air.extern("rope_rows", link_with="rope.o", scalars=[i32, i32])

    with air.launch(name="rope_blocks") as launch:  # not "rope_rows": that is the extern

        @launch.body
        def _():
            with air.segment(name="rope_seg") as seg:

                @seg.body
                def _():
                    with air.herd([range(herd_x), range(1)], name="herd_0", shape=(herd_x, 1)) as herd:

                        @herd.body
                        def _(tx, ty):
                            l1_in = air.alloc([blk], dtype, scope=herd.private())
                            l1_lut = air.alloc([blk], dtype, scope=herd.private())
                            l1_out = air.alloc([blk], dtype, scope=herd.private())
                            for b in air.sequential(0, rows_per_tile, rows_per_dma):
                                lo = (tx * rows_per_tile + b) * head_dim
                                ops.load(l1_in, src[lo : lo + blk])
                                ops.load(l1_lut, lut[lo : lo + blk])
                                rope(l1_in, l1_lut, l1_out, head_dim, rows_per_dma)
                                ops.store(l1_out, dst[lo : lo + blk])

    return launch
