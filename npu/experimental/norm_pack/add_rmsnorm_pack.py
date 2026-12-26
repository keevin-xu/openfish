# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""openfish experiment norm_pack (I part 2): kernels/add_rmsnorm (rmsnorm(alpha * x + y) * w, C++ microkernel) that
also writes its output rows as packed bfp16ebs8 A blocks for the next GEMM (fc1 after norm1, wqkv after norm2).

Streams per core: XYIn (rows_per_dma rows of XY = [x_row | y_row]), WIn (the weight, once), OOut (8 bf16 rows), POut
(the same 8 rows packed: N / 8 blocks of 72 bytes). Each core owns M / herd_x contiguous rows, in groups of 8 (one
row group = one block row of the GEMM's A). Args: XY [M, 2N], W [N], O [M, N], P [M / 8, kbt, 72] bytes; the kernel
writes blocks 0 .. N/8 - 1 of each row group and leaves blocks N/8 .. kbt - 1 alone (the rope table of wqkv's A, kept
there by the host).
L1 per core: xy 2 * R * 4N + out 2 * 8 * 2N + pk 2 * N * 9 / 8 + w 2N bytes (+ the microkernel's 4-row k scratch).
"""
from air import api as air
from air.api.types import bf16, i8, i32


def build_module(M, N, alpha_bits, herd_x=8, rows_per_dma=4, kbt=None, dtype=bf16):
    R = rows_per_dma
    G8 = 8
    kbt = kbt or N // 8
    assert G8 % R == 0 and kbt >= N // 8
    if M % (herd_x * G8):
        raise ValueError(f"M ({M}) must be divisible by herd_x * 8 ({herd_x * G8})")
    rpt = M // herd_x
    gpt = rpt // G8  # row groups per core
    nb = N // 8

    XY = air.tensor([M, 2 * N], dtype)
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)
    P = air.tensor([M // G8, kbt, 72], i8)
    xyin = air.channel("XYIn", size=[herd_x])
    win = air.channel("WIn", size=[herd_x])
    oout = air.channel("OOut", size=[herd_x])
    pout = air.channel("POut", size=[herd_x])
    kernel = air.extern("add_rmsnorm_rows_pack", link_with="add_rmsnorm.o", scalars=[i32, i32, i32])

    with air.launch(name="add_rmsnorm_pack") as launch:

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
                            out = air.alloc([G8, N], dtype, scope=herd.private())
                            pk = air.alloc([1, nb, 72], i8, scope=herd.private())
                            weight = air.alloc([N], dtype, scope=herd.private())
                            win.get(weight, indices=[tx])
                            for it in air.sequential(gpt):
                                for part in range(G8 // R):
                                    xyin.get(xy, indices=[tx])
                                    kernel(xy, weight, out, pk, R, alpha_bits, part)
                                oout.put(out, indices=[tx])
                                pout.put(pk, indices=[tx])

                    for t in air.parallel(herd_x):
                        for it in air.sequential(gpt):
                            r = it * G8 + t * rpt
                            oout.get(O[r : r + G8, :], indices=[t])
                    for t in air.parallel(herd_x):
                        for it in air.sequential(gpt):
                            g = it + t * gpt
                            pout.get(P[g : g + 1, 0:nb, :], indices=[t])

    return launch.build(target="npu2")
