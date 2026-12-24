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


def build_launch_ch(M, N, alpha, dtype=bf16, vector=16, herd_x=8, stage="full"):
    """v2 (2026-12-24): explicit channels, at most 2 input flows per core. Why: v1 has three L1 input transfers per core
    (weight once, x and y per row) and a core has 2 input DMA channels, so aircc made the channels packet-switched
    (`channel_type = "npu_dma_packet"` in placed.air.mlir), and that is what gave the wrong output (v1's one-load
    stage, 2 flows, stays circuit-switched and is correct). Here the weight row is sent down x's channel ahead of the
    x rows, so per core: XIn = [weight, x rows], YIn = y rows, OOut = output rows.
    Args: X [M, N], Y [M, N], W [N], O [M, N]."""
    if N % vector:
        raise ValueError(f"N ({N}) must be divisible by the vector width ({vector})")
    if M % herd_x:
        raise ValueError(f"M ({M}) must be divisible by herd_x ({herd_x})")
    rpt = M // herd_x

    X = air.tensor([M, N], dtype)
    Y = air.tensor([M, N], dtype)
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)
    xin = air.channel("XIn", size=[herd_x])
    yin = air.channel("YIn", size=[herd_x])
    oout = air.channel("OOut", size=[herd_x])

    with air.launch(name="add_rmsnorm") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for t in air.parallel(herd_x):
                        # the row puts depend on the weight put: two independent puts on one channel are not
                        # ordered (without this, debug_stages copy_x showed weight and x rows interleaved)
                        wtok = xin.put(W[:], indices=[t])
                        for it in air.sequential(rpt):
                            r = it + t * rpt
                            xin.put(X[r : r + 1, :], indices=[t], dependency=wtok)
                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt):
                            r = it + t * rpt
                            yin.put(Y[r : r + 1, :], indices=[t])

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

                            xin.get(weight, indices=[tx])
                            for it in air.sequential(rpt):
                                xin.get(xrow, indices=[tx])
                                yin.get(yrow, indices=[tx])
                                # debug stages: copy_x / copy_y / copy_w (out = that row), add (out = k), full
                                if stage in ("copy_x", "copy_y", "copy_w"):
                                    src = {"copy_x": xrow, "copy_y": yrow, "copy_w": weight}[stage]
                                    out[:] = src[:]
                                else:
                                    row[:] = ops.fma(alpha, xrow[:], yrow[:])
                                    if stage == "add":
                                        out[:] = row[:]
                                    else:
                                        acc[:] = ops.reduce_add(ops.cast(row[:] * row[:], f32))
                                        rstd[:] = ops.cast(ops.rsqrt(acc[:] * (1.0 / N) + EPS), dtype)
                                        out[:] = row[:] * rstd[:] * weight[:]
                                oout.put(out, indices=[tx])

                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt):
                            r = it + t * rpt
                            oout.get(O[r : r + 1, :], indices=[t])

    return launch


def build_launch_xy(M, N, alpha, dtype=bf16, vector=16, herd_x=8, stage="full"):
    """v3 (2026-12-24): x and y interleaved per row in one input, XY [M, 2N] = [x_row | y_row], one transfer per row on
    channel XYIn; the weight alone on WIn. Why: a core has 2 input DMA channels, and v2 (weight sent ahead of the x
    rows on one channel) showed that the core side lowers all gets of a channel into one repeating ring of buffer
    descriptors, so a one-off get (the weight) and per-row gets cannot share a channel (debug_stages copy_x: every
    third x row went into the weight buffer). Args: XY [M, 2N], W [N], O [M, N]."""
    if N % vector:
        raise ValueError(f"N ({N}) must be divisible by the vector width ({vector})")
    if M % herd_x:
        raise ValueError(f"M ({M}) must be divisible by herd_x ({herd_x})")
    rpt = M // herd_x

    XY = air.tensor([M, 2 * N], dtype)
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)
    xyin = air.channel("XYIn", size=[herd_x])
    win = air.channel("WIn", size=[herd_x])
    oout = air.channel("OOut", size=[herd_x])

    with air.launch(name="add_rmsnorm") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for t in air.parallel(herd_x):
                        win.put(W[:], indices=[t])
                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt):
                            r = it + t * rpt
                            xyin.put(XY[r : r + 1, :], indices=[t])

                    with air.herd([range(herd_x)], name="herd_0", shape=(herd_x,)) as herd:

                        @herd.body
                        def _(tx):
                            xy = air.alloc([2, N], dtype, scope=herd.private(), vector=vector)
                            xrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            yrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            row = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            out = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            weight = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            acc = air.alloc([1, 1], f32, scope=herd.private(), vector=vector)
                            rstd = air.alloc([1, 1], dtype, scope=herd.private(), vector=vector)

                            win.get(weight, indices=[tx])
                            for it in air.sequential(rpt):
                                xyin.get(xy, indices=[tx])
                                xr, yr = xy[0:1, :], xy[1:2, :]
                                if stage in ("copy_x", "copy_y", "copy_w"):
                                    out[:] = {"copy_x": xr, "copy_y": yr, "copy_w": weight[:]}[stage]
                                else:
                                    # ops.fma takes whole buffers / expressions, not a row of xy: copy the halves
                                    # (exact), then axpy's fma (one rounding)
                                    xrow[:] = xr
                                    yrow[:] = yr
                                    row[:] = ops.fma(alpha, xrow[:], yrow[:])
                                    if stage == "add":
                                        out[:] = row[:]
                                    else:
                                        acc[:] = ops.reduce_add(ops.cast(row[:] * row[:], f32))
                                        rstd[:] = ops.cast(ops.rsqrt(acc[:] * (1.0 / N) + EPS), dtype)
                                        out[:] = row[:] * rstd[:] * weight[:]
                                oout.put(out, indices=[tx])

                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt):
                            r = it + t * rpt
                            oout.get(O[r : r + 1, :], indices=[t])

    return launch


def build_launch_blk(M, N, alpha, dtype=bf16, vector=16, herd_x=8, rows_per_dma=4):
    """v4 (2026-12-24): v3 with blocks of rows (as experimental/rope_rows): each transfer moves rows_per_dma rows of
    XY [M, 2N] = [x_row | y_row] into L1 and rows_per_dma output rows back; the rows of a block are unrolled at trace
    time with v3's per-row ops (same ops, same order: bit-identical to v3). Streams per core: XYIn (per block), WIn
    (weight, once), OOut (per block). L1 at rows_per_dma 4: xy 8 KB + out 4 KB, both ping-ponged, + ~6 KB of rows.
    Transfers per core per launch = M / herd_x / rows_per_dma (DMA repeat limit 255).
    Args: XY [M, 2N], W [N], O [M, N]."""
    R = rows_per_dma
    if N % vector:
        raise ValueError(f"N ({N}) must be divisible by the vector width ({vector})")
    if M % (herd_x * R):
        raise ValueError(f"M ({M}) must be divisible by herd_x * rows_per_dma ({herd_x * R})")
    rpt = M // herd_x

    XY = air.tensor([M, 2 * N], dtype)
    W = air.tensor([N], dtype)
    O = air.tensor([M, N], dtype)
    xyin = air.channel("XYIn", size=[herd_x])
    win = air.channel("WIn", size=[herd_x])
    oout = air.channel("OOut", size=[herd_x])

    with air.launch(name="add_rmsnorm") as launch:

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
                            xy = air.alloc([R, 2 * N], dtype, scope=herd.private(), vector=vector)
                            out = air.alloc([R, N], dtype, scope=herd.private(), vector=vector)
                            xrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            yrow = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            row = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            weight = air.alloc([1, N], dtype, scope=herd.private(), vector=vector)
                            acc = air.alloc([1, 1], f32, scope=herd.private(), vector=vector)
                            rstd = air.alloc([1, 1], dtype, scope=herd.private(), vector=vector)

                            win.get(weight, indices=[tx])
                            for it in air.sequential(rpt // R):
                                xyin.get(xy, indices=[tx])
                                for i in range(R):
                                    xrow[:] = xy[i : i + 1, 0:N]
                                    yrow[:] = xy[i : i + 1, N : 2 * N]
                                    row[:] = ops.fma(alpha, xrow[:], yrow[:])
                                    acc[:] = ops.reduce_add(ops.cast(row[:] * row[:], f32))
                                    rstd[:] = ops.cast(ops.rsqrt(acc[:] * (1.0 / N) + EPS), dtype)
                                    out[i : i + 1, :] = row[:] * rstd[:] * weight[:]
                                oout.put(out, indices=[tx])

                    for t in air.parallel(herd_x):
                        for it in air.sequential(rpt // R):
                            r = it * R + t * rpt
                            oout.get(O[r : r + R, :], indices=[t])

    return launch


def build_module(M, N, alpha, herd_x=8, stage="full", target="npu2", design="xy", rows_per_dma=4):
    """design "blk": build_launch_blk (v4, rows_per_dma rows per transfer), args (XY, W, O).
    design "xy" (default): build_launch_xy, args (XY, W, O). "ch": build_launch_ch, args (X, Y, W, O) (wrong: weight
    and x rows share a channel). "v1": build_launch, args (X, YW = [w | y], O) (wrong: packet-switched fallback)."""
    if design == "blk":
        assert stage == "full"
        return build_launch_blk(M, N, alpha, bf16, 16, herd_x, rows_per_dma).build(target=target)
    if design == "xy":
        return build_launch_xy(M, N, alpha, bf16, 16, herd_x, stage).build(target=target)
    if design == "ch":
        return build_launch_ch(M, N, alpha, bf16, 16, herd_x, stage).build(target=target)
    return build_launch(M, N, alpha, bf16, 16, herd_x, stage).build(target=target)
