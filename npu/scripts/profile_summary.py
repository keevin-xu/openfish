#!/usr/bin/env python3
"""Summarize one profiled slorado run (custom-profiler branch; npu-adapting/profiler-plan.md, step 5).

usage: profile_summary.py <run folder>       (a folder written by profile_run.sh)

Writes <run folder>/summary/:
  summary.json        every number below
  summary.md          the tables
  timeline.json.gz    CPU / NPU / iGPU lanes + power counters, Chrome trace format: open in ui.perfetto.dev
  devices.svg         when the NPU and the iGPU are busy over the run
  stages.svg          per stage: time with the NPU busy, the iGPU busy, both, neither
  ops.svg             per op: where its time goes (NPU run, iGPU waits, syncs, guard, slorado-side work, ...)
  layer.svg           one encoder layer up close: stages, ops, NPU launches, iGPU kernels
  report.html         all of it on one page
Standard library only.
"""
import collections
import gzip
import html
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proftrace as pt  # noqa: E402

PHASES = ["ph:npu_run", "ph:wait_igpu", "ph:sync_to", "ph:sync_from", "ph:guard", "ph:guard_arm", "ph:in", "ph:out"]
SEGMENTS = [  # op breakdown: (label, color)
    ("NPU run", "#2c7a4b"),
    ("wait for iGPU", "#6a5acd"),
    ("buffer syncs", "#1f6f8b"),
    ("stale-output guard", "#8a9aa8"),
    ("queue copies in/out", "#5fb3d1"),
    ("setup (first call)", "#c9a227"),
    ("other, inside NPU call", "#d0d6dc"),
    ("outside NPU call (slorado)", "#e3a857"),
]
DEVICE_COLORS = {"NPU": "#2c7a4b", "iGPU": "#6a5acd", "both": "#d9822b", "neither": "#c3cad1"}
CATEGORY_COLORS = {
    "copy (device)": "#5fb3d1", "memset": "#a7c4d4", "attention": "#b23b2e", "gemm": "#6a5acd", "cast / copy": "#e3a857",
    "concat": "#c9a227", "elementwise": "#8a9aa8", "reduce": "#7a6f9b", "openfish": "#2c7a4b", "other": "#b0b8c0",
    "copy (host)": "#1f6f8b",
}
PART_COLORS = {"part:conv_stack": "#c9a227", "part:tx_encoder": "#1f6f8b", "part:tx_decoder": "#7a6f9b",
               "part:crf": "#b23b2e", "call:decode": "#8a9aa8"}
STAGE_COLORS = {"stage:self_attn": "#b23b2e", "stage:norm1": "#c9a227", "stage:ff": "#2c7a4b", "stage:norm2": "#1f6f8b"}


def sec(ns):
    return ns / 1e9


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0
    k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[k]


# ---------------------------------------------------------------------------------------------------------- analysis

def analyze(run):
    infer = pt.union([(m.start, m.end) for m in run.infer])
    npu_all = pt.union([(m.start, m.end) for m in run.npu])
    gpu_all = pt.union([(g.start, g.end) for g in run.kernels + run.copies])
    npu_iv, gpu_iv = pt.intersect(npu_all, infer), pt.intersect(gpu_all, infer)
    either = pt.union(npu_iv + gpu_iv)
    both = pt.intersect(npu_iv, gpu_iv)
    T = pt.total(infer)

    def devices_within(ranges):
        u = pt.union(ranges)
        t = pt.total(u)
        n, g = pt.total(pt.intersect(npu_all, u)), pt.total(pt.intersect(gpu_all, u))
        b = pt.total(pt.intersect(pt.intersect(npu_all, u), pt.intersect(gpu_all, u)))
        return dict(total_s=sec(t), npu_s=sec(n), igpu_s=sec(g), both_s=sec(b), neither_s=sec(t - (n + g - b)))

    info = run.info
    a = collections.OrderedDict()
    a["run"] = dict(
        tag=info.get("tag"), folder=run.dir, reads=info.get("reads"), wall=info.get("wall_s"),
        binary_sha256=info.get("binary_sha256"), slorado_commit=info.get("slorado_commit"),
        openfish_commit=info.get("openfish_commit"), ops=info.get("settings", {}).get("OPENFISH_NPU_OPS", ""),
        zerocopy=info.get("settings", {}).get("OPENFISH_NPU_ZEROCOPY", ""), mean_power_w=info.get("mean_power_w"),
        peak_rss_kb=info.get("peak_rss_kb"), hip_trace=run.has_hip,
        rows=dict(markers=len(run.markers), igpu_kernels=len(run.kernels), host_copies=len(run.copies)),
    )
    a["devices"] = dict(inference_s=sec(T), batches=len(run.infer), npu_busy_s=sec(pt.total(npu_iv)),
                        igpu_busy_s=sec(pt.total(gpu_iv)), both_s=sec(pt.total(both)),
                        neither_s=sec(T - pt.total(either)))
    if run.power:
        ws = [w for t, w, u in run.power if any(s <= t <= e for s, e in infer)]
        a["devices"]["mean_power_w_during_inference"] = round(sum(ws) / len(ws), 1) if ws else None

    # stages (all levels above op), summed over layers and batches
    stages = collections.OrderedDict()
    by_name = collections.defaultdict(list)
    for m in run.markers:
        if pt.level(m.name) in ("call", "part", "stage", "sub"):
            by_name[m.name].append((m.start, m.end))
    order = ["call:infer", "part:conv_stack", "part:tx_encoder", "stage:self_attn", "sub:wqkv", "sub:rotary_emb",
             "sub:sdp_attn", "sub:out_proj", "stage:norm1", "stage:ff", "stage:norm2", "part:tx_decoder", "part:crf",
             "call:decode"]
    for name in order + sorted(set(by_name) - set(order)):
        if name in by_name:
            d = devices_within(by_name[name])
            d["ranges"] = len(by_name[name])
            d["timer_s"] = run.timers.get(_TIMER.get(name, ""), None)
            stages[name] = d
    a["stages"] = stages

    # per layer x stage
    layers = collections.defaultdict(lambda: collections.defaultdict(int))
    for m in run.markers:
        if m.name.startswith("stage:") and "layer" in m.ctx:
            layers[m.ctx["layer"]][m.name] += m.dur
    a["layers"] = {k: {s: sec(v) for s, v in layers[k].items()}
                   for k in sorted(layers, key=lambda x: int(x.split(":")[1]))}

    # ops
    ops = collections.OrderedDict()
    op_ranges = collections.defaultdict(list)
    for m in run.markers:
        if m.name.startswith("op:"):
            op_ranges[m.name].append(m)
    npu_call = collections.defaultdict(int)
    phases = collections.defaultdict(lambda: collections.defaultdict(int))
    setup = collections.defaultdict(int)
    runs = collections.defaultdict(list)
    launch_tot = collections.defaultdict(list)
    for m in run.markers:
        op = m.ctx.get("op")
        if op is None:
            continue
        if m.name.startswith("npu:"):
            npu_call[op] += m.dur
        elif m.name == "launch":
            launch_tot[op].append(m.dur)
        elif m.name.startswith("ph:") and m.parent is not None and pt.level(m.parent.name) in ("launch", "npu"):
            phases[op][m.name] += m.dur
            if m.name == "ph:npu_run":
                runs[op].append(m.dur)
        elif m.name.startswith("setup:") and m.parent is not None and not m.parent.name.startswith("setup:"):
            setup[op] += m.dur
    gpu_by_op = collections.defaultdict(lambda: collections.defaultdict(int))
    for g in run.kernels + run.copies:
        gpu_by_op[g.ctx.get("op", "(no op)")][g.category] += g.dur
    for name in sorted(op_ranges, key=lambda n: -sum(m.dur for m in op_ranges[n])):
        ms = op_ranges[name]
        t = sum(m.dur for m in ms)
        ph = phases.get(name, {})
        seg = collections.OrderedDict()
        seg["NPU run"] = ph.get("ph:npu_run", 0)
        seg["wait for iGPU"] = ph.get("ph:wait_igpu", 0)
        seg["buffer syncs"] = ph.get("ph:sync_to", 0) + ph.get("ph:sync_from", 0)
        seg["stale-output guard"] = ph.get("ph:guard", 0) + ph.get("ph:guard_arm", 0)
        seg["queue copies in/out"] = ph.get("ph:in", 0) + ph.get("ph:out", 0)
        seg["setup (first call)"] = setup.get(name, 0)
        seg["other, inside NPU call"] = max(0, npu_call.get(name, 0) - sum(seg.values()))
        seg["outside NPU call (slorado)"] = max(0, t - npu_call.get(name, 0))
        r = runs.get(name, [])
        ops[name] = dict(
            calls=len(ms), total_s=sec(t), npu_call_s=sec(npu_call.get(name, 0)), launches=len(r),
            npu_run_s=sec(sum(r)),
            npu_run_ms=dict(min=min(r) / 1e6, median=statistics.median(r) / 1e6, p95=q(r, 0.95) / 1e6,
                            max=max(r) / 1e6) if r else None,
            launch_ms_median=statistics.median(launch_tot[name]) / 1e6 if launch_tot.get(name) else None,
            segments_s={k: sec(v) for k, v in seg.items()},
            phases_s={k: sec(v) for k, v in sorted(ph.items())},
            igpu_s={k: sec(v) for k, v in sorted(gpu_by_op.get(name, {}).items(), key=lambda kv: -kv[1])},
            nn_npu=run.npu_stats.get(name[3:]),
        )
    a["ops"] = ops

    # iGPU work by category, and by stage
    cat = collections.defaultdict(lambda: [0, 0])
    cat_stage = collections.defaultdict(lambda: collections.defaultdict(int))
    for g in run.kernels + run.copies:
        if not any(s <= g.start <= e for s, e in infer):
            continue
        cat[g.category][0] += 1
        cat[g.category][1] += g.dur
        where = g.ctx.get("sub") or g.ctx.get("stage") or g.ctx.get("part") or g.ctx.get("call") or "(outside)"
        cat_stage[where][g.category] += g.dur
    a["igpu_categories"] = {k: dict(count=v[0], total_s=sec(v[1])) for k, v in sorted(cat.items(), key=lambda kv: -kv[1][1])}
    a["igpu_by_stage"] = {w: {k: sec(v) for k, v in sorted(c.items(), key=lambda kv: -kv[1])} for w, c in cat_stage.items()}
    return a


_TIMER = {"call:infer": "inference", "call:decode": "decode", "part:conv_stack": "conv_stack",
          "part:tx_encoder": "tx_encoder", "part:tx_decoder": "tx_decoder", "part:crf": "crf",
          "stage:self_attn": "self_attn", "stage:norm1": "norm1", "stage:ff": "ff", "stage:norm2": "norm2",
          "sub:wqkv": "mm", "sub:rotary_emb": "rotary_emb", "sub:sdp_attn": "sdp_attn", "sub:out_proj": "out_proj"}


# ---------------------------------------------------------------------------------------------------------- tables

def tables(a):
    """[(title, note, header, rows)] shared by summary.md and report.html."""
    out = []
    r, d = a["run"], a["devices"]
    T = d["inference_s"] or 1
    out.append(("Devices during inference", "Inference = the call:infer ranges (one per batch). NPU busy = ph:npu_run "
                "(host-observed, launch overhead included); iGPU busy = kernels incl. device copies + host copies.",
                ["", "s", "share"],
                [["inference", f"{d['inference_s']:.3f}", "100%"],
                 ["NPU busy", f"{d['npu_busy_s']:.3f}", f"{100 * d['npu_busy_s'] / T:.1f}%"],
                 ["iGPU busy", f"{d['igpu_busy_s']:.3f}", f"{100 * d['igpu_busy_s'] / T:.1f}%"],
                 ["both busy", f"{d['both_s']:.3f}", f"{100 * d['both_s'] / T:.1f}%"],
                 ["neither busy (CPU work / waiting)", f"{d['neither_s']:.3f}", f"{100 * d['neither_s'] / T:.1f}%"]]))
    rows = []
    for name, s in a["stages"].items():
        tm = f"{s['timer_s']:.3f}" if s.get("timer_s") is not None else ""
        rows.append([name, str(s["ranges"]), f"{s['total_s']:.3f}", tm, f"{s['npu_s']:.3f}", f"{s['igpu_s']:.3f}",
                     f"{s['both_s']:.3f}", f"{s['neither_s']:.3f}"])
    out.append(("Stages", "Summed over layers and batches; slorado's own timer alongside. Device columns: time inside "
                "the stage with that device busy.", ["range", "n", "s", "timer s", "NPU s", "iGPU s", "both s",
                                                     "neither s"], rows))
    rows = []
    for name, o in a["ops"].items():
        seg = o["segments_s"]
        r_ = o["npu_run_ms"]
        rows.append([name, str(o["calls"]), f"{o['total_s']:.3f}", str(o["launches"] or ""),
                     f"{seg['NPU run']:.3f}" if o["launches"] else "",
                     f"{r_['median']:.2f} / {r_['p95']:.2f}" if r_ else "",
                     f"{seg['wait for iGPU']:.3f}" if o["launches"] else "",
                     f"{seg['buffer syncs'] + seg['stale-output guard'] + seg['queue copies in/out']:.3f}" if o["launches"] else "",
                     f"{seg['outside NPU call (slorado)']:.3f}",
                     ", ".join(f"{k} {v:.3f}" for k, v in list(o["igpu_s"].items())[:3])])
    out.append(("Ops", "op time = the op: ranges (nested ops such as residual inside rmsnorm count in both). NPU run "
                "per launch: median / p95 ms. syncs+guard+queue = bo.sync, stale-output guard and queuing the iGPU "
                "copies. outside = slorado-side work around the NPU call (casts, splits, the iGPU path itself). iGPU "
                "work = kernels queued inside the op, by category (they overlap the CPU waits).",
                ["op", "calls", "op s", "launches", "NPU run s", "ms/launch", "wait iGPU s", "syncs+guard+queue s",
                 "outside s", "iGPU work queued in this op (s)"], rows))
    rows = [[k, str(v["count"]), f"{v['total_s']:.3f}"] for k, v in a["igpu_categories"].items()]
    out.append(("iGPU work by kind", "Kernels and copies that started during inference. copy (device) = zero-copy "
                "copies in/out of the shared buffers; memset = padding and guard markers.", ["kind", "count", "s"], rows))
    order = [n for n in a["stages"] if n in a["igpu_by_stage"]] + sorted(set(a["igpu_by_stage"]) - set(a["stages"]))
    rows = [[w, f"{sum(a['igpu_by_stage'][w].values()):.3f}",
             ", ".join(f"{k} {v:.3f}" for k, v in list(a["igpu_by_stage"][w].items())[:4])] for w in order]
    out.append(("iGPU work by stage", "Where the iGPU kernels were queued (innermost of sub-stage, stage, part).",
                ["queued in", "s", "largest kinds (s)"], rows))
    if a["layers"]:
        names = ["stage:self_attn", "stage:norm1", "stage:ff", "stage:norm2"]
        rows = [[k] + [f"{v.get(n, 0):.3f}" for n in names] + [f"{sum(v.values()):.3f}"] for k, v in a["layers"].items()]
        out.append(("Encoder layers", "Seconds per layer, summed over batches. Layer 0 runs wqkv + RoPE itself; with "
                    "rms_qkv_rope on, layers 1-17 get them from the previous layer's norm2.",
                    ["layer"] + [n[6:] for n in names] + ["total"], rows))
    return out


def markdown(a, tabs):
    r = a["run"]
    lines = [f"# Profile summary: {r['tag']}", "",
             f"- folder `{r['folder']}`", f"- reads {r['reads']}, wall {r['wall']}, binary {r['binary_sha256']}, "
             f"slorado {r['slorado_commit']}, openfish {r['openfish_commit']}",
             f"- NPU ops: {r['ops'] or '(none: iGPU only)'}; zero-copy: {r['zerocopy'] or '(off)'}",
             f"- rows: {r['rows']['markers']} markers, {r['rows']['igpu_kernels']} iGPU kernels, "
             f"{r['rows']['host_copies']} host copies; HIP trace: {'yes' if r['hip_trace'] else 'no (iGPU work placed by stage only)'}",
             f"- mean power during inference: {a['devices'].get('mean_power_w_during_inference')} W", ""]
    for title, note, head, rows in tabs:
        lines += [f"## {title}", "", note, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(c.replace("|", "/") for c in row) + " |" for row in rows]
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------- timeline

def short_kernel(name):
    n = name[5:] if name.startswith("void ") else name
    for sep in ("<", "("):
        if sep in n:
            n = n[:n.index(sep)]
    return n.split("::")[-1][:60] or name[:60]


def timeline(run, path):
    starts = [m.start for m in run.markers] + [g.start for g in run.kernels + run.copies]
    t0 = min(starts) if starts else 0

    def us(t):
        return round((t - t0) / 1e3, 3)

    ev = []
    lanes = [(1, "CPU (slorado + nn_npu markers)"), (2, "NPU (ph:npu_run, by op)"), (3, "iGPU kernels"),
             (4, "iGPU host copies")]
    ev.append({"ph": "M", "pid": 1, "name": "process_name", "args": {"name": f"slorado {run.info.get('tag', '')}"}})
    for tid, name in lanes:
        ev.append({"ph": "M", "pid": 1, "tid": tid, "name": "thread_name", "args": {"name": name}})
        ev.append({"ph": "M", "pid": 1, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}})
    main_tid = collections.Counter(m.tid for m in run.markers).most_common(1)[0][0] if run.markers else None
    for m in run.markers:
        if m.tid != main_tid:
            continue
        ev.append({"ph": "X", "pid": 1, "tid": 1, "name": m.name, "cat": pt.level(m.name), "ts": us(m.start),
                   "dur": round(m.dur / 1e3, 3)})
    for m in run.npu:
        ev.append({"ph": "X", "pid": 1, "tid": 2, "name": (m.ctx.get("npu") or "npu:?")[4:], "cat": "npu",
                   "ts": us(m.start), "dur": round(m.dur / 1e3, 3),
                   "args": {k: m.ctx.get(k) for k in ("layer", "stage", "op")}})
    for g in run.kernels:
        ev.append({"ph": "X", "pid": 1, "tid": 3, "name": short_kernel(g.name), "cat": g.category, "ts": us(g.start),
                   "dur": round(g.dur / 1e3, 3), "args": {"kernel": g.name, "kind": g.category, **{
                       k: g.ctx.get(k) for k in ("layer", "stage", "op") if g.ctx.get(k)}}})
    for g in run.copies:
        ev.append({"ph": "X", "pid": 1, "tid": 4, "name": g.name, "cat": "copy", "ts": us(g.start),
                   "dur": round(g.dur / 1e3, 3), "args": {k: g.ctx.get(k) for k in ("stage", "op") if g.ctx.get(k)}})
    for t, w, u in run.power:
        if t >= t0:
            ev.append({"ph": "C", "pid": 1, "name": "power (W)", "ts": us(t), "args": {"W": w}})
            if u is not None:
                ev.append({"ph": "C", "pid": 1, "name": "iGPU use (%)", "ts": us(t), "args": {"use": u}})
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev, "displayTimeUnit": "ms"}, f, separators=(",", ":"))
    return len(ev)


# ---------------------------------------------------------------------------------------------------------- SVG

FONT = "font-family='IBM Plex Sans, Helvetica, Arial, sans-serif'"


def svg_open(w, h, title):
    return [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT} "
            f"font-size='12' role='img' aria-label='{html.escape(title)}'>",
            f"<rect width='{w}' height='{h}' fill='#ffffff'/>",
            f"<text x='16' y='22' font-size='14' font-weight='600' fill='#1d2329'>{html.escape(title)}</text>"]


def nice_step(span):
    for s in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
        if span / s <= 10:
            return s
    return 1000


def axis(parts, x0, x1, y, lo, hi, unit="s", scale=1.0):
    """Ticks for values lo..hi (in `unit` after * scale) drawn from x0 to x1."""
    span = (hi - lo) * scale
    step = nice_step(span) if span > 0 else 1
    parts.append(f"<line x1='{x0}' y1='{y}' x2='{x1}' y2='{y}' stroke='#9aa6b1'/>")
    v = 0.0
    while v <= span + 1e-9:
        x = x0 + (x1 - x0) * (v / span if span else 0)
        lab = f"{v:g}"
        parts.append(f"<line x1='{x:.1f}' y1='{y}' x2='{x:.1f}' y2='{y + 4}' stroke='#9aa6b1'/>")
        parts.append(f"<text x='{x:.1f}' y='{y + 16}' text-anchor='middle' fill='#5d6873'>{lab}</text>")
        v += step
    parts.append(f"<text x='{x1}' y='{y + 30}' text-anchor='end' fill='#5d6873'>{unit}</text>")


def lane(parts, iv, lo, hi, x0, x1, y, h, color, min_px=0.6):
    """Busy intervals (ns) as rects, merged at pixel resolution."""
    if hi <= lo:
        return
    k = (x1 - x0) / (hi - lo)
    cur = None
    for s, e in pt.union(pt.clip(iv, lo, hi)):
        a, b = x0 + (s - lo) * k, x0 + (e - lo) * k
        if cur and a - cur[1] < 0.5:
            cur[1] = max(cur[1], b)
        else:
            if cur:
                parts.append(f"<rect x='{cur[0]:.2f}' y='{y}' width='{max(cur[1] - cur[0], min_px):.2f}' height='{h}' fill='{color}'/>")
            cur = [a, b]
    if cur:
        parts.append(f"<rect x='{cur[0]:.2f}' y='{y}' width='{max(cur[1] - cur[0], min_px):.2f}' height='{h}' fill='{color}'/>")


def density_lane(parts, iv, lo, hi, x0, x1, y, h, color, px=1.0):
    """Busy share per pixel column as opacity: dense short intervals stay honest instead of merging into a solid bar."""
    if hi <= lo:
        return
    n = max(1, int((x1 - x0) / px))
    width = (hi - lo) / n
    busy = [0.0] * n
    for s, e in pt.union(pt.clip(iv, lo, hi)):
        i = int((s - lo) / width)
        while s < e and i < n:
            b_end = lo + (i + 1) * width
            busy[i] += min(e, b_end) - s
            s = b_end
            i += 1
    run_start, run_op = None, None
    for i in range(n + 1):  # merge neighbouring columns with the same (rounded) opacity
        op = round(min(1.0, busy[i] / width), 1) if i < n else None
        if op != run_op:
            if run_op:
                parts.append(f"<rect x='{x0 + run_start * px:.2f}' y='{y}' width='{(i - run_start) * px:.2f}' height='{h}' "
                             f"fill='{color}' fill-opacity='{max(run_op, 0.15):.1f}'/>")
            run_start, run_op = i, op


def legend(parts, items, x, y, width):
    cx, cy = x, y
    for label, color in items:
        w = 16 + 7 * len(label) + 18
        if cx + w > x + width:
            cx, cy = x, cy + 18
        parts.append(f"<rect x='{cx}' y='{cy - 10}' width='11' height='11' rx='2' fill='{color}'/>")
        parts.append(f"<text x='{cx + 16}' y='{cy}' fill='#1d2329'>{html.escape(label)}</text>")
        cx += w
    return cy


def svg_devices(run, path):
    if not run.infer:
        return
    lo, hi = run.infer[0].start, run.infer[-1].end
    W, x0, x1 = 1100, 150, 1080
    p = svg_open(W, 250, "Device activity over the run")
    rows = [("model part", None), ("NPU busy", DEVICE_COLORS["NPU"]), ("iGPU busy", DEVICE_COLORS["iGPU"]),
            ("neither busy", DEVICE_COLORS["neither"])]
    npu = pt.union([(m.start, m.end) for m in run.npu])
    gpu = pt.union([(g.start, g.end) for g in run.kernels + run.copies])
    infer = pt.union([(m.start, m.end) for m in run.infer])
    neither = []
    busy = pt.union(npu + gpu)
    for s, e in infer:  # complement of busy inside infer
        cur = s
        for bs, be in pt.clip(busy, s, e):
            if bs > cur:
                neither.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            neither.append((cur, e))
    y = 44
    for label, color in rows:
        p.append(f"<text x='{x0 - 10}' y='{y + 15}' text-anchor='end' fill='#1d2329'>{label}</text>")
        p.append(f"<rect x='{x0}' y='{y}' width='{x1 - x0}' height='22' fill='#f0f3f5'/>")
        if label == "model part":
            for m in run.markers:
                if m.name in PART_COLORS:
                    lane(p, [(m.start, m.end)], lo, hi, x0, x1, y, 22, PART_COLORS[m.name])
        else:
            density_lane(p, {"NPU busy": npu, "iGPU busy": gpu, "neither busy": neither}[label], lo, hi, x0, x1, y, 22, color)
        y += 32
    axis(p, x0, x1, y + 2, lo / 1e9, hi / 1e9)
    p.append(f"<text x='{x1}' y='{y + 70}' text-anchor='end' fill='#5d6873' font-size='11'>shade = share of each "
             f"pixel's time ({(hi - lo) / 1e6 / (x1 - x0):.0f} ms) that is busy</text>")
    legend(p, [(k[5:] if k.startswith("part:") else k[5:], c) for k, c in PART_COLORS.items()], x0, y + 50, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))


def svg_stages(a, path):
    names = [n for n in ["part:conv_stack", "stage:self_attn", "stage:norm1", "stage:ff", "stage:norm2",
                         "part:tx_decoder", "part:crf"] if n in a["stages"]]
    if not names:
        return
    W, x0, x1 = 1100, 150, 1000
    H = 70 + 30 * len(names) + 60
    p = svg_open(W, H, "Per stage: which device is busy (summed over layers and batches)")
    mx = max(a["stages"][n]["total_s"] for n in names) or 1
    y = 44
    for n in names:
        s = a["stages"][n]
        segs = [("NPU only", s["npu_s"] - s["both_s"], DEVICE_COLORS["NPU"]),
                ("both", s["both_s"], DEVICE_COLORS["both"]),
                ("iGPU only", s["igpu_s"] - s["both_s"], DEVICE_COLORS["iGPU"]),
                ("neither", max(0.0, s["neither_s"]), DEVICE_COLORS["neither"])]
        p.append(f"<text x='{x0 - 10}' y='{y + 14}' text-anchor='end' fill='#1d2329'>{n.split(':')[1]}</text>")
        x = x0
        for label, v, c in segs:
            w = (x1 - x0) * v / mx
            if w > 0:
                p.append(f"<rect x='{x:.2f}' y='{y}' width='{w:.2f}' height='20' fill='{c}'><title>{label}: {v:.3f} s</title></rect>")
            x += w
        p.append(f"<text x='{x + 6:.1f}' y='{y + 14}' fill='#5d6873'>{s['total_s']:.2f} s</text>")
        y += 30
    axis(p, x0, x1, y + 2, 0, mx)
    legend(p, [("NPU only", DEVICE_COLORS["NPU"]), ("both", DEVICE_COLORS["both"]), ("iGPU only", DEVICE_COLORS["iGPU"]),
               ("neither (CPU work / waiting)", DEVICE_COLORS["neither"])], x0, y + 48, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))


def svg_ops(a, path):
    ops = [(n, o) for n, o in a["ops"].items() if o["total_s"] > 0.0005]
    if not ops:
        return
    W, x0, x1 = 1100, 150, 1000
    H = 70 + 28 * len(ops) + 80
    p = svg_open(W, H, "Per op: where its time goes (summed over calls)")
    mx = max(o["total_s"] for _, o in ops) or 1
    y = 44
    for n, o in ops:
        p.append(f"<text x='{x0 - 10}' y='{y + 13}' text-anchor='end' fill='#1d2329'>{n[3:]}</text>")
        x = x0
        for label, c in SEGMENTS:
            v = o["segments_s"].get(label, 0)
            w = (x1 - x0) * v / mx
            if w > 0:
                p.append(f"<rect x='{x:.2f}' y='{y}' width='{w:.2f}' height='18' fill='{c}'><title>{label}: {v:.3f} s</title></rect>")
            x += w
        p.append(f"<text x='{x + 6:.1f}' y='{y + 13}' fill='#5d6873'>{o['total_s']:.2f} s</text>")
        y += 28
    axis(p, x0, x1, y + 2, 0, mx)
    legend(p, SEGMENTS, x0, y + 48, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))


def svg_layer(run, path):
    layers = [m for m in run.markers if m.name.startswith("layer:") and (not run.infer or m.ctx.get("call"))]
    if not layers:
        return None
    first = [m for m in layers if run.infer and run.infer[0].start <= m.start <= run.infer[0].end] or layers
    pick = next((m for m in first if m.name == "layer:9"), first[len(first) // 2])
    lo, hi = pick.start, pick.end
    W, x0, x1 = 1100, 150, 1080
    rows = ["stage", "sub / op", "NPU launches", "iGPU kernels"]
    p = svg_open(W, 260, f"One encoder layer up close ({pick.name}, first batch)")
    y = 44
    inside = [m for m in run.markers if m.tid == pick.tid and m.start >= lo and m.end <= hi]
    k = (x1 - x0) / max(hi - lo, 1)
    for label in rows:
        p.append(f"<text x='{x0 - 10}' y='{y + 15}' text-anchor='end' fill='#1d2329'>{label}</text>")
        p.append(f"<rect x='{x0}' y='{y}' width='{x1 - x0}' height='22' fill='#f0f3f5'/>")
        if label == "stage":
            sel = [(m, STAGE_COLORS.get(m.name, "#8a9aa8")) for m in inside if m.name.startswith("stage:")]
        elif label == "sub / op":
            sel = [(m, "#9fb6c3" if m.name.startswith("sub:") else "#e3a857") for m in inside
                   if m.name.startswith("op:") and m.parent and not m.parent.name.startswith("op:")]
        elif label == "NPU launches":
            sel = [(m, DEVICE_COLORS["NPU"]) for m in inside if m.name == "ph:npu_run"]
        else:
            sel = []
            by_cat = collections.defaultdict(list)  # one merged lane per kind keeps the file small
            for g in run.kernels + run.copies:
                if g.end > lo and g.start < hi:
                    by_cat[g.category].append((g.start, g.end))
            for c, iv in sorted(by_cat.items(), key=lambda kv: -pt.total(pt.union(kv[1]))):
                density_lane(p, iv, lo, hi, x0, x1, y, 22, CATEGORY_COLORS.get(c, "#b0b8c0"))
        for m, c in sel:
            a_, b_ = x0 + (m.start - lo) * k, x0 + (m.end - lo) * k
            nm = m.name.split(":", 1)[-1] if label != "NPU launches" else (m.ctx.get("npu") or "")[4:]
            stroke = " stroke='#ffffff' stroke-width='0.5'" if b_ - a_ > 3 else ""
            p.append(f"<rect x='{a_:.2f}' y='{y}' width='{max(b_ - a_, 0.6):.2f}' height='22' fill='{c}'{stroke}>"
                     f"<title>{html.escape(nm)} {m.dur / 1e6:.2f} ms</title></rect>")
            if b_ - a_ > 7 * len(nm) + 6 and label != "NPU launches":
                p.append(f"<text x='{(a_ + b_) / 2:.1f}' y='{y + 15}' text-anchor='middle' fill='#1d2329' "
                         f"font-size='11'>{html.escape(nm)}</text>")
        y += 32
    axis(p, x0, x1, y + 2, 0, (hi - lo) / 1e6, unit="ms")
    cats = sorted({g.category for g in run.kernels + run.copies if g.end > lo and g.start < hi})
    legend(p, [(c, CATEGORY_COLORS.get(c, "#b0b8c0")) for c in cats], x0, y + 48, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))
    return pick.name


# ---------------------------------------------------------------------------------------------------------- HTML

def report_html(a, tabs, svgs, path):
    r = a["run"]
    d = a["devices"]
    css = """
:root{--bg:#f6f7f8;--surface:#fff;--fg:#1d2329;--muted:#5d6873;--rule:#d9dee3;--head:#f0f3f5}
@media (prefers-color-scheme:dark){:root{--bg:#12161a;--surface:#192026;--fg:#e3e8ec;--muted:#9aa6b1;--rule:#2c353d;--head:#1e262d}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "IBM Plex Sans",system-ui,sans-serif;padding:32px 20px 64px}
main{max-width:1120px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1{font-size:1.6rem;margin:0}h2{font-size:1.15rem;margin:0 0 6px}p{margin:0 0 8px;max-width:80ch}
.meta{font:12.5px/1.6 ui-monospace,Menlo,monospace;color:var(--muted)}
.note{color:var(--muted);font-size:13px}
.frame{overflow-x:auto;border:1px solid var(--rule);border-radius:8px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--rule);white-space:nowrap}
th{background:var(--head);color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}
td:not(:first-child){font-variant-numeric:tabular-nums}
.chart{overflow-x:auto;border:1px solid var(--rule);border-radius:8px;background:#fff}
.chart svg{display:block;max-width:none}
"""
    T = d["inference_s"] or 1
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Profile {html.escape(str(r['tag']))}</title><style>{css}</style></head><body><main>",
             f"<header><h1>Profile: {html.escape(str(r['tag']))}</h1>",
             f"<div class='meta'>{r['reads']} reads · wall {r['wall']} · inference {d['inference_s']:.2f} s · "
             f"NPU busy {100 * d['npu_busy_s'] / T:.0f}% · iGPU busy {100 * d['igpu_busy_s'] / T:.0f}% · "
             f"neither {100 * d['neither_s'] / T:.0f}% · binary {r['binary_sha256']} · slorado {r['slorado_commit']} · "
             f"openfish {r['openfish_commit']}</div>",
             f"<div class='meta'>NPU ops: {html.escape(r['ops'] or '(none: iGPU only)')} · zero-copy: "
             f"{html.escape(r['zerocopy'] or '(off)')} · HIP trace: {'yes' if r['hip_trace'] else 'no'}</div></header>"]
    for title, fname in svgs:
        if os.path.exists(fname):
            parts.append(f"<section><h2>{html.escape(title)}</h2><div class='chart'>{open(fname).read()}</div></section>")
    for title, note, head, rows in tabs:
        parts.append(f"<section><h2>{html.escape(title)}</h2><p class='note'>{html.escape(note)}</p><div class='frame'><table>"
                     "<thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows)
                     + "</tbody></table></div></section>")
    parts.append("<section><p class='note'>Interactive timeline: open summary/timeline.json.gz in ui.perfetto.dev "
                 "(lanes CPU / NPU / iGPU kernels / iGPU host copies, plus power and iGPU use).</p></section>")
    parts.append("</main></body></html>")
    open(path, "w").write("\n".join(parts))


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run_dir = sys.argv[1].rstrip("/")
    out = os.path.join(run_dir, "summary")
    os.makedirs(out, exist_ok=True)
    run = pt.load(run_dir)
    if not run.markers:
        print(f"{run_dir}: no markers (not a profiled run?)")
        return 1
    a = analyze(run)
    tabs = tables(a)
    json.dump(a, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write(markdown(a, tabs))
    n_ev = timeline(run, os.path.join(out, "timeline.json.gz"))
    svg_devices(run, os.path.join(out, "devices.svg"))
    svg_stages(a, os.path.join(out, "stages.svg"))
    svg_ops(a, os.path.join(out, "ops.svg"))
    picked = svg_layer(run, os.path.join(out, "layer.svg"))
    report_html(a, tabs, [("Device activity over the run", os.path.join(out, "devices.svg")),
                          ("Per stage: which device is busy", os.path.join(out, "stages.svg")),
                          ("Per op: where the time goes", os.path.join(out, "ops.svg")),
                          (f"One encoder layer up close ({picked})", os.path.join(out, "layer.svg"))],
                os.path.join(out, "report.html"))
    d = a["devices"]
    print(f"{a['run']['tag']}: inference {d['inference_s']:.3f} s, NPU busy {d['npu_busy_s']:.3f}, iGPU busy "
          f"{d['igpu_busy_s']:.3f}, both {d['both_s']:.3f}, neither {d['neither_s']:.3f}; timeline {n_ev} events")
    print(f"wrote {out}/summary.md, summary.json, timeline.json.gz, devices.svg, stages.svg, ops.svg, layer.svg, report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
