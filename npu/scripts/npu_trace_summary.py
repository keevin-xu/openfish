#!/usr/bin/env python3
"""Summarize an NPU hardware trace (custom-profiler branch): is a kernel's core computing or waiting?

usage: npu_trace_summary.py <dir with trace.json> [--tile M,N,K] [--zoom-cycles C] [--title T]

<dir>/trace.json is mlir-aie's parsed trace (python3 -m aie.utils.trace.parse), e.g. from
npu/test/trace_gemm_feasibility.py. The matmul microkernel brackets every call with event0()/event1()
(INSTR_EVENT_0/1), so per core: time inside the microkernel (computing) vs the gaps between calls (waiting for the
next input buffer / output space, loop and lock overhead). Calls much shorter than the median are the C-tile zeroing.
Timestamps are NPU cycles.

Writes <dir>/summary/:
  npu_summary.md / .json   per core: traced window, calls, % in matmul / zeroing / gaps, median call and gap,
                           input-port busy %, FLOP per cycle
  npu_cores.svg            the whole traced window, one lane per core, shaded by the share of time inside the
                           microkernel
  npu_zoom.svg             the first C cycles (default 150,000) of four cores: each call, each gap, the input port
  npu_trace.json.gz        the same for ui.perfetto.dev without the per-instruction events (zoomable; 1 us = 1 cycle)
  npu_report.html          all of it on one page
Standard library only.
"""
import argparse
import collections
import gzip
import html
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_summary as ps  # noqa: E402  (SVG helpers)

COMPUTE, ZERO, GAP, PORT = "#2c7a4b", "#c9a227", "#e8ecef", "#5fb3d1"


def load(path):
    """One JSON event per line; keep everything but INSTR_VECTOR, which is only counted per core."""
    names, cores = {}, collections.defaultdict(lambda: collections.defaultdict(list))
    vec = collections.Counter()
    first, last = {}, {}
    with open(path) as f:
        for line in f:
            line = line.strip().lstrip("[").rstrip(",").rstrip("]")
            if not line:
                continue
            if '"INSTR_VECTOR"' in line and '"ph": "M"' not in line:
                vec[int(line.split('"pid": ')[1].split(",")[0])] += 1
                continue
            e = json.loads(line)
            pid = e.get("pid")
            if e.get("ph") == "M":
                if e.get("name") == "process_name":
                    names[pid] = e["args"]["name"].replace("core_trace for ", "")
                continue
            ts = e.get("ts")
            if ts is None:
                continue
            first[pid] = min(first.get(pid, ts), ts)
            last[pid] = max(last.get(pid, ts), ts)
            cores[pid][(e["name"], e["ph"])].append(ts)
    return names, cores, vec, first, last


def pairs(begins, ends):
    """[(b, first e after b)] for paired B/E or event0/event1 lists."""
    out, j = [], 0
    ends = sorted(ends)
    for b in sorted(begins):
        while j < len(ends) and ends[j] <= b:
            j += 1
        if j < len(ends):
            out.append((b, ends[j]))
    return out


def analyze(names, cores, vec, first, last, tile):
    m, n, k = tile
    flop_call = 2 * m * n * k
    res = collections.OrderedDict()
    for pid in sorted(names, key=lambda p: names[p]):
        c = cores[pid]
        calls = pairs(c.get(("INSTR_EVENT_0", "B"), []), c.get(("INSTR_EVENT_1", "B"), []))
        if not calls:
            continue
        durs = [e - b for b, e in calls]
        long_ = max(durs)
        mat = [(b, e) for b, e in calls if e - b >= 0.3 * long_]
        zero = [(b, e) for b, e in calls if e - b < 0.3 * long_]
        lo, hi = calls[0][0], calls[-1][1]
        span = hi - lo
        gaps = [calls[i + 1][0] - calls[i][1] for i in range(len(calls) - 1)]
        port = pairs(c.get(("PORT_RUNNING_0", "B"), []), c.get(("PORT_RUNNING_0", "E"), []))
        port_busy = sum(min(e, hi) - max(b, lo) for b, e in port if e > lo and b < hi)
        t_mat = sum(e - b for b, e in mat)
        res[names[pid]] = dict(
            pid=pid, window_cycles=last[pid] - first[pid], span_cycles=span, matmul_calls=len(mat),
            zero_calls=len(zero), matmul_pct=100 * t_mat / span, zero_pct=100 * sum(e - b for b, e in zero) / span,
            gap_pct=100 * sum(gaps) / span, median_matmul_cycles=statistics.median(e - b for b, e in mat),
            median_gap_cycles=statistics.median(gaps) if gaps else 0, max_gap_cycles=max(gaps) if gaps else 0,
            lock_acquires=len(c.get(("INSTR_LOCK_ACQUIRE_REQ", "B"), [])), input_port_busy_pct=100 * port_busy / span,
            vector_instr=vec.get(pid, 0), flop_per_cycle_in_kernel=flop_call * len(mat) / t_mat,
            flop_per_cycle_overall=flop_call * len(mat) / span, _calls=calls, _mat=mat, _zero=zero, _port=port)
    return res


def svg_cores(res, path, title):
    W, x0, x1 = 1100, 120, 1030
    rows = list(res.items())
    H = 60 + 26 * len(rows) + 70
    p = ps.svg_open(W, H, title)
    hi = max(r["_calls"][-1][1] for _, r in rows)
    y = 44
    for name, r in rows:
        end = x0 + (x1 - x0) * r["_calls"][-1][1] / hi
        p.append(f"<text x='{x0 - 10}' y='{y + 14}' text-anchor='end' fill='#1d2329'>core {html.escape(name)}</text>")
        p.append(f"<rect x='{x0}' y='{y}' width='{end - x0:.1f}' height='18' fill='{GAP}'/>")
        ps.density_lane(p, r["_mat"], 0, hi, x0, x1, y, 18, COMPUTE)
        ps.density_lane(p, r["_zero"], 0, hi, x0, x1, y, 18, ZERO)
        p.append(f"<line x1='{end:.1f}' y1='{y - 2}' x2='{end:.1f}' y2='{y + 20}' stroke='#b23b2e' stroke-width='1.5'/>")
        p.append(f"<text x='{x1 + 4}' y='{y + 14}' fill='#5d6873' font-size='11'>{r['matmul_pct']:.1f}%</text>")
        y += 26
    ps.axis(p, x0, x1, y + 2, 0, hi / 1e6, unit="million NPU cycles")
    ps.legend(p, [("inside matmul microkernel", COMPUTE), ("zeroing C tile", ZERO), ("between calls", GAP),
                  ("end of traced window (buffer full)", "#b23b2e")], x0, y + 48, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))


def svg_zoom(res, path, cycles, title):
    W, x0, x1 = 1100, 150, 1080
    rows = list(res.items())[:4]
    H = 60 + 60 * len(rows) + 70
    p = ps.svg_open(W, H, title)
    k = (x1 - x0) / cycles
    y = 44
    for name, r in rows:
        lo = r["_calls"][0][0]
        hi = lo + cycles
        for label, iv, color, h in (("core " + name, None, None, 22), ("input port", r["_port"], PORT, 12)):
            p.append(f"<text x='{x0 - 10}' y='{y + (15 if h == 22 else 10)}' text-anchor='end' fill='#1d2329' "
                     f"font-size='{12 if h == 22 else 11}'>{html.escape(label)}</text>")
            p.append(f"<rect x='{x0}' y='{y}' width='{x1 - x0}' height='{h}' fill='{GAP}'/>")
            if iv is None:
                for b, e in r["_calls"]:
                    if e < lo or b > hi:
                        continue
                    a_, b_ = x0 + (max(b, lo) - lo) * k, x0 + (min(e, hi) - lo) * k
                    c = COMPUTE if (b, e) in r["_mat"] else ZERO
                    p.append(f"<rect x='{a_:.2f}' y='{y}' width='{max(b_ - a_, 0.8):.2f}' height='{h}' fill='{c}'>"
                             f"<title>{'matmul' if c == COMPUTE else 'zero'} {e - b} cycles</title></rect>")
                    if c == COMPUTE and b_ - a_ > 70:
                        p.append(f"<text x='{(a_ + b_) / 2:.1f}' y='{y + 15}' text-anchor='middle' fill='#ffffff' "
                                 f"font-size='11'>matmul {e - b:,}</text>")
            else:
                for b, e in iv:
                    if e < lo or b > hi:
                        continue
                    a_, b_ = x0 + (max(b, lo) - lo) * k, x0 + (min(e, hi) - lo) * k
                    p.append(f"<rect x='{a_:.2f}' y='{y}' width='{max(b_ - a_, 0.8):.2f}' height='{h}' fill='{color}'/>")
            y += h + 6
        y += 18
    ps.axis(p, x0, x1, y - 14, 0, cycles / 1e3, unit="thousand NPU cycles from each core's first call")
    ps.legend(p, [("inside matmul microkernel", COMPUTE), ("zeroing C tile", ZERO), ("between calls (waiting)", GAP),
                  ("input stream port running", PORT)], x0, y + 32, x1 - x0)
    p.append("</svg>")
    open(path, "w").write("\n".join(p))


def perfetto(res, path):
    ev = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "NPU cores (1 us on the axis = 1 NPU cycle)"}}]
    for i, (name, r) in enumerate(res.items()):
        ev.append({"ph": "M", "pid": 1, "tid": 2 * i, "name": "thread_name", "args": {"name": f"core {name}"}})
        ev.append({"ph": "M", "pid": 1, "tid": 2 * i + 1, "name": "thread_name", "args": {"name": f"core {name} input port"}})
        for b, e in r["_calls"]:
            nm = "matmul" if (b, e) in r["_mat"] else "zero"
            ev.append({"ph": "X", "pid": 1, "tid": 2 * i, "name": nm, "ts": b, "dur": e - b})
        for a, b in zip(r["_calls"], r["_calls"][1:]):
            if b[0] > a[1]:
                ev.append({"ph": "X", "pid": 1, "tid": 2 * i, "name": "gap", "ts": a[1], "dur": b[0] - a[1]})
        for b, e in r["_port"]:
            ev.append({"ph": "X", "pid": 1, "tid": 2 * i + 1, "name": "port running", "ts": b, "dur": e - b})
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f, separators=(",", ":"))
    return len(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tile", default="64,128,32", help="microkernel M,N,K per call (for FLOP per cycle)")
    ap.add_argument("--zoom-cycles", type=int, default=150000)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    tile = tuple(int(x) for x in a.tile.split(","))
    out = os.path.join(a.dir, "summary")
    os.makedirs(out, exist_ok=True)
    names, cores, vec, first, last = load(os.path.join(a.dir, "trace.json"))
    res = analyze(names, cores, vec, first, last, tile)
    info = {}
    if os.path.exists(os.path.join(a.dir, "result.json")):
        info = json.load(open(os.path.join(a.dir, "result.json")))
    what = a.title or (f"GEMM {info.get('m')}x{info.get('k')}x{info.get('n')}, herd {info.get('herd')}, "
                       f"{info.get('mmul')} microkernel" if info else os.path.basename(a.dir.rstrip("/")))
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
    mean = lambda key: statistics.mean(v[key] for v in clean.values())  # noqa: E731
    overall = dict(cores=len(clean), matmul_pct=mean("matmul_pct"), zero_pct=mean("zero_pct"), gap_pct=mean("gap_pct"),
                   input_port_busy_pct=mean("input_port_busy_pct"), flop_per_cycle_in_kernel=mean("flop_per_cycle_in_kernel"),
                   tile_mnk=tile)
    json.dump({"kernel": what, "run": info, "overall": overall, "cores": clean},
              open(os.path.join(out, "npu_summary.json"), "w"), indent=1)

    head = ["core", "traced cycles", "matmul calls", "in matmul", "zeroing", "between calls", "median call",
            "median gap", "max gap", "input port busy", "FLOP/cycle in kernel"]
    rows = [[name, f"{v['span_cycles']:,}", str(v["matmul_calls"]), f"{v['matmul_pct']:.1f}%", f"{v['zero_pct']:.2f}%",
             f"{v['gap_pct']:.2f}%", f"{v['median_matmul_cycles']:,.0f}", f"{v['median_gap_cycles']:,.0f}",
             f"{v['max_gap_cycles']:,}", f"{v['input_port_busy_pct']:.1f}%", f"{v['flop_per_cycle_in_kernel']:.1f}"]
            for name, v in clean.items()]
    verdict = ("compute-bound: the cores are inside the microkernel almost all the time and wait only a few dozen "
               "cycles between calls" if overall["matmul_pct"] > 90 else
               "data-movement or overhead bound: the cores spend a large share between calls")
    md = [f"# NPU trace summary: {what}", "",
          f"- {overall['cores']} cores traced; timestamps are NPU cycles; the trace buffer fills early, so each core "
          "covers only the start of the launch (its 'traced cycles').",
          f"- mean over cores: {overall['matmul_pct']:.1f}% inside the matmul microkernel, {overall['zero_pct']:.2f}% "
          f"zeroing, {overall['gap_pct']:.2f}% between calls; input port busy {overall['input_port_busy_pct']:.1f}%; "
          f"{overall['flop_per_cycle_in_kernel']:.1f} FLOP/cycle per core inside the kernel "
          f"({tile[0]}x{tile[1]}x{tile[2]} per call).",
          f"- reading: {verdict}.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    open(os.path.join(out, "npu_summary.md"), "w").write("\n".join(md) + "\n")

    svg_cores(res, os.path.join(out, "npu_cores.svg"), f"NPU cores over the traced window: {what}")
    svg_zoom(res, os.path.join(out, "npu_zoom.svg"), a.zoom_cycles,
             f"Zoom: first {a.zoom_cycles:,} cycles of four cores")
    n_ev = perfetto(res, os.path.join(out, "npu_trace.json.gz"))

    css = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_summary.py")).read()
    css = css.split('css = """', 1)[1].split('"""', 1)[0]
    page = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>NPU trace {html.escape(what)}</title><style>{css}</style></head><body><main>",
            f"<header><h1>NPU trace: {html.escape(what)}</h1><div class='meta'>{overall['cores']} cores · "
            f"{overall['matmul_pct']:.1f}% inside the matmul microkernel · {overall['gap_pct']:.2f}% between calls · "
            f"input port busy {overall['input_port_busy_pct']:.1f}% · {overall['flop_per_cycle_in_kernel']:.1f} "
            f"FLOP/cycle per core</div><p class='note'>Reading: {html.escape(verdict)}.</p></header>"]
    for t, f in (("Whole traced window", "npu_cores.svg"), ("Zoom", "npu_zoom.svg")):
        page.append(f"<section><h2>{t}</h2><div class='chart'>{open(os.path.join(out, f)).read()}</div></section>")
    page.append("<section><h2>Per core</h2><div class='frame'><table><thead><tr>" +
                "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>" +
                "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows) +
                "</tbody></table></div></section>")
    page.append("<section><p class='note'>Zoomable: open summary/npu_trace.json.gz in ui.perfetto.dev "
                "(1 us on its axis = 1 NPU cycle).</p></section></main></body></html>")
    open(os.path.join(out, "npu_report.html"), "w").write("\n".join(page))
    print(f"{what}: {overall['matmul_pct']:.1f}% in matmul, {overall['gap_pct']:.2f}% between calls over "
          f"{overall['cores']} cores; perfetto {n_ev} events; wrote {out}/npu_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
