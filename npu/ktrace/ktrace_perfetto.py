#!/usr/bin/env python3
"""Perfetto timeline for a ktrace run folder (npu/ktrace/README.md). Kernel-neutral: it reads only each region
folder's result.json (kernel, op, shape, which region was marked) and trace.json[.gz] (mlir-aie's parsed trace), so
it works for any microkernel traced by ktrace.

  python3 ktrace/ktrace_perfetto.py <run dir> [--window 200000] [--cores 4] [--bin 64]

Writes <run dir>/perfetto.json (Chrome JSON trace format; open at https://ui.perfetto.dev, "Open trace file").
Layout: one process (group) per region build, in order NONE, then the marked regions; per traced core one lane with
the marked spans named after the region (e.g. "OUT_CONVERT"), and for the first core of each build also:
  - "vector unit busy %": share of cycles with a vector instruction active, per --bin cycles (counter)
  - "lock requests": one tick per lock acquire request (the core asking for its next input / output buffer)
  - "input port": spans while the core's input stream port is running (data arriving from the memory tile)
Time axis: 1 us in Perfetto = 1 NPU clock cycle. Each build is a separate launch of the same kernel on the same data,
so every build starts at 0 at its first marked span (NONE: first lock request); builds line up in steady state but
are not the same moment in time. Only --window cycles per core are kept (the pattern repeats every output tile).
Standard library only.
"""
import argparse
import array
import collections
import gzip
import json
import sys
from pathlib import Path

ORDER = ["NONE", "MATMUL", "MM_KLOOP", "OUT_CONVERT", "ZERO", "CALL"]


def open_trace(d):
    for name in ("trace.json.gz", "trace.json"):
        p = d / name
        if p.exists():
            return gzip.open(p, "rt") if name.endswith(".gz") else open(p)
    return None


def load(f):
    """pid -> {(name, ph): array of ts}; pid -> core name. INSTR_VECTOR etc. parsed without json for speed."""
    names = {}
    ev = collections.defaultdict(lambda: collections.defaultdict(lambda: array.array("q")))
    for line in f:
        line = line.strip().lstrip("[").rstrip(",").rstrip("]")
        if not line:
            continue
        if '"ph": "M"' in line:
            e = json.loads(line)
            if e.get("name") == "process_name":
                names[e["pid"]] = e["args"]["name"].replace("core_trace for ", "")
            continue
        try:
            name = line.split('"name": "', 1)[1].split('"', 1)[0]
            ts = int(line.split('"ts": ', 1)[1].split(",", 1)[0])
            ph = line.split('"ph": "', 1)[1].split('"', 1)[0]
            pid = int(line.split('"pid": ', 1)[1].split(",", 1)[0])
        except (IndexError, ValueError):
            continue
        ev[pid][(name, ph)].append(ts)
    return names, ev


def spans_from(b0, b1):
    out, i, j = [], 0, 0
    while i < len(b0):
        while j < len(b1) and b1[j] <= b0[i]:
            j += 1
        if j == len(b1):
            break
        while i + 1 < len(b0) and b0[i + 1] < b1[j]:
            i += 1
        out.append((b0[i], b1[j]))
        i += 1
        j += 1
    return out


def build_events(run, window, ncores, binw):
    regions = {}
    for f in run.glob("*/result.json"):
        r = json.loads(f.read_text())
        regions[r["region"]] = (f.parent, r)
    order = [k for k in ORDER if k in regions] + sorted(k for k in regions if k not in ORDER)
    out = []
    meta = {}
    for gi, reg in enumerate(order):
        d, r = regions[reg]
        kernel = r.get("kernel") or ("gemm_bfp16w" if "gemm_bfp16w" in r.get("manifest", "") else "?")
        shape = "x".join(str(r[k]) for k in ("m", "k", "n") if k in r)
        title = f"{reg} build — {kernel}, {r.get('op', '?')} {shape}" + ("" if reg != "NONE" else " (no markers)")
        meta[reg] = dict(kernel=kernel, op=r.get("op"), shape=shape)
        pid = gi + 1
        out.append({"ph": "M", "pid": pid, "name": "process_name", "args": {"name": title}})
        out.append({"ph": "M", "pid": pid, "name": "process_sort_index", "args": {"sort_index": gi}})
        f = open_trace(d)
        if f is None:
            print(f"{reg}: no trace.json(.gz) in {d}", file=sys.stderr)
            continue
        with f:
            names, ev = load(f)
        cores = sorted(names, key=lambda p: names[p])[:ncores]
        tid = 0
        for ci, cp in enumerate(cores):
            c = ev[cp]
            sp = spans_from(sorted(c.get(("INSTR_EVENT_0", "B"), [])), sorted(c.get(("INSTR_EVENT_1", "B"), [])))
            locks = sorted(c.get(("INSTR_LOCK_ACQUIRE_REQ", "B"), []))
            t0 = sp[0][0] if sp else (locks[0] if locks else 0)
            t1 = t0 + window
            lane = f"core {names[cp]}" + (f": {reg} spans" if sp else ": (no marked region)")
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": lane}})
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}})
            for b, e in sp:
                if b >= t1:
                    break
                out.append({"ph": "X", "pid": pid, "tid": tid, "name": reg, "ts": b - t0, "dur": max(e - b, 1),
                            "args": {"cycles": e - b}})
            tid += 1
            if ci:
                continue
            # context lanes for the first core of the build
            vb = sorted(c.get(("INSTR_VECTOR", "B"), []))
            ve = sorted(c.get(("INSTR_VECTOR", "E"), []))
            busy = [0] * (window // binw + 1)
            for b, e in zip(vb, ve):
                if e <= t0 or b >= t1:
                    continue
                b, e = max(b, t0) - t0, min(e, t1) - t0
                while b < e:
                    k = b // binw
                    step = min(e, (k + 1) * binw) - b
                    busy[k] += step
                    b += step
            name = f"core {names[cp]}: vector unit busy % (per {binw} cycles)"
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": name}})
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}})
            last = None
            for k, v in enumerate(busy):
                val = round(100 * v / binw, 1)
                if val != last:
                    out.append({"ph": "C", "pid": pid, "tid": tid, "name": f"core {names[cp]} vector unit busy",
                                "ts": k * binw, "args": {"%": val}})
                    last = val
            tid += 1
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name",
                        "args": {"name": f"core {names[cp]}: lock requests"}})
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}})
            for t in locks:
                if t0 <= t < t1:
                    out.append({"ph": "i", "s": "t", "pid": pid, "tid": tid, "name": "lock request", "ts": t - t0})
            tid += 1
            pb = sorted(c.get(("PORT_RUNNING_0", "B"), []))
            pe = sorted(c.get(("PORT_RUNNING_0", "E"), []))
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name",
                        "args": {"name": f"core {names[cp]}: input port running"}})
            out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": tid}})
            for b, e in zip(pb, pe):
                if e <= t0 or b >= t1:
                    continue
                out.append({"ph": "X", "pid": pid, "tid": tid, "name": "input port", "ts": max(b, t0) - t0,
                            "dur": max(min(e, t1) - max(b, t0), 1)})
            tid += 1
    return out, meta


def write(run, window=200000, ncores=4, binw=64):
    run = Path(run).expanduser()
    ev, meta = build_events(run, window, ncores, binw)
    p = run / "perfetto.json"
    with open(p, "w") as f:
        json.dump({"traceEvents": ev, "displayTimeUnit": "ns",
                   "otherData": {"source": "npu/ktrace/ktrace_perfetto.py", "time axis": "1 us = 1 NPU cycle",
                                 "window cycles per build": window, "cores per build": ncores, "runs": meta}},
                  f, separators=(",", ":"))
    print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB, {len(ev)} events)")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--window", type=int, default=200000, help="cycles kept per build [200000]")
    ap.add_argument("--cores", type=int, default=4, help="core lanes per build [4]")
    ap.add_argument("--bin", type=int, default=64, help="cycles per vector-activity point [64]")
    a = ap.parse_args()
    write(a.run, a.window, a.cores, a.bin)


if __name__ == "__main__":
    main()
