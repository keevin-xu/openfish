"""Load one profiled slorado run (custom-profiler branch; npu-adapting/profiler-plan.md) and put every row in context.

A run folder is what npu/scripts/profile_run.sh writes: trace/ (rocprofv3 CSVs, optionally gzipped), run.json,
stdout.log, power.log, clocks.txt. Standard library only.

    run = proftrace.load(run_dir)
    run.markers   list of Marker: our roctx ranges (CPU side), with parent and context
    run.kernels   list of Gpu: iGPU kernels (incl. device-to-device copies and memsets), each with the context of the
                  marker that was open when it was queued (via its HIP call) and a category
    run.copies    list of Gpu: host <-> iGPU copies
    run.npu       the ph:npu_run markers (the NPU lane)
    run.timers    slorado's stage timers; run.npu_stats the [nn_npu] stats; run.power [(t_ns, W, use%)]

All times are nanoseconds on the trace clock (host monotonic).
"""
import bisect
import collections
import csv
import glob
import gzip
import json
import os
import re

LEVELS = ["call", "part", "layer", "stage", "sub", "op", "npu", "launch", "ph", "setup"]
CONTEXT_KEYS = ["call", "part", "layer", "stage", "sub", "op", "npu", "launch"]


def level(name):
    return name.split(":")[0] if ":" in name else name


class Marker:
    __slots__ = ("i", "tid", "start", "end", "name", "parent", "ctx")

    def __init__(self, i, tid, start, end, name):
        self.i, self.tid, self.start, self.end, self.name = i, tid, start, end, name
        self.parent = None
        self.ctx = {}

    @property
    def dur(self):
        return self.end - self.start


class Gpu:
    __slots__ = ("start", "end", "name", "kind", "category", "ctx", "corr")

    def __init__(self, start, end, name, kind, corr):
        self.start, self.end, self.name, self.kind, self.corr = start, end, name, kind, corr
        self.category = None
        self.ctx = {}

    @property
    def dur(self):
        return self.end - self.start


def kernel_category(name):
    """Coarse group for an iGPU kernel name."""
    n = name.lower()
    if "rocclr_copybuffer" in n:
        return "copy (device)"
    if "rocclr_fillbuffer" in n:
        return "memset"
    if "softmax" in n or "attention" in n or "fmha" in n or "flash" in n or "sdp" in n:
        return "attention"
    if name.startswith("Cijk_") or "gemm" in n:
        return "gemm"
    if "catarray" in n or "cat_" in n:
        return "concat"
    if "copy_kernel" in n or "to_copy" in n or "direct_copy" in n:
        return "cast / copy"
    if "reduce" in n:
        return "reduce"
    if "silu" in n or "rotary" in n or "rmsnorm" in n or "rms_norm" in n:
        return "openfish"
    if "elementwise" in n or "unrolled" in n:
        return "elementwise"
    return "other"


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def _table(trace_dir, part):
    f = glob.glob(os.path.join(trace_dir, "**", f"*{part}.csv*"), recursive=True)
    if not f:
        return []
    with _open(f[0]) as fh:
        return list(csv.DictReader(fh))


def build_tree(markers):
    """Set .parent (innermost earlier range on the same thread that contains it) and .ctx for every marker."""
    by_thread = collections.defaultdict(list)
    for m in markers:
        by_thread[m.tid].append(m)
    for ms in by_thread.values():
        ms.sort(key=lambda m: (m.start, -m.end))
        stack = []
        for m in ms:
            while stack and stack[-1].end < m.end:
                stack.pop()
            m.parent = stack[-1] if stack else None
            stack.append(m)
    for m in sorted(markers, key=lambda m: (m.start, -m.end)):
        ctx = dict(m.parent.ctx) if m.parent else {}
        lv = level(m.name)
        if lv in CONTEXT_KEYS:
            ctx[lv] = m.name
        m.ctx = ctx


class _Locator:
    """Innermost marker containing a time on one thread."""

    def __init__(self, markers):
        self.by_thread = collections.defaultdict(list)
        for m in markers:
            self.by_thread[m.tid].append(m)
        self.starts = {}
        for t, ms in self.by_thread.items():
            ms.sort(key=lambda m: (m.start, -m.end))
            self.starts[t] = [m.start for m in ms]

    def find(self, tid, t):
        ms = self.by_thread.get(tid)
        if not ms:
            return None
        k = bisect.bisect_right(self.starts[tid], t) - 1
        # walk back to the last range that started before t; its ancestors are the only candidates
        m = ms[k] if k >= 0 else None
        while m is not None and m.end < t:
            m = m.parent
        return m


def parse_log(path):
    timers, npu = {}, {}
    if not os.path.exists(path):
        return timers, npu
    for line in open(path, errors="replace"):
        m = re.match(r"\[basecaller_main\]\s+- (\w+): ([0-9.]+) sec", line)
        if m:
            timers.setdefault(m.group(1), float(m.group(2)))
        m = re.match(r"\[nn_npu\] (\w+): (\d+) calls, (\d+) launches, \d+ elements; host in ([0-9.]+) s, "
                     r"kernel ([0-9.]+) s .*host out ([0-9.]+) s", line)
        if m:
            npu[m.group(1)] = dict(calls=int(m.group(2)), launches=int(m.group(3)), t_in=float(m.group(4)),
                                   kernel=float(m.group(5)), t_out=float(m.group(6)))
    return timers, npu


class Run:
    pass


def load(run_dir, gpu=True):
    run = Run()
    run.dir = run_dir
    trace = os.path.join(run_dir, "trace")
    run.info = json.load(open(os.path.join(run_dir, "run.json"))) if os.path.exists(os.path.join(run_dir, "run.json")) else {}
    run.timers, run.npu_stats = parse_log(os.path.join(run_dir, "stdout.log"))

    rows = _table(trace, "marker_api_trace")
    run.markers = [Marker(i, r["Thread_Id"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"])
                   for i, r in enumerate(rows)]
    build_tree(run.markers)
    run.npu = [m for m in run.markers if m.name == "ph:npu_run"]
    run.infer = sorted((m for m in run.markers if m.name == "call:infer"), key=lambda m: m.start)

    run.kernels, run.copies, run.has_hip = [], [], False
    if gpu:
        loc = _Locator(run.markers)
        hip = {r["Correlation_Id"]: r for r in _table(trace, "hip_api_trace")}
        run.has_hip = bool(hip)
        for r in _table(trace, "kernel_trace"):
            g = Gpu(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], "kernel", r["Correlation_Id"])
            g.category = kernel_category(g.name)
            run.kernels.append(g)
        for r in _table(trace, "memory_copy_trace"):
            g = Gpu(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Direction"].replace("MEMORY_COPY_", "").lower(),
                    "copy", r["Correlation_Id"])
            g.category = "copy (host)"
            run.copies.append(g)
        main_tid = collections.Counter(m.tid for m in run.markers).most_common(1)[0][0] if run.markers else None
        for g in run.kernels + run.copies:
            h = hip.get(g.corr)
            if h is not None:  # exact: the marker open when the HIP call queued this work
                m = loc.find(h["Thread_Id"], int(h["Start_Timestamp"]))
                g.ctx = dict(m.ctx) if m else {}
            else:  # no HIP trace: the stage-level range it ran in (stages end with a synchronize)
                m = loc.find(main_tid, (g.start + g.end) // 2)
                g.ctx = {k: v for k, v in (m.ctx.items() if m else []) if k in ("call", "part", "layer", "stage", "sub")}

    run.power = []
    clocks = os.path.join(run_dir, "clocks.txt")
    plog = os.path.join(run_dir, "power.log")
    if os.path.exists(clocks) and os.path.exists(plog):
        c = dict(line.split() for line in open(clocks) if line.strip())
        offset = int(c["realtime_ns"]) - int(c["monotonic_ns"])
        for line in open(plog):
            p = line.split()
            mw = re.search(r"Power \(W\): ([0-9.]+)", line)
            mu = re.search(r"use \(%\): ([0-9]+)", line)
            if p and mw:
                t = int(round(float(p[0]) * 1e9)) - offset
                run.power.append((t, float(mw.group(1)), int(mu.group(1)) if mu else None))
    return run


# ---- interval helpers (lists of (start, end), ns)

def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def total(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    """Both inputs already unions (sorted, disjoint)."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip(iv, lo, hi):
    return [(max(s, lo), min(e, hi)) for s, e in iv if e > lo and s < hi]
