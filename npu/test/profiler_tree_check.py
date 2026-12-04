#!/usr/bin/env python3
"""Check a traced slorado run's marker tree (custom-profiler branch, step 2).

usage: profiler_tree_check.py <rocprofv3 output dir> <slorado log of the same run>

Rebuilds the nesting of the roctx ranges (per thread, by start/end time) and checks:
  1. nesting: every range sits under the level it belongs to
       call:infer > part:* > layer:* > stage:* > sub:* (attention) > op:* > npu:* > launch > ph:*
     (op:* may nest in op:* (residual inside rmsnorm / rms_qkv_rope) and sit directly under a stage or part;
      ph:* may sit under a launch, under npu:* (the final iGPU wait) or under another ph:* (wait inside guard);
      setup:* may sit anywhere under npu:*)
  2. NPU launches and NPU run time per op match the [nn_npu] stats of the same run
  3. stage ranges match slorado's own stage timers ([basecaller_main] lines)
Prints counts and totals per range name. Exit 0 when all three checks pass.
"""
import collections
import csv
import glob
import gzip
import re
import sys

NAMES = {  # marker name -> slorado timer name in the [basecaller_main] report
    "call:infer": "inference", "call:decode": "decode",
    "part:conv_stack": "conv_stack", "part:tx_encoder": "tx_encoder", "part:tx_decoder": "tx_decoder", "part:crf": "crf",
    "stage:self_attn": "self_attn", "stage:norm1": "norm1", "stage:ff": "ff", "stage:norm2": "norm2",
    "sub:wqkv": "mm", "sub:rotary_emb": "rotary_emb", "sub:sdp_attn": "sdp_attn", "sub:out_proj": "out_proj",
}


def level(name):
    return name.split(":")[0] if ":" in name else name


def allowed(child, parent):
    c, p = level(child), level(parent) if parent else None
    if c == "call":
        return p is None
    if c == "part":
        return parent == "call:infer"
    if c == "layer":
        return parent == "part:tx_encoder"
    if c == "stage":
        return p == "layer"
    if c == "sub":
        return parent == "stage:self_attn"
    if c == "op":
        return p in ("part", "stage", "sub", "op")
    if c == "npu":
        return p == "op"
    if c == "launch":
        return p == "npu"
    if c == "ph":
        return p in ("launch", "npu", "ph")
    if c == "setup":
        return p in ("npu", "launch", "ph", "op")
    return False


def load_markers(d):
    f = glob.glob(f"{d}/**/*marker_api_trace.csv*", recursive=True)
    if not f:
        sys.exit(f"no marker_api_trace.csv[.gz] under {d}")
    rows = list(csv.DictReader(gzip.open(f[0], "rt") if f[0].endswith(".gz") else open(f[0])))
    return [(r["Thread_Id"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"]) for r in rows]


def build_tree(marks):
    """Parent index per range: innermost earlier range on the same thread that contains it."""
    parent = [None] * len(marks)
    by_thread = collections.defaultdict(list)
    for i, (t, s, e, n) in enumerate(marks):
        by_thread[t].append(i)
    for idx in by_thread.values():
        idx.sort(key=lambda i: (marks[i][1], -marks[i][2]))
        stack = []
        for i in idx:
            s, e = marks[i][1], marks[i][2]
            while stack and marks[stack[-1]][2] < e:
                stack.pop()
            parent[i] = stack[-1] if stack else None
            stack.append(i)
    return parent


def parse_log(path):
    timers, npu = {}, {}
    for line in open(path, errors="replace"):
        m = re.match(r"\[basecaller_main\]\s+- (\w+): ([0-9.]+) sec", line)
        if m:
            timers.setdefault(m.group(1), float(m.group(2)))
        m = re.match(r"\[nn_npu\] (\w+): (\d+) calls, (\d+) launches, \d+ elements; host in ([0-9.]+) s, kernel ([0-9.]+) s", line)
        if m:
            npu[m.group(1)] = dict(calls=int(m.group(2)), launches=int(m.group(3)), t_in=float(m.group(4)),
                                   kernel=float(m.group(5)))
    return timers, npu


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    marks = load_markers(sys.argv[1])
    timers, npu = parse_log(sys.argv[2])
    parent = build_tree(marks)
    ok = True

    # totals per name (layers folded into one row)
    tot = collections.defaultdict(lambda: [0, 0])
    for t, s, e, n in marks:
        key = "layer:*" if n.startswith("layer:") else n
        tot[key][0] += 1
        tot[key][1] += e - s
    print(f"{len(marks)} marker ranges, {len(set(m[0] for m in marks))} thread(s)")
    order = ["call", "part", "layer", "stage", "sub", "op", "npu", "launch", "ph", "setup"]
    for k in sorted(tot, key=lambda k: (order.index(level(k)) if level(k) in order else 99, k)):
        print(f"  {k:22s} {tot[k][0]:7d} ranges  {tot[k][1] / 1e9:9.3f} s")

    # 1. nesting
    bad = collections.Counter()
    for i, (t, s, e, n) in enumerate(marks):
        p = marks[parent[i]][3] if parent[i] is not None else None
        if not allowed(n, p):
            bad[(n, p)] += 1
    print()
    if bad:
        ok = False
        print("NESTING: FAIL")
        for (c, p), k in bad.most_common(15):
            print(f"  {k:6d}x {c} under {p}")
    else:
        print("NESTING: ok (every range under an allowed parent)")

    # 2. per-op NPU launches and run time vs [nn_npu]
    launches, run = collections.Counter(), collections.Counter()
    for i, (t, s, e, n) in enumerate(marks):
        if n == "launch":
            launches[marks[parent[i]][3][4:]] += 1
        elif n == "ph:npu_run":
            j = parent[i]
            while j is not None and not marks[j][3].startswith("npu:"):
                j = parent[j]
            if j is not None:
                run[marks[j][3][4:]] += e - s
    print()
    print(f"  {'op':14s} {'launches':>17s}   {'NPU run s (marker / nn_npu kernel)':>36s}")
    for op in sorted(set(npu) | set(launches)):
        st = npu.get(op, {})
        la, lb = launches.get(op, 0), st.get("launches", -1)
        ra, rb = run.get(op, 0) / 1e9, st.get("kernel", float("nan"))
        good = la == lb and abs(ra - rb) <= max(0.02 * rb, 0.02)
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {op:12s} {la:7d} / {lb:<7d}   {ra:9.3f} / {rb:<9.3f}")

    # 3. stage ranges vs slorado's timers
    print()
    print(f"  {'marker':18s} {'marker s':>10s} {'timer s':>10s}")
    for name, tname in NAMES.items():
        if tname not in timers or name not in tot:
            continue
        a, b = tot[name][1] / 1e9, timers[tname]
        good = abs(a - b) <= max(0.01 * b, 0.01)
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name:18s} {a:10.3f} {b:10.3f}")

    # phase breakdown of all NPU launches (where each launch's time goes)
    ph = collections.Counter()
    for i, (t, s, e, n) in enumerate(marks):
        if n.startswith("ph:") and parent[i] is not None and marks[parent[i]][3] == "launch":
            ph[n] += e - s
    lt = tot["launch"][1] if "launch" in tot else 0
    if lt:
        print()
        print(f"  phases directly under 'launch' (share of {lt / 1e9:.3f} s launch time):")
        for n, v in ph.most_common():
            print(f"    {n:16s} {v / 1e9:9.3f} s  {100 * v / lt:5.1f}%")
        rest = lt - sum(ph.values())
        print(f"    {'(unmarked)':16s} {rest / 1e9:9.3f} s  {100 * rest / lt:5.1f}%")

    print()
    print("TREE CHECK PASS" if ok else "TREE CHECK FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
