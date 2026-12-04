#!/usr/bin/env python3
"""Check a traced slorado run's marker tree (custom-profiler branch).

usage: profiler_tree_check.py <rocprofv3 output dir> <slorado log of the same run>

Rebuilds the nesting of the roctx ranges (per thread, by start/end time; npu/scripts/proftrace.py) and checks:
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
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import proftrace as pt  # noqa: E402

NAMES = {  # marker name -> slorado timer name in the [basecaller_main] report
    "call:infer": "inference", "call:decode": "decode",
    "part:conv_stack": "conv_stack", "part:tx_encoder": "tx_encoder", "part:tx_decoder": "tx_decoder", "part:crf": "crf",
    "stage:self_attn": "self_attn", "stage:norm1": "norm1", "stage:ff": "ff", "stage:norm2": "norm2",
    "sub:wqkv": "mm", "sub:rotary_emb": "rotary_emb", "sub:sdp_attn": "sdp_attn", "sub:out_proj": "out_proj",
}


def allowed(child, parent):
    c, p = pt.level(child), pt.level(parent) if parent else None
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


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    rows = pt._table(sys.argv[1], "marker_api_trace")
    if not rows:
        sys.exit(f"no marker_api_trace.csv[.gz] under {sys.argv[1]}")
    marks = [pt.Marker(i, r["Thread_Id"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"])
             for i, r in enumerate(rows)]
    pt.build_tree(marks)
    timers, npu = pt.parse_log(sys.argv[2])
    ok = True

    tot = collections.defaultdict(lambda: [0, 0])
    for m in marks:
        key = "layer:*" if m.name.startswith("layer:") else m.name
        tot[key][0] += 1
        tot[key][1] += m.dur
    print(f"{len(marks)} marker ranges, {len(set(m.tid for m in marks))} thread(s)")
    order = pt.LEVELS
    for k in sorted(tot, key=lambda k: (order.index(pt.level(k)) if pt.level(k) in order else 99, k)):
        print(f"  {k:22s} {tot[k][0]:7d} ranges  {tot[k][1] / 1e9:9.3f} s")

    # 1. nesting
    bad = collections.Counter()
    for m in marks:
        p = m.parent.name if m.parent else None
        if not allowed(m.name, p):
            bad[(m.name, p)] += 1
    print()
    if bad:
        ok = False
        print("NESTING: FAIL")
        for (c, p), k in bad.most_common(15):
            print(f"  {k:6d}x {c} under {p}")
    else:
        print("NESTING: ok (every range under an allowed parent)")

    # 2. per-op NPU launches and run time vs [nn_npu]
    launches, runt = collections.Counter(), collections.Counter()
    for m in marks:
        op = (m.ctx.get("npu") or "npu:?")[4:]
        if m.name == "launch":
            launches[op] += 1
        elif m.name == "ph:npu_run":
            runt[op] += m.dur
    print()
    print(f"  {'op':14s} {'launches':>17s}   {'NPU run s (marker / nn_npu kernel)':>36s}")
    for op in sorted(set(npu) | set(launches)):
        st = npu.get(op, {})
        la, lb = launches.get(op, 0), st.get("launches", -1)
        ra, rb = runt.get(op, 0) / 1e9, st.get("kernel", float("nan"))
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
    for m in marks:
        if m.name.startswith("ph:") and m.parent is not None and m.parent.name == "launch":
            ph[m.name] += m.dur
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
