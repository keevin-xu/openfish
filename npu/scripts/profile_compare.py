#!/usr/bin/env python3
"""Compare two profiled slorado runs side by side (custom-profiler branch; npu-adapting/profiler-plan.md, step 5).

usage: profile_compare.py <run A> <run B> [--out file.md]

Each run folder needs summary/summary.json (profile_summary.py writes it; it is run here when missing). Prints a
Markdown table of A, B, B - A and B / A for: wall time, inference, device busy time, every stage, and every op (op
time, NPU run time, launches).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def summary(run_dir):
    path = os.path.join(run_dir, "summary", "summary.json")
    if not os.path.exists(path):
        subprocess.run([sys.executable, os.path.join(HERE, "profile_summary.py"), run_dir], check=True,
                       stdout=subprocess.DEVNULL)
    return json.load(open(path))


def wall_s(w):
    if not w:
        return None
    parts = [float(x) for x in str(w).split(":")]
    s = 0.0
    for x in parts:
        s = s * 60 + x
    return s


def row(label, a, b, unit="s"):
    if a is None and b is None:
        return None
    fa = f"{a:.3f}" if isinstance(a, float) else ("" if a is None else str(a))
    fb = f"{b:.3f}" if isinstance(b, float) else ("" if b is None else str(b))
    d = r = ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = f"{b - a:+.3f}" if isinstance(a, float) or isinstance(b, float) else f"{b - a:+d}"
        r = f"{b / a:.2f}x" if a else ""
    return f"| {label} | {fa} | {fb} | {d} | {r} |"


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        print(__doc__)
        return 2
    A, B = (summary(a) for a in args)
    ra, rb = A["run"], B["run"]
    lines = [f"# Profile comparison: A = {ra['tag']}, B = {rb['tag']}", "",
             f"- A: `{ra['folder']}`, {ra['reads']} reads, NPU ops: {ra['ops'] or '(none)'}, zero-copy: {ra['zerocopy'] or '(off)'}",
             f"- B: `{rb['folder']}`, {rb['reads']} reads, NPU ops: {rb['ops'] or '(none)'}, zero-copy: {rb['zerocopy'] or '(off)'}",
             "", "| | A | B | B - A | B / A |", "|---|---|---|---|---|"]
    da, db = A["devices"], B["devices"]
    rows = [row("wall (s)", wall_s(ra["wall"]), wall_s(rb["wall"])),
            row("inference (s)", da["inference_s"], db["inference_s"]),
            row("NPU busy (s)", da["npu_busy_s"], db["npu_busy_s"]),
            row("iGPU busy (s)", da["igpu_busy_s"], db["igpu_busy_s"]),
            row("neither busy (s)", da["neither_s"], db["neither_s"]),
            row("mean power during inference (W)", da.get("mean_power_w_during_inference"),
                db.get("mean_power_w_during_inference"))]
    lines += [r for r in rows if r]
    lines += ["", "**Stages** (s, summed over layers and batches)", "", "| | A | B | B - A | B / A |", "|---|---|---|---|---|"]
    for n in list(dict.fromkeys(list(A["stages"]) + list(B["stages"]))):
        r = row(n, A["stages"].get(n, {}).get("total_s"), B["stages"].get(n, {}).get("total_s"))
        if r:
            lines.append(r)
    lines += ["", "**Ops** (op time s / NPU run s / NPU launches)", "", "| | A | B | B - A | B / A |", "|---|---|---|---|---|"]
    for n in list(dict.fromkeys(list(A["ops"]) + list(B["ops"]))):
        oa, ob = A["ops"].get(n, {}), B["ops"].get(n, {})
        for label, key in ((n, "total_s"), (f"{n} NPU run", "npu_run_s"), (f"{n} launches", "launches")):
            va, vb = oa.get(key), ob.get(key)
            if key != "total_s" and not va and not vb:
                continue
            r = row(label, va, vb)
            if r:
                lines.append(r)
    text = "\n".join(lines) + "\n"
    print(text)
    if out:
        open(out, "w").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
