#!/usr/bin/env python3
"""Check a profiler smoke-test folder (custom-profiler branch).

usage: profiler_smoke_check.py <smoke dir>

<smoke dir>/roctx/   rocprofv3 CSV output of roctx_smoke, plus roctx_smoke.out (its stdout)
<smoke dir>/slorado/ rocprofv3 CSV output of the 3-read slorado run

Prints the CSV files and their columns, then checks:
  roctx:   ranges present and nested; host_sleep_20ms ~20 ms; kernel inside igpu_kernel_sync; copy inside
           igpu_copy_sync; which host clock the trace uses.
  slorado: row counts per trace (kernels, copies, markers), first/last timestamps.
Exit code 0 when every roctx check passes.
"""
import csv
import glob
import os
import sys


def tables(d):
    out = {}
    for path in sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True)):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        out[os.path.basename(path)] = (path, rows)
    return out


def col(row, *keys):
    for k in row:
        for want in keys:
            if k.lower() == want.lower():
                return k
    return None


def intervals(rows, name_keys):
    if not rows:
        return []
    r0 = rows[0]
    s, e = col(r0, "Start_Timestamp"), col(r0, "End_Timestamp")
    n = col(r0, *name_keys)
    return [(int(r[s]), int(r[e]), r[n] if n else "?") for r in rows]


def find(tabs, part):
    for name, (path, rows) in tabs.items():
        if part in name:
            return rows
    return []


def describe(tabs):
    for name, (path, rows) in tabs.items():
        cols = list(rows[0].keys()) if rows else []
        print(f"  {name}: {len(rows)} rows; columns: {', '.join(cols)}")


def check_roctx(d):
    ok = True
    tabs = tables(d)
    print(f"roctx smoke: {d}")
    describe(tabs)
    markers = intervals(find(tabs, "marker_api_trace"), ["Message", "Function"])
    kernels = intervals(find(tabs, "kernel_trace"), ["Kernel_Name"])
    copies = intervals(find(tabs, "memory_copy_trace"), ["Direction", "Operation"])
    byname = {m[2]: m for m in markers}
    for want in ["outer", "host_sleep_20ms", "igpu_kernel_sync", "igpu_copy_sync"]:
        if want not in byname:
            print(f"  FAIL marker range '{want}' missing (have: {sorted(byname)})")
            ok = False
    if not ok:
        return False

    o = byname["outer"]
    for k in ["host_sleep_20ms", "igpu_kernel_sync", "igpu_copy_sync"]:
        m = byname[k]
        inside = o[0] <= m[0] and m[1] <= o[1]
        print(f"  {'ok  ' if inside else 'FAIL'} {k} nested in outer")
        ok &= inside

    sl = byname["host_sleep_20ms"]
    dur = (sl[1] - sl[0]) / 1e6
    good = 19.5 <= dur <= 25.0
    print(f"  {'ok  ' if good else 'FAIL'} host_sleep_20ms = {dur:.3f} ms")
    ok &= good

    kr = byname["igpu_kernel_sync"]
    spins = [k for k in kernels if "spin" in k[2]]
    if not spins:
        print(f"  FAIL no 'spin' kernel row (kernels: {[k[2][:40] for k in kernels]})")
        ok = False
    else:
        k = spins[0]
        inside = kr[0] <= k[0] and k[1] <= kr[1]
        print(f"  {'ok  ' if inside else 'FAIL'} spin kernel {(k[1]-k[0])/1e6:.3f} ms inside igpu_kernel_sync "
              f"{(kr[1]-kr[0])/1e6:.3f} ms (starts {(k[0]-kr[0])/1e3:.1f} us after, ends {(kr[1]-k[1])/1e3:.1f} us before)")
        ok &= inside

    # device-to-device copies on one iGPU run as a blit kernel (__amd_rocclr_copyBuffer), so they are in the kernel
    # trace; the memory-copy trace only has host<->device copies
    cr = byname["igpu_copy_sync"]
    copies = copies + [k for k in kernels if "copyBuffer" in k[2]]
    inside_copies = [c for c in copies if cr[0] <= c[0] and c[1] <= cr[1]]
    if not inside_copies:
        print(f"  FAIL no copy row inside igpu_copy_sync ({len(copies)} copy rows: "
              f"{[(c[2], (c[1]-c[0])/1e6) for c in copies]})")
        ok = False
    else:
        c = inside_copies[0]
        gbs = 64 * 2**20 / ((c[1] - c[0]) / 1e9) / 1e9
        print(f"  ok   copy '{c[2]}' {(c[1]-c[0])/1e6:.3f} ms ({gbs:.0f} GB/s) inside igpu_copy_sync "
              f"{(cr[1]-cr[0])/1e6:.3f} ms")

    out = os.path.join(d, "roctx_smoke.out")
    if os.path.exists(out):
        clocks = {}
        for line in open(out):
            p = line.split()
            if len(p) == 4 and p[0] == "clock":
                clocks[p[1]] = (int(p[2]), int(p[3]))
        best = None
        for name, (c0, c1) in clocks.items():
            off = abs(sl[0] - c0) / 1e6
            print(f"  clock {name}: trace start - host start = {(sl[0]-c0)/1e6:+.3f} ms")
            if best is None or off < best[1]:
                best = (name, off)
        if best:
            print(f"  trace clock looks like CLOCK_{best[0].upper()} (off by {best[1]:.3f} ms)")
    return ok


def check_slorado(d):
    tabs = tables(d)
    print(f"slorado 3-read trace: {d}")
    describe(tabs)
    for part in ["kernel_trace", "memory_copy_trace", "marker_api_trace"]:
        iv = intervals(find(tabs, part), ["Kernel_Name", "Direction", "Message", "Function"])
        if iv:
            span = (max(e for _, e, _ in iv) - min(s for s, _, _ in iv)) / 1e9
            busy = sum(e - s for s, e, _ in iv) / 1e9
            print(f"  {part}: {len(iv)} intervals over {span:.2f} s, summed duration {busy:.2f} s")
        else:
            print(f"  {part}: none")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = sys.argv[1]
    ok = check_roctx(os.path.join(d, "roctx"))
    print()
    if os.path.isdir(os.path.join(d, "slorado")):
        check_slorado(os.path.join(d, "slorado"))
    print()
    print("ROCTX CHECKS PASS" if ok else "ROCTX CHECKS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
