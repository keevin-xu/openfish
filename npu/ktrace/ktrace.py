#!/usr/bin/env python3
"""Microkernel profiler (npu/ktrace/README.md): where an NPU core's cycles go inside the bfp16w GEMM microkernel.

For one SUP op, builds kernels/gemm_bfp16w with the default's settings (M and tiles from the op's manifest in
artifacts/gemm_bfp16w_tuned, i.e. configs/default.env) at herd 4x4 (tracing cannot use all 8 columns), with one
marked region (-DOPENFISH_KTRACE=KT_<REGION>), runs one traced launch on random data, checks the output against
A @ dequant(B) (the example's gate), parses the trace and measures, per core: the region's share of cycles, calls,
median cycles per call, vector-unit activity inside it, lock requests and input-port activity. --region all runs
NONE (no markers) + every region and writes one combined table. The NONE build also gets the microkernel's
disassembly (instruction mix of the matmul function).

usage (zhang-ryzen2, after `source ~/npu-env.sh`, NPU idle, under the NPU lock):
  flock -x -w 1800 $NPU_LOCK python3 ktrace/ktrace.py --op fc1 [--region all|MATMUL|MM_KLOOP|OUT_CONVERT|ZERO|NONE]
        [--trace-size 16777216] [--out ~/custom-profiling-logs/ktrace]
  python3 ktrace/ktrace.py --report <run dir>      (re-summarize from saved results)
  python3 ktrace/ktrace.py --perfetto <run dir>    (rewrite the Perfetto timeline; also written after every run)
Exit code 0 only if every launch's output passed.
"""
import argparse
import array
import collections
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

NPU = Path(__file__).resolve().parent.parent
KDIR = NPU / "kernels" / "gemm_bfp16w"
OPS = {"fc1": (512, 4096), "fc2": (2048, 512), "wqkv": (512, 1536), "out_proj": (512, 512), "upsample": (512, 1024)}
REGIONS = ["MATMUL", "MM_KLOOP", "OUT_CONVERT", "ZERO"]
HERD = (4, 4)


def manifest(op):
    K, N = OPS[op]
    art = Path(os.environ.get("OPENFISH_NPU_ARTIFACTS", NPU / "artifacts"))
    p = art / "gemm_bfp16w_tuned" / f"gemm_k{K}_n{N}.json"
    m = json.loads(p.read_text())
    m["_path"] = str(p)
    return m


# ------------------------------------------------------------------------------------------------- one traced run

def run_one(op, region, d, trace_size):
    import numpy as np
    from ml_dtypes import bfloat16

    sys.path.insert(0, str(KDIR))
    import matmul_bf16_x_bfp16 as mm
    from air.backend.xrt_runner import XRTRunner

    man = manifest(op)
    M, K, N = man["m"], man["k"], man["n"]
    tm, tn, tk1, tk2 = man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]
    build = d / "build"
    build.mkdir(parents=True, exist_ok=True)
    # the Makefile's compile command, plus the region define
    cmd = subprocess.run(["make", "-s", "-n", "-C", str(KDIR), "compile-kernel", f"BUILD_DIR={build}", f"TILE_M={tm}",
                          f"TILE_N={tn}", f"TILE_K_L1={tk1}"], check=True, capture_output=True, text=True).stdout
    cmd = cmd.replace("\\\n", " ")  # make -n prints backslash-newline continuations
    cmd = "\n".join(l for l in cmd.splitlines() if "clang++" in l)
    assert cmd.count("clang++") == 1, cmd
    if region != "NONE":
        cmd = cmd.replace("clang++", f"clang++ -DOPENFISH_KTRACE=KT_{region}", 1)
    subprocess.run(["mkdir", "-p", str(build)], check=True)
    subprocess.run(cmd, shell=True, check=True, cwd=KDIR, executable="/bin/bash")
    obj = build / "mm_bf16_x_bfp16.o"

    os.chdir(build)
    module = mm.build_module(M, K, N, tm, tk2, tk1, tn, HERD[0], HERD[1])
    rng = np.random.default_rng(0)
    a_bf = rng.standard_normal((M, K)).astype(np.float32).astype(bfloat16)
    b_bf = (0.05 * rng.standard_normal((K, N))).astype(np.float32).astype(bfloat16)
    packed = mm.pack_b_bfp16ebs8(b_bf, tn, tk1)
    rec = packed.reshape(N // tn, K // tk1, tn // 8, tk1 // 8, 8, 9)
    e = rec[..., 0].astype(np.int32)
    q = rec[..., 1:].view(np.int8).astype(np.float32)
    bq = np.transpose(q * np.ldexp(1.0, e - 127)[..., None] / 64.0, (1, 3, 5, 0, 2, 4)).reshape(K, N)
    ref = (a_bf.astype(np.float32) @ bq).astype(bfloat16)
    runner = XRTRunner(verbose=False, omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2], stack_size=2048,
                       output_format="elf", instance_name="matmul_bf16_x_bfp16", target_device="npu2",
                       trace_size=trace_size, trace_offset=ref.nbytes, trace_file=str(d / "trace.txt"))
    t0 = time.time()
    rc = runner.run_test(module, inputs=[a_bf, packed], expected_outputs=[ref], rtol=0.1, atol=0.05,
                         max_mismatch_percentage=0.05, min_correlation=0.999)
    res = dict(kernel="gemm_bfp16w", op=op, region=region, m=M, k=K, n=N, tile_m=tm, tile_n=tn, tile_k_l1=tk1, tile_k_l2=tk2,
               herd=f"{HERD[0]}x{HERD[1]}", manifest=man["_path"], manifest_sha256=man.get("sha256"),
               trace_size=trace_size, output_check="pass" if rc == 0 else "FAIL", compile_and_run_s=round(time.time() - t0, 1),
               when=datetime.datetime.now().isoformat(timespec="seconds"))
    mlir = next(iter(build.rglob("input_with_addresses.mlir")), None)
    p = subprocess.run([sys.executable, "-m", "aie.utils.trace.parse", "--input", str(d / "trace.txt"), "--mlir", str(mlir),
                        "--output", str(d / "trace.json")], capture_output=True, text=True)
    res["parse_exit"] = p.returncode
    if p.returncode:
        res["parse_error"] = p.stderr[-2000:]
    else:
        res["cores"] = analyze(d / "trace.json", man)
    if region == "NONE":
        res["disasm"] = disasm(obj, d)
    (d / "result.json").write_text(json.dumps(res, indent=1))
    return res


def disasm(obj, d):
    """Instruction mix of the microkernel functions (Peano llvm-objdump); the listing goes to disasm.txt."""
    od = Path(os.environ["PEANO_INSTALL_DIR"]) / "bin" / "llvm-objdump"
    txt = subprocess.run([str(od), "-d", "--no-show-raw-insn", str(obj)], capture_output=True, text=True).stdout
    (d / "disasm.txt").write_text(txt)
    return disasm_counts(txt)


def disasm_counts(txt):
    funcs, cur = collections.defaultdict(list), None
    for line in txt.splitlines():
        if line.startswith("Disassembly of section"):
            cur = None
        m = re.match(r"^[0-9a-f]+ <(.+)>:", line)
        if m:
            if not m.group(1).startswith("."):  # .LBB / .L_LEnd labels are blocks inside the current function
                cur = m.group(1)
            continue
        if cur and re.match(r"^\s+[0-9a-f]+:", line):
            body = line.split(":", 1)[1].strip()
            funcs[cur].append(body)
    out = {}
    for f, ins in funcs.items():
        mn = collections.Counter()
        for i in ins:
            for part in re.split(r";|\|\|", i):  # VLIW bundles: several slots per line
                w = part.strip().split()
                if w and not w[0].startswith("nop"):
                    mn[w[0]] += 1
        out[f] = dict(bundles=len(ins), mnemonics=dict(mn.most_common(40)))
    return out


# ------------------------------------------------------------------------------------------------- trace analysis

def analyze(path, man):
    """Per core: marked spans (event0 -> next event1), vector-active cycles inside them, lock/port activity."""
    names = {}
    ev = collections.defaultdict(lambda: collections.defaultdict(lambda: array.array("q")))
    with open(path) as f:
        for line in f:
            line = line.strip().lstrip("[").rstrip(",").rstrip("]")
            if not line:
                continue
            if '"ph": "M"' in line:
                e = json.loads(line)
                if e.get("name") == "process_name":
                    names[e["pid"]] = e["args"]["name"].replace("core_trace for ", "")
                continue
            # {"name": X, "ts": T, "ph": P, "pid": I, ...}
            try:
                name = line.split('"name": "', 1)[1].split('"', 1)[0]
                ts = int(line.split('"ts": ', 1)[1].split(",", 1)[0])
                ph = line.split('"ph": "', 1)[1].split('"', 1)[0]
                pid = int(line.split('"pid": ', 1)[1].split(",", 1)[0])
            except (IndexError, ValueError):
                continue
            ev[pid][(name, ph)].append(ts)
    tm, tn, tk1 = man["tile_m"], man["tile_n"], man["tile_k_l1"]
    cores = {}
    for pid, c in ev.items():
        b0 = sorted(c.get(("INSTR_EVENT_0", "B"), []))
        b1 = sorted(c.get(("INSTR_EVENT_1", "B"), []))
        spans = alternate(b0, b1)
        vec = list(zip(sorted(c.get(("INSTR_VECTOR", "B"), [])), sorted(c.get(("INSTR_VECTOR", "E"), []))))
        locks = sorted(c.get(("INSTR_LOCK_ACQUIRE_REQ", "B"), []))
        port = list(zip(sorted(c.get(("PORT_RUNNING_0", "B"), [])), sorted(c.get(("PORT_RUNNING_0", "E"), []))))
        allts = [a for v in c.values() for a in (v[0], v[-1]) if len(v)]
        lo_all, hi_all = (min(allts), max(allts)) if allts else (0, 0)
        if spans:
            lo, hi = spans[0][0], spans[-1][1]
        else:  # NONE build: steady-state window = between the first and last lock request
            lo, hi = (locks[0], locks[-1]) if len(locks) > 1 else (lo_all, hi_all)
        win = max(hi - lo, 1)
        r = dict(window_cycles=win, traced_cycles=hi_all - lo_all, vector_active_pct=100 * overlap(vec, [(lo, hi)]) / win,
                 lock_requests_per_100k=1e5 * sum(1 for t in locks if lo <= t <= hi) / win,
                 input_port_busy_pct=100 * overlap(port, [(lo, hi)]) / win)
        if spans:
            durs = [e - b for b, e in spans]
            t_in = sum(durs)
            gaps = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
            r.update(spans=len(spans), region_pct=100 * t_in / win, median_cycles=statistics.median(durs),
                     p10_cycles=pct(durs, 10), p90_cycles=pct(durs, 90), median_gap_cycles=statistics.median(gaps) if gaps else 0,
                     vector_active_in_region_pct=100 * overlap(vec, spans) / t_in,
                     vector_bursts_in_region=count_in(sorted(b for b, _ in vec), spans) / len(spans),
                     mac_instr_per_matmul_call=tm * tn * tk1 // 512, mac_instr_per_kloop=4 * (tk1 // 8))
        cores[names.get(pid, str(pid))] = r
    return cores


def alternate(b0, b1):
    """Spans from strictly alternating event0 / event1 timestamps."""
    out, i, j = [], 0, 0
    while i < len(b0):
        while j < len(b1) and b1[j] <= b0[i]:
            j += 1
        if j == len(b1):
            break
        # skip event0s that occur before this event1 (a lost end); use the last begin before it
        while i + 1 < len(b0) and b0[i + 1] < b1[j]:
            i += 1
        out.append((b0[i], b1[j]))
        i += 1
        j += 1
    return out


def overlap(intervals, spans):
    """Total length of the intersection of two sorted lists of intervals."""
    tot, j = 0, 0
    for b, e in spans:
        while j < len(intervals) and intervals[j][1] <= b:
            j += 1
        k = j
        while k < len(intervals) and intervals[k][0] < e:
            tot += max(0, min(e, intervals[k][1]) - max(b, intervals[k][0]))
            k += 1
    return tot


def count_in(points, spans):
    import bisect
    return sum(bisect.bisect_left(points, e) - bisect.bisect_left(points, b) for b, e in spans)


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * p / 100))]


# ------------------------------------------------------------------------------------------------- report

def mean(rs, key):
    v = [r[key] for r in rs if key in r]
    return sum(v) / len(v) if v else float("nan")


def report(run):
    res = {}
    for f in sorted(run.glob("*/result.json")):
        r = json.loads(f.read_text())
        res[r["region"]] = r
    any_r = next(iter(res.values()))
    tm, tn, tk1 = any_r["tile_m"], any_r["tile_n"], any_r["tile_k_l1"]
    L = [f"# ktrace: gemm_bfp16w, {any_r['op']} ({any_r['m']}x{any_r['k']}x{any_r['n']})", "",
         f"Default settings from `{any_r['manifest']}`: M {any_r['m']}, tiles m/n/k_l1/k_l2 "
         f"{tm}/{tn}/{tk1}/{any_r['tile_k_l2']}; traced at herd {any_r['herd']} (production 8x4). One build + one launch per "
         "region; numbers are means over the traced cores of each core's steady-state window (first to last marked "
         "span; NONE: first to last lock request). NPU clock cycles.", "",
         "| region | output | cores | share of core cycles | calls per core (traced) | median cycles / call | p10-p90 | vector-active inside | vector-active bursts / call | lock req per 100k cycles | input port busy |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for reg in ["NONE"] + REGIONS:
        r = res.get(reg)
        if not r:
            continue
        cs = list(r.get("cores", {}).values())
        withs = [c for c in cs if "spans" in c]
        L.append(f"| {reg} | {r['output_check']} | {len(cs)} | "
                 + (f"{mean(withs, 'region_pct'):.1f}% | {mean(withs, 'spans'):.0f} | {mean(withs, 'median_cycles'):,.0f} | "
                    f"{mean(withs, 'p10_cycles'):,.0f}-{mean(withs, 'p90_cycles'):,.0f} | {mean(withs, 'vector_active_in_region_pct'):.1f}% | "
                    f"{mean(withs, 'vector_bursts_in_region'):,.0f} | " if withs else "— | — | — | — | — | — | ")
                 + f"{mean(cs, 'lock_requests_per_100k'):.1f} | {mean(cs, 'input_port_busy_pct'):.1f}% |")
    L.append("")
    g = {k: res[k] for k in REGIONS if k in res}
    def share(k):
        cs = [c for c in g[k].get("cores", {}).values() if "spans" in c] if k in g else []
        return mean(cs, "region_pct") if cs else float("nan")
    def med(k):
        cs = [c for c in g[k].get("cores", {}).values() if "spans" in c] if k in g else []
        return mean(cs, "median_cycles") if cs else float("nan")
    mm_, kl, oc, z = share("MATMUL"), share("MM_KLOOP"), share("OUT_CONVERT"), share("ZERO")
    macs_call = tm * tn * tk1 // 512
    steps_kloop = tk1 // 8
    L += ["## Breakdown", "",
          f"- inside matmul calls: **{mm_:.1f}%** of core cycles, of which the K loop (loads, A conversions, MACs) "
          f"{kl:.1f}% and the rest of the call (partial-sum load/store, loop setup) {mm_ - kl:.1f}%",
          f"- fp32 -> bf16 output conversion: **{oc:.1f}%**",
          f"- zeroing the accumulator: **{z:.1f}%**",
          f"- outside all of these (waiting for buffers / locks, the AIR-generated loop code): "
          f"**{100 - mm_ - oc - z:.1f}%**", "",
          f"- one matmul call ({tm}x{tn}x{tk1}) issues {macs_call} MAC instructions (mac_8x8_8x8T) in a median "
          f"{med('MATMUL'):,.0f} cycles = {med('MATMUL') / macs_call:.2f} cycles per MAC instruction",
          f"- one K loop ({steps_kloop} steps x 4 MACs) takes a median {med('MM_KLOOP'):,.0f} cycles = "
          f"{med('MM_KLOOP') / steps_kloop:.1f} cycles per step (4 MAC instructions)",
          f"- one output conversion ({tm}x{tn} values) takes a median {med('OUT_CONVERT'):,.0f} cycles "
          f"({med('OUT_CONVERT') / (tm * tn):.2f} cycles per value); zeroing {med('ZERO'):,.0f} cycles", "",
          "Consistency: lock requests per 100k cycles should match across builds (same kernel and data; the markers "
          "add one instruction each). See the table.", ""]
    none = run / "none" / "disasm.txt"
    dis = disasm_counts(none.read_text()) if none.exists() else {}
    for f, v in dis.items():
        if f in ("matmul_bf16_x_bfp16_packed_f32", "f32_to_bf16_mn", "zero_vectorized_f32_mn"):
            L += [f"## Disassembly: `{f}`", "", f"{v['bundles']} instruction bundles (VLIW: one line = one cycle when it issues); instructions per kind, all slots, nops left out:", "",
                  "| mnemonic | count |", "|---|---|"]
            L += [f"| {k} | {n} |" for k, n in v["mnemonics"].items()]
            L.append("")
    (run / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=list(OPS))
    ap.add_argument("--region", default="all", choices=["all", "NONE"] + REGIONS)
    ap.add_argument("--trace-size", type=int, default=16 << 20)
    ap.add_argument("--out", default="~/custom-profiling-logs/ktrace")
    ap.add_argument("--report")
    ap.add_argument("--perfetto", help="(re)write <run dir>/perfetto.json (ktrace_perfetto.py; any kernel)")
    ap.add_argument("--no-perfetto", action="store_true", help="skip the Perfetto timeline after the run")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--dir")
    a = ap.parse_args()
    if a.report:
        report(Path(a.report).expanduser())
        return 0
    if a.perfetto:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ktrace_perfetto
        ktrace_perfetto.write(a.perfetto)
        return 0
    if a.worker:
        r = run_one(a.op, a.region, Path(a.dir), a.trace_size)
        return 0 if r["output_check"] == "pass" else 1
    run = Path(a.out).expanduser() / f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_gemm_bfp16w_{a.op}_{a.region.lower()}"
    run.mkdir(parents=True)
    regs = ["NONE"] + REGIONS if a.region == "all" else [a.region]
    ok = True
    for reg in regs:
        d = run / reg.lower()
        d.mkdir()
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--worker", "--op", a.op, "--region", reg, "--dir", str(d),
                            "--trace-size", str(a.trace_size)], capture_output=True, text=True)
        (d / "worker.log").write_text(p.stdout + p.stderr)
        ok &= p.returncode == 0
        print(f"{a.op} {reg:12s} exit {p.returncode}  {time.time() - t0:.0f} s", flush=True)
        if not (d / "result.json").exists():
            print((p.stderr or p.stdout)[-1500:])
        for t in ("trace.txt", "trace.json"):  # keep the parsed trace gzipped, drop the raw words
            f = d / t
            if f.exists():
                subprocess.run(["gzip", "-f", str(f)] if t == "trace.json" else ["rm", "-f", str(f)])
    report(run)
    if not a.no_perfetto:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ktrace_perfetto
        ktrace_perfetto.write(run)
    print(f"\n{run}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
