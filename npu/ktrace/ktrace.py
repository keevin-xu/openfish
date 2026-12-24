#!/usr/bin/env python3
"""Microkernel profiler (npu/ktrace/README.md): where an NPU core's cycles go inside a GEMM microkernel.

Kernels (KERNELS below): gemm_bfp16w (fc1 fc2 wqkv out_proj upsample; default set artifacts/gemm_bfp16w_tuned) and
gemm_bf16 native (conv1-4, the GEMM launch of conv's fused-cast kernel; default set artifacts/gemm_native). For one
op, builds the kernel with the default's settings (M and tiles from the op's manifest, i.e. configs/default.env) at
herd 4x4 (tracing cannot use all 8 columns), with one
marked region (-DOPENFISH_KTRACE=KT_<REGION>), runs one traced launch on random data, checks the output against
A @ dequant(B) (the example's gate), parses the trace and measures, per core: the region's share of cycles, calls,
median cycles per call, vector-unit activity inside it, lock requests and input-port activity. --region all runs
NONE (no markers) + every region and writes one combined table. The NONE build also gets the microkernel's
disassembly (instruction mix of the matmul function).

usage (zhang-ryzen2, after `source ~/npu-env.sh`, NPU idle, under the NPU lock):
  flock -x -w 1800 $NPU_LOCK python3 ktrace/ktrace.py --op fc1 [--region all|MATMUL|MM_KLOOP|OUT_CONVERT|ZERO|NONE]
        [--timing] [--no-perfetto] [--trace-size 16777216] [--out ~/custom-profiling-logs/ktrace]
  (--timing, gemm_bf16: also the untraced 8x4 time of the fused-cast kernel vs its GEMM launch alone)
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
# per kernel: source folder, the default's kernel-set folder (manifests give M and tiles), object name, ops (K, N),
# regions marked in its microkernel, a compile flag to drop (gemm_bf16: native = without bfp16 emulation)
KERNELS = {
    "gemm_bfp16w": dict(kdir="kernels/gemm_bfp16w", folder="gemm_bfp16w_tuned", obj="mm_bf16_x_bfp16.o",
                        ops={"fc1": (512, 4096), "fc2": (2048, 512), "wqkv": (512, 1536), "out_proj": (512, 512),
                             "upsample": (512, 1024)},
                        regions=["MATMUL", "MM_KLOOP", "OUT_CONVERT", "ZERO"], drop=None),
    # conv (configs/default.env: OPENFISH_NPU_GEMM_ARTIFACTS_CONV=gemm_native); im2col shapes, K and N zero-padded:
    # conv1 K 5->256, conv2 320->512, conv3/conv5 576/640->768, conv4 1152->1280; N 64/128/512 -> 512
    # since 12-24 the default conv set is gemm_native_conv (real K/N: slorado pads K to 32, N to 64)
    "gemm_bf16": dict(kdir="kernels/gemm_bf16", folder="gemm_native_conv", obj="mm.o",
                      ops={"conv1": (32, 64), "conv2": (320, 64), "conv3": (576, 128), "conv4": (1152, 128),
                           "conv5": (640, 512)},
                      regions=["MATMUL", "MM_KLOOP", "ZERO"], drop="-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"),
}
# the padded conv set used until 12-24 (artifacts/gemm_native: K % 256, N % 512), traced as --kernel gemm_bf16_padded
KERNELS["gemm_bf16_padded"] = dict(KERNELS["gemm_bf16"], folder="gemm_native", alt=True,
                                   ops={"conv1": (256, 512), "conv2": (512, 512), "conv3": (768, 512), "conv4": (1280, 512)})
# experiments (npu/experimental/<name>/): same ops and default settings, traced with --kernel <name>
KERNELS["gemm_bfp16w_vconv"] = dict(KERNELS["gemm_bfp16w"], kdir="experimental/gemm_bfp16w_vconv", alt=True)
KERNELS["gemm_bfp16w_aonce"] = dict(KERNELS["gemm_bfp16w"], kdir="experimental/gemm_bfp16w_aonce", alt=True)
OP_KERNEL = {op: k for k, v in KERNELS.items() if not v.get("alt") for op in v["ops"]}
REGIONS = sorted({r for v in KERNELS.values() for r in v["regions"]})
HERD = (4, 4)


def manifest(kernel, op):
    K, N = KERNELS[kernel]["ops"][op]
    art = Path(os.environ.get("OPENFISH_NPU_ARTIFACTS", NPU / "artifacts"))
    p = art / KERNELS[kernel]["folder"] / f"gemm_k{K}_n{N}.json"
    m = json.loads(p.read_text())
    m["_path"] = str(p)
    return m


def compile_obj(kernel, man, region, build):
    """The kernel Makefile's compile command (continuations joined), minus the dropped flag, plus the region define."""
    spec = KERNELS[kernel]
    kdir = NPU / spec["kdir"]
    cmd = subprocess.run(["make", "-s", "-n", "-C", str(kdir), "compile-kernel", f"BUILD_DIR={build}",
                          f"TILE_M={man['tile_m']}", f"TILE_N={man['tile_n']}", f"TILE_K_L1={man['tile_k_l1']}",
                          f"TILE_K_L2={man['tile_k_l2']}"], check=True, capture_output=True, text=True).stdout
    cmd = cmd.replace("\\\n", " ")  # make -n prints backslash-newline continuations
    cmd = "\n".join(l for l in cmd.splitlines() if "clang++" in l)
    assert cmd.count("clang++") == 1, cmd
    if spec["drop"]:
        assert spec["drop"] in cmd, cmd
        cmd = cmd.replace(spec["drop"], "")
    cmd = cmd.replace("build_peano", str(build))
    if region != "NONE":
        cmd = cmd.replace("clang++", f"clang++ -DOPENFISH_KTRACE=KT_{region}", 1)
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, shell=True, check=True, cwd=kdir, executable="/bin/bash")
    return build / spec["obj"], kdir


def setup(kernel, man, kdir, herd):
    """(module, inputs, expected, check kwargs, instance name) for one launch of the kernel on random data."""
    import numpy as np
    from ml_dtypes import bfloat16
    sys.path.insert(0, str(kdir))
    M, K, N = man["m"], man["k"], man["n"]
    tm, tn, tk1, tk2 = man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]
    rng = np.random.default_rng(0)
    if kernel.startswith("gemm_bfp16w"):
        import matmul_bf16_x_bfp16 as mm
        module = mm.build_module(M, K, N, tm, tk2, tk1, tn, herd[0], herd[1])
        a_bf = rng.standard_normal((M, K)).astype(np.float32).astype(bfloat16)
        b_bf = (0.05 * rng.standard_normal((K, N))).astype(np.float32).astype(bfloat16)
        packed = mm.pack_b_bfp16ebs8(b_bf, tn, tk1)
        rec = packed.reshape(N // tn, K // tk1, tn // 8, tk1 // 8, 8, 9)
        e = rec[..., 0].astype(np.int32)
        q = rec[..., 1:].view(np.int8).astype(np.float32)
        bq = np.transpose(q * np.ldexp(1.0, e - 127)[..., None] / 64.0, (1, 3, 5, 0, 2, 4)).reshape(K, N)
        ref = (a_bf.astype(np.float32) @ bq).astype(bfloat16)
        return module, [a_bf, packed], ref, dict(rtol=0.1, atol=0.05, max_mismatch_percentage=0.05,
                                                 min_correlation=0.999), "matmul_bf16_x_bfp16"
    # gemm_bf16: the GEMM launch of the fused-cast kernel (bf16 in, fp32 out; the cast is a separate launch)
    import run as gemm
    module = gemm.build_module(M, K, N, tm, tk2, tk1, tn, herd[0], herd[1], bfloat16, np.float32, arch="aie2p",
                               emit_external_call=True)
    a_bf = rng.uniform(-1, 1, (M, K)).astype(bfloat16)
    b_bf = rng.uniform(-1, 1, (K, N)).astype(bfloat16)
    ref = a_bf.astype(np.float32) @ b_bf.astype(np.float32)
    return module, [a_bf, b_bf], ref, dict(rtol=0.04, atol=0.05, max_mismatch_percentage=1), "matmul_bf16"


# ------------------------------------------------------------------------------------------------- one traced run

def run_one(kernel, op, region, d, trace_size):
    from air.backend.xrt_runner import XRTRunner
    man = manifest(kernel, op)
    build = d / "build"
    obj, kdir = compile_obj(kernel, man, region, build)
    os.chdir(build)
    module, inputs, ref, tol, instance = setup(kernel, man, kdir, HERD)
    runner = XRTRunner(verbose=False, omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2], stack_size=2048,
                       output_format="elf", instance_name=instance, target_device="npu2",
                       trace_size=trace_size, trace_offset=ref.nbytes, trace_file=str(d / "trace.txt"))
    t0 = time.time()
    rc = runner.run_test(module, inputs=inputs, expected_outputs=[ref], **tol)
    res = dict(kernel=kernel, op=op, region=region, m=man["m"], k=man["k"], n=man["n"], tile_m=man["tile_m"],
               tile_n=man["tile_n"], tile_k_l1=man["tile_k_l1"], tile_k_l2=man["tile_k_l2"],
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


def run_timing(kernel, op, d, iters=20):
    """gemm_bf16 only: untraced production layout (8x4): the fused-cast kernel (GEMM launch + cast launch) vs the GEMM
    launch alone, so the separate cast launch's share of the op is known (it cannot be marked: Python-generated)."""
    import numpy as np
    from ml_dtypes import bfloat16
    from air.backend.xrt import XRTBackend
    man = manifest(kernel, op)
    M, K, N = man["m"], man["k"], man["n"]
    tm, tn, tk1, tk2 = man["tile_m"], man["tile_n"], man["tile_k_l1"], man["tile_k_l2"]
    hm, hn = [int(x) for x in man.get("herd", "8x4").split("x")]
    build = d / "build"
    _, kdir = compile_obj(kernel, man, "NONE", build)
    os.chdir(build)
    sys.path.insert(0, str(kdir))
    import run as gemm
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (M, K)).astype(bfloat16)
    b = rng.uniform(-1, 1, (K, N)).astype(bfloat16)
    ref = a.astype(np.float32) @ b.astype(np.float32)
    res = dict(kernel=kernel, op=op, region="TIMING", m=M, k=K, n=N, tile_m=tm, tile_n=tn, tile_k_l1=tk1, tile_k_l2=tk2,
               herd=f"{hm}x{hn}", manifest=man["_path"], iters=iters)

    def timed(module, instance, args, out_idx):
        be = XRTBackend(target_device="npu2", omit_while_true_loop=False, runtime_loop_tiling_sizes=[2, 2],
                        stack_size=2048, output_format="elf", instance_name=instance, n_perf_iters=iters,
                        n_warmup_iters=5)
        art = be.compile(module)
        inv = be.load(art)
        try:
            out = np.asarray(inv(*args)[out_idx]).astype(np.float32).reshape(M, N)
        finally:
            be.unload()
        corr = float(np.corrcoef(out.ravel(), ref.ravel())[0, 1])
        return be.last_latency_us / 1e3, corr

    fused = gemm.build_module_gemm_cast(M, K, N, tm, tk2, tk1, tn, hm, hn, arch="aie2p")
    res["fused_cast_ms"], res["fused_cast_corr"] = timed(fused, "gemm_cast_bf16",
                                                         [a, b, np.zeros((M, N), np.float32), np.zeros((M, N), bfloat16)], 3)
    only = gemm.build_module(M, K, N, tm, tk2, tk1, tn, hm, hn, bfloat16, np.float32, arch="aie2p",
                             emit_external_call=True)
    res["gemm_only_ms"], res["gemm_only_corr"] = timed(only, "matmul_bf16", [a, b, np.zeros((M, N), np.float32)], 2)
    res["cast_launch_share_pct"] = 100 * (1 - res["gemm_only_ms"] / res["fused_cast_ms"])
    res["output_check"] = "pass" if min(res["fused_cast_corr"], res["gemm_only_corr"]) > 0.999 else "FAIL"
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
    res, timing = {}, None
    for f in sorted(run.glob("*/result.json")):
        r = json.loads(f.read_text())
        if r["region"] == "TIMING":
            timing = r
        else:
            res[r["region"]] = r
    any_r = next(iter(res.values())) if res else timing
    kernel = any_r.get("kernel", "gemm_bfp16w")
    tm, tn, tk1 = any_r["tile_m"], any_r["tile_n"], any_r["tile_k_l1"]
    L = [f"# ktrace: {kernel}, {any_r['op']} ({any_r['m']}x{any_r['k']}x{any_r['n']})", "",
         f"Default settings from `{any_r['manifest']}`: M {any_r['m']}, tiles m/n/k_l1/k_l2 "
         f"{tm}/{tn}/{tk1}/{any_r['tile_k_l2']}; traced at herd 4x4 (production 8x4). One build + one launch per "
         "region; numbers are means over the traced cores of each core's steady-state window (first to last marked "
         "span; NONE: first to last lock request). NPU clock cycles.", ""]
    if res:
        L += ["| region | output | cores | share of core cycles | calls per core (traced) | median cycles / call | p10-p90 | vector-active inside | vector-active bursts / call | lock req per 100k cycles | input port busy |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for reg in ["NONE"] + KERNELS[kernel]["regions"]:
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

    def share(k):
        cs = [c for c in res[k].get("cores", {}).values() if "spans" in c] if k in res else []
        return mean(cs, "region_pct") if cs else 0.0

    def med(k):
        cs = [c for c in res[k].get("cores", {}).values() if "spans" in c] if k in res else []
        return mean(cs, "median_cycles") if cs else float("nan")

    if res:
        mm_, kl, oc, z = share("MATMUL"), share("MM_KLOOP"), share("OUT_CONVERT"), share("ZERO")
        blocks_call = tm * tn * tk1 // 512  # 8x8x8 multiply blocks per call
        steps_kloop = tk1 // 8
        mac = "MAC instructions (mac_8x8_8x8T)" if kernel.startswith("gemm_bfp16w") else "8x8x8 bf16 multiply blocks (aie::mmul::mac)"
        L += ["## Breakdown", "",
              f"- inside matmul calls: **{mm_:.1f}%** of core cycles, of which the K loop (loads, conversions, MACs) "
              f"{kl:.1f}% and the rest of the call (partial-sum load/store, loop setup) {mm_ - kl:.1f}%"]
        if "OUT_CONVERT" in KERNELS[kernel]["regions"]:
            L.append(f"- fp32 -> bf16 output conversion: **{oc:.1f}%**")
        L += [f"- zeroing the accumulator: **{z:.1f}%**",
              f"- outside all of these (waiting for buffers / locks, the AIR-generated loop code): "
              f"**{100 - mm_ - oc - z:.1f}%**", "",
              f"- one matmul call ({tm}x{tn}x{tk1}) = {blocks_call} {mac}, median {med('MATMUL'):,.0f} cycles = "
              f"{med('MATMUL') / blocks_call:.2f} cycles per block",
              f"- one K loop ({steps_kloop} steps x 4 blocks) takes a median {med('MM_KLOOP'):,.0f} cycles = "
              f"{med('MM_KLOOP') / steps_kloop:.1f} cycles per step"]
        if "OUT_CONVERT" in KERNELS[kernel]["regions"]:
            L.append(f"- one output conversion ({tm}x{tn} values) takes a median {med('OUT_CONVERT'):,.0f} cycles "
                     f"({med('OUT_CONVERT') / (tm * tn):.2f} cycles per value)")
        L += [f"- zeroing: {med('ZERO'):,.0f} cycles per tile", "",
              "Consistency: lock requests per 100k cycles should match across builds (same kernel and data; the markers "
              "add one instruction each). See the table.", ""]
    if timing:
        L += ["## Untraced timing, production layout (herd " + timing["herd"] + ")", "",
              f"- fused-cast kernel (GEMM launch + separate cast launch): {timing['fused_cast_ms']:.3f} ms per launch",
              f"- GEMM launch alone (fp32 out): {timing['gemm_only_ms']:.3f} ms",
              f"- so the cast launch (fp32 -> bf16 over the whole output, Python-generated, not markable) is "
              f"**{timing['cast_launch_share_pct']:.1f}%** of the op",
              f"- output correlation vs fp32 reference: fused {timing['fused_cast_corr']:.6f}, "
              f"GEMM-only {timing['gemm_only_corr']:.6f} ({timing['output_check']})", ""]
    none = run / "none" / "disasm.txt"
    dis = disasm_counts(none.read_text()) if none.exists() else {}
    for f, v in dis.items():
        if f in ("matmul_bf16_x_bfp16_packed_f32", "f32_to_bf16_mn", "zero_vectorized_f32_mn", "zero_f32_mn") or \
                f.startswith("op_has_no_registered_library_name"):
            L += [f"## Disassembly: `{f}`", "", f"{v['bundles']} instruction bundles (VLIW: one line = one cycle when it issues); instructions per kind, all slots, nops left out:", "",
                  "| mnemonic | count |", "|---|---|"]
            L += [f"| {k} | {n} |" for k, n in v["mnemonics"].items()]
            L.append("")
    (run / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=list(OP_KERNEL), help="fc1 fc2 wqkv out_proj upsample (gemm_bfp16w), conv1-4 (gemm_bf16)")
    ap.add_argument("--kernel", choices=list(KERNELS), help="default: the op's default kernel; or an experiment")
    ap.add_argument("--region", default="all", choices=["all", "NONE", "TIMING"] + REGIONS)
    ap.add_argument("--timing", action="store_true", help="gemm_bf16: also time fused-cast vs GEMM-only, untraced, 8x4")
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
    kernel = a.kernel or OP_KERNEL[a.op]
    assert a.op in KERNELS[kernel]["ops"], f"{a.op} is not an op of {kernel}"
    if a.worker:
        r = run_timing(kernel, a.op, Path(a.dir)) if a.region == "TIMING" else run_one(kernel, a.op, a.region, Path(a.dir), a.trace_size)
        return 0 if r["output_check"] == "pass" else 1
    run = Path(a.out).expanduser() / f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{kernel}_{a.op}_{a.region.lower()}"
    run.mkdir(parents=True)
    regs = ["NONE"] + KERNELS[kernel]["regions"] if a.region == "all" else [a.region]
    if a.timing:
        regs.append("TIMING")
    ok = True
    for reg in regs:
        d = run / reg.lower()
        d.mkdir()
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--worker", "--op", a.op, "--kernel", kernel, "--region", reg,
                            "--dir", str(d), "--trace-size", str(a.trace_size)], capture_output=True, text=True)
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
