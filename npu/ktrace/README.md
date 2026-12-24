# ktrace — microkernel profiler (branch microkernel-profiler)

Times what happens **inside** an NPU microkernel call on one core, in NPU clock cycles. The runtime profiler
(`scripts/profile_run.sh`) times whole runs, ops and launches from the host; this covers the part it cannot see. It is a
standalone tool: slorado's kernels and runs are never traced.

## How it works

- **Markers.** `event0()` / `event1()` are built-in functions of the NPU compiler (Peano,
  `llvm-aie/lib/clang/22/include/aie2pintrin.h:58`): one instruction each that fires a hardware signal, timestamped
  by the core's trace unit. A signal carries no name or value, only which of the two it is and when. So each traced
  build marks **one region** (event 0 = start, event 1 = end), and the driver records which region that was.
- **Macros.** `kernels/common/ktrace.h`: `KTRACE_BEGIN(REGION)` / `KTRACE_END(REGION)` stay in the kernel code. They
  compile to nothing unless the kernel is built with `-DOPENFISH_KTRACE=KT_<REGION>`, and then only that region's pair
  becomes `event0()` / `event1()`. Default builds have no markers.
- **Driver.** `ktrace/ktrace.py --kernel <k> --op <op> --region <R|all>`:
  1. builds that kernel at the op's shape and the default's tiles, with tracing on, at herd 4x4 (tracing shifts the
     cores one column right, so the 8-column production layout cannot be traced; R33: 4x4 scales at 94%, so per-core
     behaviour is the same);
  2. runs **one launch** on the NPU (thousands of microkernel calls per core; the trace buffer holds about one launch)
     and checks the output against the CPU reference;
  3. parses the trace (`python3 -m aie.utils.trace.parse`) and summarizes it with `scripts/npu_trace_summary.py`,
     labelling every event-0 -> event-1 span with the region name;
  4. `--region all` loops over the kernel's regions (one build + launch each) and combines them into one table.
     Consistency check: the launch's total cycles and the automatic events (vector activity, lock requests, input
     port) must match across the runs, since kernel and data are identical.
- **Automatic events** recorded in every run, without markers: vector instructions (INSTR_VECTOR), lock acquire /
  release requests, input/output port running. mlir-air fixes this set (`AIRRtToNpuPass.cpp:4881`, "todo: allow user
  to specify?"); MEMORY_STALL / PC-range events would need an mlir-air change (not allowed). Memory tiles are not
  traced (mlir-air bug, R32).
- **Disassembly** of the compiled microkernel (Peano `llvm-objdump -d` on the `.o`): instructions per inner-loop step,
  how many are MACs vs conversions vs loads/stores. Free; complements the trace, which cannot tell vector instruction
  kinds apart.

Output: per kernel and op, the share of each core's cycles per region, vector-unit activity inside each region, and
time waiting between calls. Example of the shape (numbers invented):

```
fc1 (gemm_bfp16w, 4096x512x4096, tiles 64/64/64/256, herd 4x4), per core per launch:
  MATMUL        62%   (vector unit busy 48% of that)
  OUT_CONVERT   21%
  ZERO           2%
  gaps/waiting  15%
```

## Where things go

| what | where |
|---|---|
| marker macros | `npu/kernels/common/ktrace.h` |
| markers | each kernel's `.cc` (table below) |
| driver, checks | `npu/ktrace/` (`ktrace.py`, tests) |
| summary | `ktrace.py --report` (summary.md); `ktrace_perfetto.py` (perfetto.json: labelled spans per region build, kernel-neutral) |
| outputs (server) | `~/custom-profiling-logs/ktrace/<date>_<kernel>_<op>_<region>/` (build, raw trace, parsed trace, result.json, summary) |
| copies on the Mac | `npu-adapting/profiling-runs/` |

Supersedes `test/trace_gemm_feasibility.py` (12-04 feasibility test, R32/R33; kept as the record).

## Regions to mark (to do)

Only kernels with a C++ microkernel can be marked. "Used by the default" = `configs/default.env`.

| kernel | used by the default for | microkernel file | regions | status |
|---|---|---|---|---|
| **gemm_bfp16w** | fc1, fc2, wqkv, out_proj, upsample, crf (`artifacts/gemm_bfp16w_tuned`) | `kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc` | `MATMUL` (`matmul_bf16_x_bfp16_packed_f32`), `MM_KLOOP` (the K loop inside it), `OUT_CONVERT` (`f32_to_bf16_mn`), `ZERO` (`zero_vectorized_f32_mn`) | **done 12-24** (fc1 traced; results below) |
| **gemm_bf16** (native, fused-cast) | conv (`artifacts/gemm_native`) | `kernels/gemm_bf16/mm_aie2p.cc` (+ `zero.cc`) | `MATMUL` (`matmul_vectorized_2x2_mmul`), `ZERO` (`zero_f32_mn`), `OUT_CONVERT` (`f32_to_bf16_mn` / `_n`) | to do (upstream's unconditional `event0/1` around the matmul become the `MATMUL` macros) |
| **silu_mul** | silu_mul | `kernels/silu_mul/silu_and_mul.cc` | `CALL` (`silu_and_mul_bf16`, whole call) | to do (no markers today) |
| **rope** | rope | `kernels/rope/rope_halfsplit.cc` | `CALL` (`rope_halfsplit_kernel`) | to do (upstream's unconditional `event0/1` become the `CALL` macros) |
| gemm_f32out | not used by the default (fp32-output GEMMs) | `kernels/gemm_f32out/mm_aie2p.cc` | same as gemm_bf16 | later, if needed |

Cannot be marked (mlir-air generates their code from Python, no `.cc`): **rmsnorm**, **residual** (axpy), **silu**;
for these a trace still gives the automatic events per call. **rms_qkv_rope** is off in the default.

## Steps

1. `kernels/common/ktrace.h` + markers in gemm_bfp16w; check that the untraced microkernel object (`.o`, or its
   disassembly) is identical to today's and that the kernel still passes its harness. Not the whole ELF: two builds of
   the same kernel already differ in 28-80 bytes (12-23).
2. `ktrace.py` for gemm_bfp16w; first measurement: fc1 and fc2, `--region all`, plus the inner-loop disassembly.
   This is step 0 of the microkernel plan (`experimental/README.md` on branch npu-exp-microkernels).
3. gemm_bf16 (conv), silu_mul, rope. For gemm_bf16 and rope, removing upstream's unconditional markers changes their
   untraced ELFs (two no-op instructions per call fewer): re-run their harnesses and a 50-read slorado check.
4. Traced variants of the elementwise kernels at fewer columns (silu_mul 8x1 -> 4x1, likewise rope).

## Results

### 2026-12-24 — gemm_bfp16w, fc1, default settings (`~/custom-profiling-logs/ktrace/2026-12-24_101006_gemm_bfp16w_fc1_all/`)

fc1 32768x512x4096, tiles m/n/k_l1/k_l2 64/64/64/256 (artifacts/gemm_bfp16w_tuned), herd 4x4, 12 cores traced, slorado
802fa21 / openfish 2e31b8a. All 5 launches passed the output check; lock requests per 100k cycles 35.9-36.2 in every
build (markers do not change the timing); untraced objects byte-identical to before the markers
(`check_untraced_identical.sh`).

| where a core's cycles go | share | per call |
|---|---|---|
| fp32 -> bf16 output conversion (`f32_to_bf16_mn`) | **54.0%** | 24,840 cycles per 64x64 tile = 6.06 per value, vector unit idle |
| matmul calls | 28.1% | 1,661 cycles for 512 MAC instructions = 3.24 cycles per MAC |
| ... of which the K loop | 17.9% | 66 cycles per 8 steps (32 MACs) = 2.06 cycles per MAC, vector-active 60% |
| ... of which partial-sum load/store + setup | 10.2% | 16 vector loads + 16 stores per 2x2 block |
| zeroing | 1.7% | 775 cycles per tile |
| outside all of these (locks, buffer waits, AIR loop code) | 16.2% | input port busy 17%; median gap between matmul calls 43 cycles |

Disassembly (none/disasm.txt):
- `f32_to_bf16_mn`: the example's scalar loop (`vb[j] = (bfloat16)v[j]`) becomes, per value, a vector extract,
  insert, a whole-register `vconv.bf16.fp32` and an extract/insert of the result: ~6 cycles per value, which is the
  measured 6.06. The NPU converts 16 values in one `vconv.bf16.fp32`, so a vectorized loop is 256 conversions per tile
  instead of 4,096 x 6 cycles.
- matmul K loop (software-pipelined, 6 bundles per step in steady state): 4 `vmac.f`, 1 `vmul.f` (A1 x 1.0, only to
  move A1 into an accumulator), 2 `vconv.bfp16ebs8.fp32` (A to bfp16; the compiler does merge the duplicates), A loads
  with built-in bf16->fp32 conversion. With only 8 steps per call the pipeline fill/drain and the 16+16 partial-sum
  loads/stores per 2x2 block are a large part of each call.

Reading: the biggest single cost in the main GEMM is not the multiply but the output conversion. Vectorizing it is
step 1 of the microkernel plan (branch npu-exp-microkernels, `experimental/README.md`); for the K = 512 GEMMs (fc1,
crf, wqkv, out_proj, upsample: 7.2 s of NPU time in the default run) it should cut core time roughly in half
(estimate). fc2 (K = 2048, k_l1 128) does more multiplying per tile, so its conversion share is smaller (not yet
traced).

### 2026-12-24 — Perfetto timeline (`ktrace_perfetto.py`)

Written after every run (`perfetto.json` in the run folder) or rebuilt with `ktrace.py --perfetto <run dir>`. Reads
only `result.json` + `trace.json.gz` per region folder, so it works for any kernel. One group per region build;
4 core lanes with the marked spans named after the region; for the first core, vector-unit busy % (per 64 cycles),
lock-request ticks and input-port spans; 200k cycles per build; 1 us on the axis = 1 NPU cycle. fc1: 0.8 MB.
Copy with a reading guide: `npu-adapting/profiling-runs/2026-12-24_ktrace_fc1_bfp16w/` (on the Mac). One output tile
at fc1 = ~40,300 cycles per core: zero 775, 8 matmul calls x ~1,660, conversion 24,840.
