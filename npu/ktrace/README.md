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
| **gemm_bfp16w** | fc1, fc2, wqkv, out_proj, upsample, crf (`artifacts/gemm_bfp16w_tuned`) | `kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc` | `MATMUL` (`matmul_bf16_x_bfp16_packed_f32`), `MM_KLOOP` (the K loop inside it), `OUT_CONVERT` (`f32_to_bf16_mn`), `ZERO` (`zero_vectorized_f32_mn`) | **done 12-24** (fc1, fc2 traced; results below) |
| **gemm_bf16** (native, fused-cast) | conv (`artifacts/gemm_native`) | `kernels/gemm_bf16/mm_aie2p.cc` (+ `zero.cc`) | `MATMUL` (`matmul_vectorized_2x2_mmul`; `KTRACE_BEGIN_KEEP`: default builds keep upstream's `event0/1`), `MM_KLOOP`, `ZERO` (`zero_f32_mn`). No in-core conversion: the fused-cast kernel's fp32 -> bf16 is a separate Python-generated launch (not markable; timed with `--timing`) | **done 12-24** (conv2 traced; results below) |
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

### 2026-12-24 — gemm_bfp16w, fc2 (`~/custom-profiling-logs/ktrace/*_gemm_bfp16w_fc2_all/`)

fc2 32768x2048x512, tiles 64/64/128/512 (artifacts/gemm_bfp16w_tuned), herd 4x4, 12 cores. All 5 launches pass;
lock requests 31.5-31.7 per 100k cycles in every build.

| where a core's cycles go | share | per call |
|---|---|---|
| matmul calls | 37.2% | 2,425 cycles for 1,024 MAC instructions = 2.37 cycles per MAC |
| ... of which the K loop | 27.9% | 114 cycles per 16 steps = 1.78 cycles per MAC, vector-active 70% |
| ... of which partial-sum load/store + setup | 9.3% | |
| fp32 -> bf16 output conversion | **24.0%** | 24,840 cycles per tile (same as fc1: the tile is 64x64 in both) |
| zeroing | 0.8% | 775 cycles |
| **outside all of these** | **38.1%** | **median gap between matmul calls 2,079 cycles (fc1: 43)**; input port busy 31% (fc1: 17%) |

Reading: fc2 does 4x more multiplying per output tile, so the conversion matters less (24%), but its cores **wait for
data** between matmul calls: each call needs a 64x128 bf16 A tile (16 KB) plus a 64x128 bfp16 B tile (9 KB), and
delivery does not keep up. Once the conversion is fixed, fc2 becomes data-delivery bound, not compute bound.

### 2026-12-24 — gemm_bf16 native, conv2 (`~/custom-profiling-logs/ktrace/2026-12-24_105001_gemm_bf16_conv2_all/`)

conv2 (largest conv layer in padded FLOPs) 16384x512x512, tiles 64/128/32/256 (artifacts/gemm_native), herd 4x4,
12 cores. The GEMM launch of conv's fused-cast kernel (bf16 in, fp32 out). All 4 traced launches pass; lock requests
6.6-6.8 per 100k cycles in every build. (NONE shows MATMUL spans: default builds keep upstream's markers.)
Untraced timing at the production 8x4 (`--timing`): fused-cast kernel 10.80 ms per launch, GEMM launch alone 9.90 ms.

| where a core's cycles go | share | per call |
|---|---|---|
| **matmul calls** | **98.4%** | 29,731 cycles for 512 8x8x8 bf16 blocks = **58 cycles per block** (bfp16w: ~2) |
| ... of which the K loop | 90.0% | 885 cycles per 4 steps = 221 cycles per step, vector-active 29% |
| zeroing | 0.4% | 1,051 cycles |
| outside (waits, loop code) | 1.2% | median gap 38 cycles; input port busy 1.6% |
| the separate cast launch (fp32 -> bf16), untraced 8x4 | 8.3% of the op | |

Disassembly (`op_has_no_registered_library_name` = the matmul): 64 `vmac.f` against 112 vector loads and 112 vector
stores plus shuffles (`vextbcstshfl`): the native bf16 8x8x8 multiply is several instructions with register spills,
which is why it is ~25-30x slower per block than the bfp16 multiply. Same per-call numbers as the 12-04 native fc1
trace (29,731 cycles), so this is the kernel, not the shape.

Padding: conv's im2col GEMMs pad K and N up to the tiling (K to a multiple of tile_k_l2 256, N to tile_n x herd_n =
512). Real vs computed K x N: conv1 5x64 vs 256x512 (~400x), conv2 320x64 vs 512x512 (12.8x), conv3 576x128 vs
768x512 (5.3x), conv4 1152x128 vs 1280x512 (4.4x), conv5 640x512 vs 768x512 (1.2x). Most of conv's NPU multiplies
are on zeros.

## Findings so far (12-24) and what they mean for writing microkernels

| kernel / op | the cost that dominates | measured | fixable by |
|---|---|---|---|
| gemm_bfp16w, K = 512 (fc1, crf, wqkv, out_proj, upsample: 7.2 s of NPU time) | scalar fp32 -> bf16 output conversion | 54% of core cycles | microkernel code (one function) |
| gemm_bfp16w, fc2 (1.3 s) | waiting for data between matmul calls; conversion second | 38% outside, 24% conversion | conversion fix + smaller activations / tiling |
| gemm_bf16 native, conv (5.5 s) | the native bf16 multiply itself, on mostly padded zeros | 98% in matmul, 58 cycles per block; 1.2x-400x padding | tiling (padding), then a different multiply (accuracy-limited) |

## Proposed steps for the microkernel work

Each step: a copy under `experimental/<name>/` (branch npu-exp-microkernels), the same ktrace regions kept in the
copy, and this protocol:
- **before / after with ktrace** at the same op and default settings (`ktrace.py --op <op> --region all --no-perfetto`),
  so the change shows up as a shift in the region shares;
- **correctness first**: output check in every launch, bit-identical to the default kernel where the math is
  unchanged (step 1), the example's tolerances otherwise;
- **untraced timing at 8x4** against the default kernel (`bench/gemm_sweep.py`-style points);
- **slorado 50 reads** with only the GEMM folder pointed at `~/p0/exp/<name>/artifacts/`: basecalls and accuracy
  recorded, inference time vs 37.2 s;
- promote to `kernels/`, rebuild the default set, update `configs/default.env` and `~/p0/bin/default/` only on a win.

1. **Vectorize the bfp16w output conversion** (`gemm_bfp16w_vconv`; code in `experimental/README.md`). Replace the
   scalar `vb[j] = (bfloat16)v[j]` loop with `acc.to_vector<bfloat16>()` on 16 values. Bit-identical output expected
   (same `vconv.bf16.fp32`, same rounding). Expected: OUT_CONVERT 54% -> ~1-2% at fc1, 24% -> ~1% at fc2; K = 512
   GEMMs roughly 2x faster; ~3.5-4 s off the 37 s (estimate). Smallest change, biggest measured cost: first.
2. **conv padding** (tiling, no microkernel code): build conv's native kernels at the real N (64 / 128: tile_n x
   herd_n = 64 or 128, e.g. tile_n 16/32 with herd_n 4) and a tile_k_l2 that divides the real K (conv2 320 = 5 x 64).
   conv1/conv2 drop to ~1/8 of their multiplies, conv3/conv4 to ~1/4 (if the smaller tiles keep per-call efficiency;
   to measure with the sweep + ktrace). Potentially the largest single saving in conv's 5.5 s.
3. **Re-trace fc2 after step 1.** If the ~2,100-cycle gaps remain, fc2 is data-bound: try the tiling sweep again on
   the new kernel, then step 4 (smaller activations).
4. **bfp16 activations (bfp16 x bfp16)**: the producer writes activations already in bfp16, removing per step the
   `vmul` (A x 1.0) and two `vconv.bfp16ebs8.fp32` from the K loop, and shrinking A from 16 to 9 bytes per 8 values
   (directly helps fc2's data delivery). Accuracy should match today (activations are already rounded to bfp16 in
   the kernel) if the producer's rounding matches.
5. **Fused epilogues**: fc1 + silu_mul, wqkv + rope (the output-conversion function becomes the epilogue, so they
   build on step 1). Remove whole ops and their copies (silu_mul 2.7 s + copies, rope 2.4 s + copies).
6. **conv's multiply**: the native bf16 multiply costs ~58 cycles per 8x8x8 block and cannot be tuned away; bfp16
   (fast) costs conv ~0.015 identity (R35). Options: conv on the iGPU, or a compensated bfp16 multiply (split each
   operand into a bfp16 high part + bfp16 remainder, 2-3 bfp16 MACs per product: still ~10x faster than native,
   accuracy to be measured first). Research; after steps 1-5.

### 2026-12-24 — after steps 1 and 2 (branch npu-exp-microkernels; details in `experimental/*/NOTES.md`)

- **Step 1 (vectorized conversion, `gemm_bfp16w_vconv`)**, fc1 re-traced
  (`~/custom-profiling-logs/ktrace/2026-12-24_112212_gemm_bfp16w_vconv_fc1_all/`): conversion 24,840 -> 2,310 cycles
  per tile (54.0% -> 9.8%). New fc1 breakdown: matmul 52.7% (K loop 33.9%, unchanged 66 cycles per K loop),
  conversion 9.8%, zeroing 3.3%, **outside 34.3%** (was 16.2%), input port busy 33% (was 17%). Removing the
  conversion exposed waiting for data, the same limit fc2 already had. GEMMs 1.47-1.63x (fc2 1.09x), output
  bit-identical.
- **Step 2 (conv padding, `gemm_bf16_convpad`)**: same native kernel built at the real K / N; conv's NPU kernel time
  5.48 -> 1.21 s.
- slorado 50 reads, basecalls identical to the default in every run: step 1 35.9 s, step 2 32.4 s, both **29.7 s**
  (default 37.2 s).

Updated reading for steps 3-4: both bfp16w shapes measured (fc1, fc2) are now limited by data delivery to the cores
(34-38% of cycles waiting). Step 3 (re-trace) is answered for fc1; the next lever for the GEMMs is less data per
multiply: bfp16 activations (step 4: A shrinks from 16 to 9 bytes per 8 values), or tiles that reuse each A tile over
more output columns, before more work on the multiply loop itself.
