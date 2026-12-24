# experimental/ — microkernels under development (branch npu-exp-microkernels)

Kernels here are experiments. `build.sh` does not build them, slorado does not load them, and
`configs/default.env` does not point at them, so nothing here can affect the default setup (R39, 37.1 s on 50 reads;
`configs/default.env`).

## One folder per experiment: `experimental/<name>/`

- Start from a copy: the closest folder under `kernels/` or an mlir-air example (mlir-air itself is never modified).
- `UPSTREAM.md`: what it was copied from (path + commit + file hashes), as in `kernels/*/UPSTREAM.md`.
- `NOTES.md`: the idea, what changed vs the copy, results (append-only, with dates, shapes, tile settings, commits).
- One-command harness with an exit code: correctness vs the CPU reference first, then timing, in the same run.
  Compare against the current default kernel at the same shape (e.g. `bench/gemm_sweep.py` points for the GEMMs).

## Where things go on the server

| what | where |
|---|---|
| code (kernel copies, harnesses, NOTES.md) | here, `openfish/npu/experimental/<name>/` (git) |
| builds, timings, harness logs | `~/p0/exp/<name>/` (big disk; never the repo's `artifacts/`) |
| kernel sets for slorado tests | `~/p0/exp/<name>/artifacts/`, selected with `OPENFISH_NPU_GEMM_ARTIFACTS[_<OP>]` |
| slorado runs | `~/custom-profiling-logs/<date>_exp-<name>_<what>/` (profile_run.sh tag `exp-<name>_<what>`) |
| binaries (only if slorado code changes) | `~/p0/bin/exp-<name>/`; `~/p0/bin/default/` stays the reference |

`build*/` folders inside an experiment are gitignored, for quick local builds only.

## Promoting an experiment

When it passes its check and beats the default kernel: move it to `kernels/<name>/` with a `build_artifacts.sh`, wire
it into `src/nn_npu.cpp` if needed, run the 50-read slorado check (basecalls + accuracy recorded), then update
`configs/default.env` and rebuild `~/p0/bin/default/`.

## Plan (2026-12-24): a better bfp16 GEMM microkernel

Where the default's 37.2 s goes (`~/custom-profiling-logs/2026-12-23_213835_default_check/stdout.log`, NPU kernel
seconds): bfp16w GEMMs 8.5 (fc1 4.4, wqkv 1.7, fc2 1.3, out_proj 0.6, crf 0.5, upsample 0.1); small NPU ops 7.3 (silu_mul
2.7, rope 2.4, rmsnorm 1.4, residual 0.8); per-launch copies into/out of the NPU buffers ~8.5; conv (native) 5.5;
attention and the rest on the iGPU ~7.

The current microkernel (`kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc`, mlir-air's bf16_x_bfp16) per inner step: load two
bf16 A blocks, pop two bfp16 B blocks, move A into accumulators (one by multiplying by 1.0), convert A to bfp16 (four
conversions for two blocks, unless the compiler merges them), then the 4 MACs that are the real work. Each call reloads
and stores the fp32 partial sums (8 steps per call at tile_k_l1 64); each output tile ends with a scalar fp32 -> bf16
loop over 4,096 values. Measured: ~4.1-4.5 TFLOP/s at K = 512, 7.5 at K = 2048 (fixed per-tile costs), roughly 10-15%
of the NPU's bfp16 peak.

Steps, in order (estimates, not measurements):

0. **Measure where a call's cycles go** (before changing anything).
   a. Disassemble the compiled inner loop (`llvm-objdump` from Peano on `mm_bf16_x_bfp16.o`): instructions per step,
      how many are MACs, whether the duplicate A conversions are merged. Free, exact for the core loop.
   b. Hardware trace at herd 4x4 (8x4 cannot be traced; R33: 4x4 scales at 94%, so per-core behaviour matches) of a
      copy of the kernel with the `event0()`/`event1()` markers moved per build: around the whole matmul call, around the
      fp32 -> bf16 output conversion, around the accumulator zeroing. Gives each phase's share of cycles, vector-unit
      activity inside each (INSTR_VECTOR; conversions count as vector work too), and waiting on data (lock requests,
      input port). mlir-air's trace event set is fixed (`AIRRtToNpuPass.cpp:4881`, "todo: allow user to specify?"), so
      MEMORY_STALL / PC-range events are not available without modifying mlir-air. Memory tiles are not traced
      (R32). Reuses `test/trace_gemm_feasibility.py` + `scripts/npu_trace_summary.py`.
   Output: the measured share of each overhead below, which sets the order of steps 1-4.
1. **Vectorized output conversion** (fp32 -> bf16, 16-32 values per instruction instead of a scalar loop). Smallest
   change; matters most at K = 512. Also sets up this folder's harness and the comparison against the default.
2. **fc1 + silu_mul fused epilogue**: compute fc1's tile, apply silu(x) * gate in the core, write half as much. Removes
   the silu_mul op (2.7 s kernel + ~1.8 s copies). Expected ~3-4 s.
3. **bfp16 activations in (bfp16 x bfp16)**: activations are already rounded to bfp16 inside today's kernel (same
   accuracy cost, if the rounding matches); write them in bfp16 once from the producer (a fused epilogue, rmsnorm,
   silu_mul) so the inner loop is loads + 4 MACs, and activations shrink from 16 to 9 bytes per 8 values. Likely the
   biggest win for the GEMM core loop. Together with step 1 and longer register-resident accumulation (fewer partial-sum
   round trips; limited by the 64 KB core memory): GEMMs maybe 1.5-2x faster, ~3-4 s.
4. **wqkv + rope fused epilogue**: each 64-wide output tile is one attention head, so rope applies in place. Removes the
   rope op (2.4 s kernel + ~1.3 s copies, 9,216 launches). Expected ~2-3 s.

Altogether roughly 37 s -> 25-28 s. Still behind the iGPU alone (8.8 s); the NPU's best case for beating it is running
alongside the iGPU, which faster kernels help.

## Experiments

| name | idea | status |
|---|---|---|
| (none yet) | | |
