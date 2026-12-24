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
   **Done 12-24 (R40, branch microkernel-profiler, `npu/ktrace/`)** for fc1 at the default settings: output
   conversion **54.0%** of core cycles (24,840 cycles per 64x64 tile, 6.06 per value, vector unit idle), matmul calls
   28.1% (K loop 17.9%, 2.06 cycles per MAC; partial-sum load/store + setup 10.2%), zeroing 1.7%, other 16.2% (input
   port busy 17%: not data-starved). Disassembly: the K loop's duplicate A conversions are already merged; the
   multiply-by-1.0 costs one vector slot per step. So step 1 comes first. Results: `npu/ktrace/README.md` on that branch.
1. **Vectorized output conversion** (fp32 -> bf16, 16 values per instruction instead of a scalar loop). Smallest
   change; matters most at K = 512. Also sets up this folder's harness and the comparison against the default.
   Experiment `experimental/gemm_bfp16w_vconv/` (copy of `kernels/gemm_bfp16w`). The only change, in
   `f32_to_bf16_mn_impl` (`mm_bf16_x_bfp16.cc`):

   ```cpp
   // now (mlir-air example): one value at a time, ~6 cycles each (extract, whole-register vconv, insert)
   for (unsigned i = 0; i < NTOT; i += VW) {             // VW = 16
       aie::vector<float, VW> v = aie::load_v<VW>(src + i);
       aie::vector<bfloat16, VW> vb;
       for (unsigned j = 0; j < VW; j++)
           vb[j] = (bfloat16)v[j];
       aie::store_v(dst + i, vb);
   }
   // proposed: one conversion for 16 values
   for (unsigned i = 0; i < NTOT; i += VW) {
       aie::accum<accfloat, VW> acc;
       acc.from_vector(aie::load_v<VW>(src + i));
       aie::store_v(dst + i, acc.template to_vector<bfloat16>());
   }
   ```

   - Same pattern as other mlir-air examples (`dequant_awq/dequant.cc:67`, `matrix_vector_multiplication/int4_awq/
     mv_int4_bf16.cc`). The scalar loop already uses the same hardware conversion (`vconv.bf16.fp32`) and rounding mode
     (conv_even), one value at a time, so the output should be **bit-identical** to the default kernel.
   - Expected: 4,096 / 16 = 256 conversions per tile, a few hundred cycles instead of 24,840; conversion 54% -> ~1-2%
     of core time; K = 512 GEMMs (fc1, crf, wqkv, out_proj, upsample: 7.2 s of NPU kernel time) roughly 2x faster;
     ~3.5-4 s off the 37 s (estimate).
   - Steps:
     a. copy the kernel, change the function, record it in `NOTES.md` / `UPSTREAM.md`;
     b. harness: all 5 default shapes at the default tiles, herd 8x4: output bit-identical to the default kernel, then
        time both side by side;
     c. ktrace: confirm the conversion share drops and get the new breakdown (the multiply should then dominate);
        needs `microkernel-profiler` merged into this branch first;
     d. slorado 50 reads with only `OPENFISH_NPU_GEMM_ARTIFACTS` pointed at the experiment's kernels
        (`~/p0/exp/gemm_bfp16w_vconv/artifacts/`): basecalls identical, ~37 -> ~33 s expected;
     e. if it wins: promote to `kernels/gemm_bfp16w`, rebuild `gemm_bfp16w_tuned`, update the default.
   - Related: conv's native kernel (`kernels/gemm_bf16/mm_aie2p.cc`, e.g. `f32_to_bf16_bias_mn`) has the same scalar
     per-value loop; the same fix may help conv's 5.5 s (ktrace of conv would confirm).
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
| gemm_bfp16w_vconv | vectorized fp32 -> bf16 output conversion in the bfp16w GEMM (step 1) | **win 12-24**: bit-identical, GEMMs 1.09-1.63x, slorado 37.2 -> 35.9 s; not promoted yet |
| gemm_bf16_convpad | conv's native GEMM built at the real conv K and N instead of padding to 256 / 512 (step 2) | **win 12-24**: conv 4.5x, slorado 37.2 -> 32.4 s; both experiments 29.7 s, basecalls identical; not promoted yet |
