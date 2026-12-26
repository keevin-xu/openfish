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
| gemm_bfp16w_vconv | vectorized fp32 -> bf16 output conversion in the bfp16w GEMM (step 1) | **promoted 12-24**: bit-identical, GEMMs 1.09-1.63x, slorado 37.2 -> 35.9 s |
| gemm_bf16_convpad | conv's native GEMM built at the real conv K and N instead of padding to 256 / 512 (step 2) | **promoted 12-24**: conv 4.5x, slorado 37.2 -> 32.4 s; both experiments 29.7 s, basecalls identical |
| gemm_bfp16w_aonce | step 4 (microkernel part): convert each call's A tile to bfp16 once into an L1 scratch | **rejected 12-24**: bit-identical but 0.55-0.62x (the in-loop conversions were already hidden in VLIW slots) |
| gemm_bfp16w_silu | step 5: fc1 + silu_mul in one GEMM (silu_mul epilogue, fc1 weight rows interleaved per 32) | **promoted 12-24 (R45)**: bit-identical, slorado 29.6 -> 25.0 s |
| rope_rows | A: rope with blocks of 32 rows per DMA / call, 262,144 rows per launch (LUT repeated by nn_npu) | **promoted 12-24 (R47)**: bit-identical, rope 9,216 -> 288 launches, slorado 25.1 -> 22.7 s |
| add_rmsnorm | B: deepnorm residual (axpy) + rmsnorm in one DSL kernel | **works 12-24 (R49)**, kernel only: bit-identical to axpy + rmsnorm with x and y interleaved per row on one channel (the earlier wrong output was my design: 3 input flows per core > 2 channels); kernel 1.18x faster at 8,192 rows per launch (1,231 vs ~1,450 us / 8,192 rows); blocks of rows per transfer slower (1,313 us at 4) or do not fit; not in slorado yet |
| gemm_bfp16w_l2pp | C: double-buffered L2 staging (two A/B sets, K-chunk loop unrolled) | **dropped 12-24**: the compiler already double-buffers L2 and L1 in the default GEMMs (two slabs per memtile / core in aie.air.mlir); the manual version runs out of shim DMA channels |
| gemm_bfp16w_rope | D: wqkv + rope (rope as the drain's epilogue, cos/sin table as a 4th input) | **blocked 12-24**: the extra input stream does not fit the shim DMA channels (12 of 16 already used; a 9th logical shim tile), and the one layout that fits crashes aircc (air-to-aie assertion) |
| gemm_bfp16w_ropea | D, second design: rope table carried in A (64 extra K columns + a skip step), zero-weight K chunks in B marked 1 / 2 / 3 (rotate / plain / skip) | **promoted 12-24 (R52)**: bit-identical to wqkv -> rope (ROPE_ROUNDING floor); kernel 1.24x vs wqkv + rope; slorado 22.7 -> 21.6 s, basecalls identical |
| gemm_bfp16w_ares | G: A rows resident in L2 across column blocks (up to 6 per segment) | **promoted 12-25 (R54)**: bit-identical, fc1 1.18x / wqkv 1.24x / crf 1.33x / upsample 1.19x; slorado 21.57 -> 20.68 s |
| add_rmsnorm_cc | H + B: fused residual + rmsnorm, hand-written microkernel, integrated (op `addrmsnorm`) | **promoted 12-25 (R56)**: bit-identical, kernel 2.0x vs axpy + rmsnorm; slorado 20.68 -> 18.67 s (R55), basecalls identical |
| gemm_bfp16w_pa | I (part 1): fc1's epilogue writes fc2's packed bfp16 A tiles; fc2 reads them (A / B in block pairs) | **works 12-25 (R58)**: fc2 output bit-identical; fc1 1.09x, fc2 1.47x; slorado ff 5.51 -> 4.71 s, basecalls identical; **promoted 12-25 (R59)** |
| launch_overhead | plan for taking the CPU out from between launches after L1: 1 bigger launches, 2a runlist, 2b multi-launch ELF, 3 pipelining, 4 XRT-owned memory, 5 no guard / sync on NPU -> NPU buffers (`launch_overhead/README.md`) | **step 1 done 12-25 (R61)**: probe `launch_queue_test`: cached runs with all launches of a call in flight are bit-identical and reach kernel time (fc1 -> fc2 112.4 -> 89.8 ms per call, norm 16.6 -> 13.1 ms); runlists add nothing. **Step 2 (R62)**: `OPENFISH_NPU_INFLIGHT=1` (+ `OPENFISH_NPU_CHAIN=1`) in nn_npu: basecalls 50/50 identical, slorado 18.63 -> 16.76 s (ff −0.86, norms −0.46, conv −0.29, wqkv −0.23); **promoted 12-25 (R63, 16.77 s)**. Approach 5 (R64): `OPENFISH_NPU_BO_SYNC=0` (+ `OPENFISH_NPU_GUARD=0`) safe (stress 34k launches under iGPU load: 0 stale / 0 wrong; basecalls identical) but no measurable gain; not promoted |

## Promoted to the default — 2026-12-24 (steps 1 and 2; R42 results, R43 promotion)

New default: **29.6 s** inference on 50 reads (was 37.2 s), basecalls 50/50 identical to the old default
(`~/custom-profiling-logs/2026-12-24_114901_default_check_2026-12-24/`; slorado e12d053, openfish 225a10b, binary
`~/p0/bin/default/slorado-rocm-npu` 0268695c; branch npu-exp-microkernels — npu-adapting still has the 37 s default).

What changed:

| what | where | before -> after |
|---|---|---|
| bfp16w output conversion vectorized (from `gemm_bfp16w_vconv`) | `kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc` (`f32_to_bf16_mn_impl`) | per-value loop -> 16 values per `to_vector<bfloat16>()` |
| default bfp16w kernel set rebuilt with it | `artifacts/gemm_bfp16w_tuned/` (server) | same M / tiles, new ELFs |
| conv GEMMs at the real K / N (from `gemm_bf16_convpad`) | `kernels/gemm_bf16/build_artifact.py` (--tile-n / --herd-n / --tile-k-l2), `build_artifacts.sh` (conv set) | new folder `artifacts/gemm_native_conv/` (server): 32x64, 320x64, 576x128, 1152x128, 640x512 |
| slorado pads conv's im2col GEMM to the new sizes | `thirdparty/dorado/CRFModel.cpp` (`OPENFISH_NPU_CONV_PAD_K/_N`, defaults 256 / 512) | default.env sets 32 / 64 |
| default settings | `configs/default.env` | `OPENFISH_NPU_GEMM_ARTIFACTS_CONV=$ART/gemm_native_conv`, `OPENFISH_NPU_CONV_PAD_K=32`, `OPENFISH_NPU_CONV_PAD_N=64` |
| default binaries rebuilt at slorado e12d053 | `~/p0/bin/default/` (server) | rocm-npu 4d13c701 -> 0268695c (trace 56626935, cpu c8e49e21) |
| ktrace | `ktrace/ktrace.py` (conv kernel = the real-size set, ops conv1-5; the old set as `--kernel gemm_bf16_padded`), `check_untraced_identical.sh` (compares against a marker-stripped copy of the current source; PASS at all 6 tile settings) | |

Rollback: the old kernel set is in `~/p0/artifacts-backup/2026-12-23/gemm_bfp16w_tuned/`, the old binaries in
`~/p0/bin/default-2026-12-23/`; the old conv set `artifacts/gemm_native/` is untouched. Restore those and set
`OPENFISH_NPU_GEMM_ARTIFACTS_CONV=$ART/gemm_native OPENFISH_NPU_CONV_PAD_K=256 OPENFISH_NPU_CONV_PAD_N=512`.
`artifacts/gemm_bfp16w/` (the non-tuned set, not used by the default) still holds ELFs built before the change.

## Steps 4-6 from the 29.6 s default — 2026-12-24 (R44)

| step | what was done | result |
|---|---|---|
| 4 bfp16 activations | microkernel part only: `gemm_bfp16w_aonce` (A converted once per call) | rejected: 0.55-0.62x, bit-identical. Packed activations from the producer (fewer bytes moved) not attempted: needs a bfp16 packer in front of every GEMM and a packed-A layout in the design; the traces point at the design's serial L2 loads (`for k2 in air.sequential`) as the likelier cause of the waiting |
| 5 fused epilogues | fc1 + silu_mul: `gemm_bfp16w_silu` + nn_npu `out_n` + TxModel fused path | **25.0 s** (from 29.6), basecalls identical. wqkv + rope not done (needs the rope LUT as a second GEMM input) |
| 6 conv's multiply | conv on the iGPU (`OPENFISH_NPU_OPS` without conv) instead of a new NPU multiply | **27.0 s** (from 29.6), conv stage 2.3 -> 0.19 s; basecalls differ (fp16 iGPU conv): median 0.971264 (default 0.968647, iGPU-only 0.978155), mean 0.9394 (0.9359). Compensated bfp16 not attempted: the conv inputs are not in the dumps, and the iGPU already does conv in 0.19 s |

## Promoted to the default — 2026-12-24 (step 5, fc1 + silu_mul; R45)

Branch npu-exp-microkernels, slorado e34b41d / openfish d0fd3d1. Check run with nothing set
(`~/custom-profiling-logs/2026-12-24_151217_default_check_r45/`): basecalls **50/50 identical** to the R43 default;
inference 26.73 s. R44 measured the same binary and kernel at 25.00 s: every stage the change touches matches R44
(ff 6.12 vs 6.11 s, fc1 kernel 3.14 vs 3.14 s), and the whole gap is conv's "host in" (2.29 vs 0.76 s, waiting on the
iGPU at the start of the run, while another user's process was running). Treat 25.0 s as the default's number until
a quiet re-run says otherwise.

| what | where | before -> after |
|---|---|---|
| fused epilogue in the main kernel | `kernels/gemm_bfp16w/`: `build_module(..., epilogue="silu_mul")`, `f32_silu_mul_to_bf16_mn` under `#ifdef OPENFISH_EPILOGUE_SILU_MUL`, Makefile `KERNEL_DEFS`, `build_artifact.py --epilogue silu_mul` | the plain kernel's object and MLIR module are identical to before the change (compared on the server; ELFs are not byte-reproducible, two builds of the same source differ in ~50 bytes); the fused object and module are identical to `experimental/gemm_bfp16w_silu`'s |
| fused fc1 kernel | `artifacts/gemm_bfp16w_silu/` (server; `build_artifacts.sh`, `SILU=0` skips it) | new folder, 1 ELF (512x4096, out_n 2048) |
| default settings | `configs/default.env` | `OPENFISH_NPU_GEMM_ARTIFACTS_FC1=$ART/gemm_bfp16w_silu`; silu_mul stays in OPS (unused while fc1 is fused) |
| default binaries rebuilt at slorado e34b41d | `~/p0/bin/default/` | rocm-npu 0268695c -> 344bbd36 (= the R44 exp-silu binary), trace 939b8ace, cpu 85ce70cb |

Rollback: unset the fused kernel (`OPENFISH_NPU_GEMM_ARTIFACTS_FC1=` empty, or remove the line) and fc1 goes back to
the tuned kernel and the separate silu_mul. The new binary runs the old path unchanged (R44: 29.92 s, identical).
Old binaries: `~/p0/bin/default-2026-12-24-r43/`.


## What is left after step 5 — 2026-12-24

Where the 25.0 s goes (R44 / R45 stage timers and `[nn_npu]` stats; kernel = NPU time, host = in + out):

| stage | s | inside |
|---|---|---|
| sdp_attn (iGPU) | 5.6 | mostly casts and elementwise on the iGPU (R31: attention math 0.48 s of 5.5); mask is a bidirectional window, registry FlashAttention is causal |
| ff | 6.1 | fc1 + silu_mul fused 3.14 kernel, fc2 1.13 kernel, host ~1.8 |
| rotary_emb | 3.8 | rope kernel 2.45 s in **9,216 launches** (0.27 ms each, 8,192 rows x 64), host 1.3 |
| norm1 + norm2 | 3.5 | rmsnorm 1.34 + residual 0.73 kernel (1,152 launches each), host ~1.3 |
| conv_stack | 2.3 | conv 1.21 kernel, host 0.8 (iGPU instead: 0.19 s, step 6) |
| wqkv / out_proj / crf | 1.9 / 0.9 / 0.65 | bfp16w GEMMs |

The GEMMs' multiply loop is close to done: 4 `vmac` in 6 bundles per K step, conversion vectorized, A-once rejected.
What the GEMMs still lose is 34-38% of core cycles waiting for data, which is the design (L2 loads), not the
microkernel. The rest of the NPU time is small ops that run many launches. Candidates, most promising first
(savings are estimates, not measured):

| # | change | kind | est. saving | notes |
|---|---|---|---|---|
| A | rope with more rows per launch (9,216 -> ~1,152 launches) | tiling, existing kernel | 1.5-2.5 s | cheapest; the kernel is launch-bound (0.27 ms for 0.5 M values) |
| B | fused residual add + rmsnorm (`norm(x + a*r)` in one launch) | new small kernel | 1-1.5 s | residual op and its copies disappear; same rows-per-launch question as A |
| C | GEMM design: overlap the next L2 load with the current K chunk's multiply | design (`.py`), our kernel | 1-1.5 s | targets the 34-38% waiting in fc1/fc2/wqkv/out_proj/crf (~6 s of kernel) |
| D | wqkv + rope fused (rope as the wqkv epilogue, cos/sin table as a 2nd input) | epilogue, like step 5 | up to ~3 s | removes the rope op entirely; overlaps with A (do A first) |
| E | fc2 reads bfp16 activations written by the fused fc1 epilogue | epilogue + bfp16 x bfp16 | 0.3-0.5 s | step 4b made cheap: fc2's producer is now our kernel; may stay bit-identical if the rounding matches |
| F | conv on the iGPU | setting | ~2 s | decision (accuracy changes, op leaves the NPU); measured in step 6 |

Not NPU kernel work but large: sdp_attn's iGPU casts (5.6 s) and running iGPU and NPU work at the same time (they
never overlap today).

## A and B from the 25 s default — 2026-12-24 (R46)

Reference: the R45 default measured with the experiment binary at default settings, 25.06 s (basecalls identical to
R45; this also settles the R45 check's 26.7 s as noise).

| item | what was done | result |
|---|---|---|
| A rope rows per launch | `rope_rows`: a block-of-rows rope microkernel (32 rows per DMA and call instead of 1), 262,144 rows per launch, nn_npu repeats the 8,192-row LUT (`lut_rows`), selected by `OPENFISH_NPU_ARTIFACTS_ROPE` | **22.87 s** (from 25.06), basecalls 50/50 identical; standalone 259 -> 52 us per 8,192 rows (bit-identical); rotary_emb 3.87 -> 1.50 s; peak RAM 1.70 -> 1.49 GB |
| B residual + rmsnorm | `add_rmsnorm` DSL kernel (axpy's fma + weighted_rms_norm) | **blocked**: output wrong whenever a row iteration loads two input rows (one load is correct); 8,192 rows per launch does not compile (DMA repeat 511 > 255); 3 input streams per core exceed the shim channels; and no variant was faster than the two kernels it replaces. Details and ways on in `add_rmsnorm/NOTES.md` |


## Promoted to the default — 2026-12-24 (A, rope_rows; R47)

Branch npu-exp-microkernels, slorado ee5f69e / openfish 0b4d997. Check run with nothing set
(`~/custom-profiling-logs/2026-12-24_202950_default_check_r47/`): basecalls **50/50 identical** to R45; inference
**22.73 s** (R45 quiet: 25.06 s), wall 23.42 s, rotary_emb 1.53 s, peak RAM 1.49 GB.

| what | where | before -> after |
|---|---|---|
| block-of-rows rope design | `kernels/rope/`: `rope_rows.cc`, `rope_rows.py` (copied unchanged from `experimental/rope_rows`), Makefile `KERNEL_SRC` (default `rope_halfsplit.cc`), `build_artifact.py --rows-per-dma / --lut-rows` | upstream files and the default rope build unchanged; on the server the new kernel object and MLIR (air.mlir, placed / aie / npu) are identical to the experiment's |
| default rope kernel | `artifacts/rope_rows/` (server; `build_artifacts.sh`, `ROPE_ROWS=0` skips it) | new folder, 1 ELF (rope_d64, m 262,144, rows_per_dma 32, lut_rows 8,192; 3c9754dd) |
| nn_npu | per-op folder `OPENFISH_NPU_ARTIFACTS_<OP>`, LUT period from manifest `lut_rows` (openfish 820f89a, R46) | default path unchanged without the setting |
| default settings | `configs/default.env` | `OPENFISH_NPU_ARTIFACTS_ROPE=$ART/rope_rows` |
| default binaries rebuilt at slorado ee5f69e | `~/p0/bin/default/` | rocm-npu 344bbd36 -> de2c04e0 (= the R46 exp-rope binary), trace 73690f3e, cpu 85ce70cb (unchanged) |

Rollback: `OPENFISH_NPU_ARTIFACTS_ROPE=` (empty) goes back to `artifacts/rope_d64.elf` (8,192 rows, upstream design);
R46 measured that path with this binary at 25.06 s, identical. Old binaries: `~/p0/bin/default-2026-12-24-r45/`.

## C and D from the 22.7 s default — 2026-12-24 (R48)

| item | what was done | result |
|---|---|---|
| C GEMM L2 load overlap | `gemm_bfp16w_l2pp`: two L2 A/B sets, K-chunk loop unrolled | **dropped**: the compiled default GEMMs already have two L2 slabs per memtile and two L1 tiles per core (aie.air.mlir), i.e. mlir-air already double-buffers both levels. The manual version runs out of shim DMA channels. The 34-38% waiting is more likely L2 -> L1 stream bandwidth (an 8 KB A tile per 64-deep K step); the lever is fewer bytes per multiply (item E), not overlap |
| D wqkv + rope | `gemm_bfp16w_rope`: rope in the drain (default conversion, then the rope kernel's ops), LUT input per 256-column slab (identity for v), `check.py` vs default wqkv -> rope | **blocked**, never compiled: 4 layouts tried (per-row split, 4 slabs, reordered, pinned to columns 4-7 with a per-row branch). The wqkv design already uses 12 of 16 shim input channels and the LUT stream lands on a 9th logical shim tile; the pinned layout crashes aircc. Way on: the LUT as 64 extra K columns of A (details in `gemm_bfp16w_rope/NOTES.md`) |

No slorado runs for C or D (nothing compiled to run). The default stays R47 (22.7 s).

## B retried — 2026-12-24 (R49)

The "blocked" verdict on B was wrong: the cause was the design, not the compiler. A core has 2 input DMA channels;
v1 used 3 input transfers per core (weight, x, y) and aircc fell back to packet-switched channels, which gave the
wrong output. Sending the weight ahead of x on x's channel (v2) fails differently: the core side lowers all gets of
a channel into one repeating ring of buffer descriptors, so a one-off get cannot share a channel with per-row gets.
v3 interleaves x and y per row ([x_row | y_row], one transfer) with the weight alone on the other channel:
**bit-identical** to axpy + rmsnorm on real norm1 / norm2 data, kernel time equal (1,463 vs 1,466 us per 8,192
rows). Details in `add_rmsnorm/NOTES.md`. Not integrated into slorado; the gain there would be the second op and its
intermediate copies.

Blocks of rows for B (R50): no gain. v3 (one interleaved row per transfer) at 8,192 rows per launch is the best:
1,231 us per 8,192 rows vs ~1,450 for axpy + rmsnorm (1.18x), bit-identical. 4 rows per transfer: 1,313 us; 8-16:
program memory overflow; 32: L1 overflow. B's rows are 512 values (rope's 64), so the transfer cost is already
amortized and the per-row math is the limit. Also corrected: the R49 note that ping-pong was ruled out rested on a
test the check script did not apply; redone, ping-pong really off is still wrong, so the cause is the 3 input flows.

## D retried — 2026-12-24 (R51)

The first D design was wrong for the hardware: the table was a 3rd input flow into every core (A and B use both core
input channels) and a 13th shim stream. `gemm_bfp16w_ropea` carries the table in A instead (A' = [x | table row |
64 zeros]), with B's two extra zero-weight K chunks marked through their bfp16 exponent bytes (1 rotate, 2 plain, 3
skip; real weights never pack to these). The marked step skips the multiply and copies the table tile for the drain.
Streams and shim allocations are the default wqkv's. An odd K-step count overflows L1 (the ping-pong allocates a 3rd
A / B tile), hence the skip step. Result: **bit-identical** to wqkv -> rope on real data with the rope rounding at
floor, 4.59 ms vs 5.69 ms per 16,384 rows (1.24x). Projected in slorado ~1.0-1.2 s (rotary_emb's 1.53 s, minus wqkv
+17% and a strided x copy), unmeasured; not integrated.

## Promoted to the default — 2026-12-24 (D, wqkv + rope; R52)

Branch npu-exp-microkernels, slorado 16920aa / openfish 235574c. Check run with nothing set
(`~/custom-profiling-logs/2026-12-24_214228_default_check_r52/`): basecalls **50/50 identical** to R47; inference
**21.57 s** (R47 22.73 s), wall 22.37 s. rotary_emb 1.530 -> 0.000 s; the wqkv stage ("mm") 1.914 -> 2.220 s
(kernel 1.027 -> 1.190 s, host in 0.355 -> 0.382 s: the strided copy of x into A' costs ~0.03 s). Peak RAM 1.49 ->
1.70 GB (not explained; the new host buffers are tens of MB).

| what | where | before -> after |
|---|---|---|
| rope epilogue in the main kernel | `kernels/gemm_bfp16w`: `build_module(..., epilogue="rope_a")`, `matmul_bf16_x_bfp16_lut_f32` + `f32_rope_to_bf16_mn` under `#ifdef OPENFISH_EPILOGUE_ROPE_A`, `build_artifact.py --epilogue rope_a` (kernel K = K + 128, manifest k_ext / lut_rows / rope_cols) | plain wqkv kernel's object and air.mlir identical to before (server); the rope_a object identical to the experiment's |
| fused wqkv kernel | `artifacts/gemm_bfp16w_ropea/` (server; `build_artifacts.sh`, `ROPEA=0` skips it) | new folder, 1 ELF (m 32,768, tiles 64/64/64/128; 04d20e0e) |
| nn_npu | weights packed at k_ext with the marked chunks (1 rotate / 2 plain / 3 skip); A' shared buffer [m, 640] with the table columns written once; x rows by `hip_copy_2d_async`; `npu_gemm_rope_rows` / `npu_gemm_set_rope_table` (openfish_ C API) | default path unchanged without the manifest |
| iGPU helpers | `nn_hip.c`: `hip_copy_2d_async`, `hip_memset_2d_async` | new |
| TxModel | `npu_wqkv_rope_fused` (HAVE_NPU): hands nn_npu SUP's [T, 64] table, sets `qkv_rotated` (rotary_emb skipped) | |
| default settings | `configs/default.env` | `OPENFISH_NPU_GEMM_ARTIFACTS_WQKV=$ART/gemm_bfp16w_ropea`; rope stays in OPS (unused while wqkv is fused) |
| default binaries rebuilt at slorado 16920aa | `~/p0/bin/default/` | rocm-npu de2c04e0 -> 801f58b8, trace c68dc862, cpu aff6fe78 |

Rollback: `OPENFISH_NPU_GEMM_ARTIFACTS_WQKV=` (empty) or remove the line: wqkv goes back to the tuned kernel and rope
runs again. Old binaries: `~/p0/bin/default-2026-12-24-r47/`.

## NPU-side candidates after the 21.6 s default — 2026-12-24 (after R52)

Where the NPU time goes in R52 (`[nn_npu]` stats, kernel s / launches): fc1 + silu_mul 3.13 / 144, rmsnorm 1.27 /
1,152, conv 1.26 / 288, wqkv + rope 1.19 / 144, fc2 1.13 / 144, residual 0.71 / 1,152, out_proj 0.36 / 72, crf 0.34 /
16, upsample 0.04 / 8; ~9.4 s of kernel. Continues the A-F list above (E and F still open). Savings are estimates, not
measured; G and I overlap.

| # | change | kind | est. saving | notes |
|---|---|---|---|---|
| G | GEMMs read less from memory: for the K = 512 GEMMs (fc1, wqkv, out_proj, crf, upsample) keep the segment's A rows in L2 while sweeping all N blocks, instead of reloading A for every N block | design (`.py`), our kernel | 1-2 s | The launch grid is (M blocks, N blocks) and each segment loads its own A and B slabs (`matmul_bf16_x_bfp16.py:262-330`), so A is re-read N / l2_n times and B M / l2_m times. On paper one fc1 launch moves ~0.7-0.8 GB in 21.7 ms (~32-38 GB/s), about what axpy reaches (24 MB in 0.61 ms, ~39 GB/s), which fits the 34-38% waiting; wqkv also got 16% slower in R52 when its A grew 25%. A slab per memtile at K = 512: ~64 KB, fits. Not the same as C (C was double-buffering, which the compiler already does). Confirm the bandwidth reading first (ktrace shim vs memtile waits, or the variant itself) |
| H | Fused residual + rmsnorm with a hand-written C++ microkernel (B's design, `rope_rows.cc`-style 16-lane ops) | new microkernel + B | 1.2-1.8 s | B found the per-row math (~1.2 us per row per core, DSL-generated, half copies) is the limit, not transfers. With cheap math the kernel becomes memory-bound: ~0.6 ms per 8,192 rows (24 MB at ~39 GB/s) vs 1.23 (B v3) / ~1.45 (axpy + rmsnorm today); kernel 1.98 -> ~0.7 s, plus B's removed copies (~0.55 s) |
| I | bfp16 activations into the GEMMs from our own producers (E generalized): fc1's epilogue packs for fc2 (E), the H kernel packs for wqkv and fc1 | epilogue / microkernel + packed-A GEMM layout | 0.5-1 s | A bytes x 0.56 and no in-kernel A conversion; can stay bit-identical if the packing rounding matches the in-kernel conversion. Pays only if G's bandwidth reading holds |
| J | conv: im2col inside the kernel (and/or wider tiles for the narrow N = 64 / 128 GEMMs) | design + microkernel | 0.4-0.8 s | 1.26 s in 288 launches (4.4 ms each); the im2col'd A is several times the conv input, so the kernel reads far more than it needs. ktrace per conv layer first |
| K | GEMM inner loop: 4 `vmac` in 6 bundles per K step | microkernel | later | Matters only once G makes the GEMMs compute-bound |
| L | Chain NPU buffers: one op's output shared buffer is the next op's input (fc1 -> fc2, out_proj -> residual -> rmsnorm), so the iGPU copy between them disappears | nn_npu plumbing (NPU host side) + TxModel hooks; kernels unchanged | 1.5-3 s of the ~4.8 s of copies | does not make the NPU faster; should stay bit-identical. Added 2026-12-25 |
| M | sdp_attn cleanup: drop the casts and layout copies around the attention call (R31: attention math 0.48 s of 5.5) | iGPU (torch); NPU part only if wqkv's drain writes q / k / v split per head | 2-4 s | needs a profiled run first; removing casts may change numerics slightly. Added 2026-12-25 |
| Z | iGPU and NPU at the same time: split each batch in two, sdp_attn on one half while the NPU does ff on the other | TxModel / scheduling | up to ~5 s (capped by sdp_attn) | **last**, after the NPU-side work (it changes the timings the rest is measured against); letters before Z are free for items added in between. Added 2026-12-25 |

Suggested order: G first (largest, and its result decides I), H independent of it; Z last.
G status: **promoted 2026-12-25 (R54, 20.68 s)**, see the section below. Follow-up (R57): the 8+ block limit was the 6-bit memtile lock (blocks x K steps <= 63); 8 blocks with tile_k_l1 128 run bit-identical but only 2-5% faster for fc1 / crf (~0.05 s), 16 blocks hit the 48-block memtile DMA limit. Not promoted (`gemm_bfp16w_ares/NOTES.md`).

## Promoted to the default — 2026-12-25 (G, resident A; R54)

Check run with nothing set (`~/custom-profiling-logs/2026-12-25_042633_default_check_r54/`): basecalls **50/50
identical** to R52; inference **20.68 s** (R52 21.57 s), wall 22.20 s. Kernel s R52 -> R54: fc1 3.131 -> 2.707, wqkv
1.190 -> 0.967, crf 0.339 -> 0.259, upsample 0.043 -> 0.038 (fc2 / out_proj unchanged kernels, 1.135 / 0.359); stage s:
ff 6.08 -> 5.67, wqkv ("mm") 2.22 -> 1.95, crf 0.65 -> 0.58; others within noise. Peak RAM 1.80 GB (1.70).

| what | where | before -> after |
|---|---|---|
| resident-A schedule | `kernels/gemm_bfp16w/matmul_bf16_x_bfp16.py` `build_module(..., a_resident, n_per_seg)`; `build_artifact.py --a-resident [--n-per-seg 6]` (tile_k_l2 = the kernel's K, manifest a_resident / n_per_seg) | non-resident IR identical to before for plain / silu / rope_a / fc2 (server); microkernel unchanged |
| kernels | `artifacts/gemm_bfp16w_ares/` (crf be45b630, upsample 1828f2f7), `gemm_bfp16w_silu_ares/` (fc1 074bd67f), `gemm_bfp16w_ropea_ares/` (wqkv 0c00a2c8, 6 blocks / segment); `build_artifacts.sh` (`ARES=0` skips) | new folders; the old ones untouched |
| default settings | `configs/default.env` | `_FC1 -> gemm_bfp16w_silu_ares`, `_WQKV -> gemm_bfp16w_ropea_ares`, new `_CRF` / `_UPSAMPLE -> gemm_bfp16w_ares` |
| binaries | none: no C++ change (same args, layouts and manifest fields nn_npu reads) | `~/p0/bin/default` unchanged (rocm-npu 801f58b8) |

Rope_a with resident A (before promotion, `gemm_bfp16w_ares/check.py --cases ropea_1536`): bit-identical to the
default rope_a kernel, 8.60 -> 6.96 ms per launch. Limit: 8+ column blocks per segment hang with the installed
mlir-air; fc1 / crf run 4 blocks per segment (grid 4), so A is still read 4x at N = 4,096.
Rollback: set `OPENFISH_NPU_GEMM_ARTIFACTS_FC1=$ART/gemm_bfp16w_silu`, `_WQKV=$ART/gemm_bfp16w_ropea`, and `_CRF=` /
`_UPSAMPLE=` empty (back to gemm_bfp16w_tuned).

## H + B — 2026-12-25 (R55, not promoted)

`experimental/add_rmsnorm_cc`: B's v3 data movement with the per-row math in a C++ microkernel that repeats the DSL
kernels' arithmetic (read from their lowered IR: floor rounding, mac, exact squares, lane tree, invsqrt). Bit-identical
to axpy + rmsnorm on real L0 data; 1,464 -> 729 us per 8,192 rows (2.0x; data movement alone ~515 us). The first C++
version (one row at a time) was no faster than the DSL (1,252 us): unpipelined loops and a library-call multiply;
rows in groups of 4 with the row loops unrolled fixed it.
Integrated: nn_npu op `addrmsnorm` (XY rows written by two strided iGPU copies), TxModel `run_norm` hook (HAVE_NPU),
off unless `addrmsnorm` is in OPENFISH_NPU_OPS. slorado with it (`2026-12-25_044126_exp-addrmsnorm_50_rerun`): basecalls
**50/50 identical** to R54, inference **18.67 s** (20.68), norm1 + norm2 3.36 -> 1.91 s. Details and the confounded
first run: `add_rmsnorm_cc/NOTES.md`.
Promotion would be: the kernel into `kernels/` + `build_artifacts.sh`, `addrmsnorm` in default.env's OPS, and the
default binaries rebuilt (they predate the TxModel hook).

## Promoted to the default — 2026-12-25 (H + B, fused residual + rmsnorm; R56)

| what | where | before -> after |
|---|---|---|
| kernel | `kernels/add_rmsnorm/` (add_rmsnorm.cc, add_rmsnorm_cc.py, Makefile copied unchanged from experimental/add_rmsnorm_cc; build_artifact.py import path only; build_artifacts.sh) | object identical to the experiment's (server) |
| artifact | `artifacts/addrmsnorm_n512.{elf,json}` (8e4cbcbf; m 8192, 8 rows per DMA, alpha bits 0x401d) | new |
| nn_npu / TxModel | op `addrmsnorm` (`addrmsnorm_npu_dev_bf16`), TxModel `run_norm` hook (HAVE_NPU) — committed with R55 (slorado d8af539) | off unless in OPS |
| default settings | `configs/default.env` | `addrmsnorm` added to OPENFISH_NPU_OPS (rmsnorm / residual stay listed, no longer run) |
| binaries | `~/p0/bin/default/` rebuilt at slorado 85130a1 | rocm-npu 801f58b8 -> f93f5141 (= the R55 experiment binary), trace d766bb64, cpu 071b7016; old in `~/p0/bin/default-2026-12-25-r54/` |

Check run with nothing set (`~/custom-profiling-logs/2026-12-25_044655_default_check_r56/`): basecalls **50/50
identical** to R54; inference **20.00 s**, wall 22.24 s; norm1 1.07, norm2 1.00 s; every NPU kernel as in R55 (fc1
2.69, addrmsnorm 0.92, wqkv 0.97 s). The 1.3 s over R55's re-run (18.67 s, same binary) is iGPU copies only (wqkv host in
0.84 vs ~0.40 s, conv host in 0.98 vs 0.78 s): the iGPU started cold (9 W at the start vs 28 W in R55's back-to-back
re-run), and a root `nessus-agent` scan was running (~33% CPU). Compare stage kernels, not only the total.
Rollback: remove `addrmsnorm` from OPENFISH_NPU_OPS (the R54 path runs again with the same binary).

## I, part 1 — fc1 -> fc2 with packed bfp16 activations — 2026-12-25 (R58; promoted R59, see below)

`experimental/gemm_bfp16w_pa`: fc1's silu drain applies fc2's own bf16 -> bfp16 conversion and writes fc2's L1 A tile
order (the memtile assembles 4 cores' pieces into one 9 KB tile); fc2 pops A blocks instead of converting. fc2's output
is bit-identical to today's chain. A first fc2 loop on four block streams spilled AIE2P's two stream registers (0.74x);
with A row-block pairs and B column-block pairs (one stream each) fc2 is 1.47x, fc1 1.09x (7.85 / 18.75 -> 5.33 / 17.26
ms per launch). Integrated: nn_npu manifest flags pack_out / a_bfp16 / b_pairs (byte rows, pair-order weights,
openfish_npu_gemm_packed), TxModel GatedMLP hook (HAVE_NPU). slorado (`2026-12-25_052042_exp-pa_50`): basecalls
**50/50 identical**, ff 5.51 -> 4.71 s. Details: `gemm_bfp16w_pa/NOTES.md`. Part 2 of I (the fused norm writing
bfp16 for wqkv / fc1) not started.
Promotion would be: the two kernel options into `kernels/gemm_bfp16w` (build_artifact.py + build_artifacts.sh), new
artifact folders for fc1 / fc2, default.env _FC1 / _FC2, and the default binaries rebuilt (they predate the nn_npu /
TxModel changes).

## Promoted to the default — 2026-12-25 (I part 1, packed fc1 -> fc2; R59)

- `kernels/gemm_bfp16w`: the experiment's design / microkernel / build_artifact.py (options `--epilogue silu_mul_bfp16`,
  `--a-bfp16`); IR of every existing config unchanged (`gemm_bfp16w_pa/ir_same.py`). build_artifacts.sh PA block ->
  `artifacts/gemm_bfp16w_silu_ares_pack` (fc1) and `artifacts/gemm_bfp16w_abfp16` (fc2); default.env `_FC1` / `_FC2`.
- nn_npu: packed kernels run only through `openfish_linear_npu_dev_packed` (TxModel's fc1 -> fc2 pair); the plain path
  exits with a message if handed one (e.g. fc2 dropped from OPENFISH_NPU_OPS: point `_FC1` back at
  `gemm_bfp16w_silu_ares`).
- Check (`2026-12-25_081518_default_check_r59`): basecalls **50/50 identical** to R56; inference 18.63 s; ff 4.72 s
  (R55 5.39). The total hides the gain in a single run (cold-start conv +0.33 s, norm spread +0.19 s).

## L, step 1 — chained NPU buffers — 2026-12-25 (R60, not promoted)

No experiment folder: nn_npu + TxModel, off unless `OPENFISH_NPU_CHAIN=1` (binaries `~/p0/bin/exp-chain`).
- Mechanism (`test/subrange_bo_test.cpp`): HIP exports a sub-range as the whole allocation, so each pool allocation is
  imported once and launches bind XRT sub-buffers `xrt::bo(parent, size, offset)` (bit-identical, ~0.1 us each).
- nn_npu: `npu_shared_alloc` pool; GEMMs and row kernels bind a pool input / output for a launch instead of copying;
  `addrmsnorm_npu_dev_xy` takes the [x | y] rows ready-made. TxModel puts fc1's input cast, the packed fc1 -> fc2
  tensor, fc2 / out_proj outputs and the norm's rows + output in the pool.
- Result (`2026-12-25_082535_exp-chain-l1_50`): basecalls 50/50 identical, every fc1 / fc2 / norm launch in place, but
  stage times within single-run noise of R59 (ff 4.72 -> 4.64 s; norms, out_proj unchanged). A trace shows why: the
  copies were mostly hidden; what remains per launch is BO syncs, the stale-output guard and waits for queued iGPU work,
  and each GEMM call spends 2-5 ms before its first launch (`test/setarg_cost_test.cpp`: set_arg on a GEMM ELF costs
  0.06-0.55 ms even for the same BO; nn_npu sets 5 per call). Ledger R60.
- Possible next steps: cached run objects per argument set (no set_arg in steady state), no guard / BO sync on
  NPU -> NPU pool buffers, then L's copies only where an iGPU op reads.

## Promoted to the default — 2026-12-25 (chain + in-flight launches; R63)

`configs/default.env` now sets `OPENFISH_NPU_CHAIN=1` (L step 1, R60) and `OPENFISH_NPU_INFLIGHT=1` (launch_overhead
step 2, R62). `~/p0/bin/default` was rebuilt at slorado 08068a3 (rocm-npu a0b9804c); the R59 binaries are in
`~/p0/bin/default-2026-12-25-r59/`. Check run `2026-12-25_232615_default_check_r63`: basecalls 50/50 identical to R59,
inference **16.77 s** (R59 18.63 s). Next: approach 5 (launch_overhead/README.md).

## NPU waits for the iGPU — N, O, P, Q (2026-12-25, R66: analysis of the R62 trace, no run)

Every NPU call starts with `hip_sync()` (`hipDeviceSynchronize`, trace span `ph:wait_igpu`), because its input is
usually produced by iGPU work that is queued but not yet run. While the NPU waits, it is idle; while it runs, the CPU is
blocked in the NPU wait, so the iGPU gets nothing new to do. The two devices take turns.

The R62 trace (`2026-12-25_203137_exp-inflight_trace`, same binaries as the R63 default) has 1,141 such waits, **2.08
s** in total. Matching each wait against the iGPU kernels and copies inside it (script
`npu-adapting/9-16-npu-adapting-session/r66_wait_igpu_gaps.py`) splits it into:

- **~1.0 s of one-off stalls**: about 10 waits of 80-210 ms, each the first iGPU copy into a staging buffer `nn_npu`
  has just allocated (`hipExtMallocWithFlags`). The iGPU sits idle until the copy starts.
- **~1.05 s of real iGPU work** the NPU waits for:

| NPU op | iGPU work in its waits | s |
|---|---|---|
| conv | torch im2col, pad and bf16 cast (`direct_copy`) | 0.39 |
| conv | `nn_npu` copy of the input into staging | 0.07 |
| wqkv | copy of the result out of staging for attention (output side) 0.14 + 2-D copy into the rope-extended A rows 0.04 | 0.20 |
| out_proj | staging copy of the attention output (attention itself finished earlier) | 0.16 |
| norm1 + norm2 | torch copies building the `[x \| y]` rows | 0.13 |
| crf, fc1 | copy of the result out of staging (crf, output side), input cast (fc1) | 0.06 |

None of N-Q is Z: N, O and Q remove work, and only P's second option hides work behind the NPU, locally inside conv.
Caveat from R60: removed copies only pay if they are on the critical path. These are measured inside NPU waits, so they
should be, but the end-to-end gain can still come in below the trace number.

| # | change | kind | est. saving | notes |
|---|---|---|---|---|
| N | Producers write straight into NPU-visible pool memory (L extended to the ops it did not cover) | TxModel / CRFModel hooks (`HAVE_NPU`) + nn_npu; kernels unchanged | ~0.4 s | should stay bit-identical |
| O | One-off staging stalls (~10 x ~100 ms at the first use of each new staging buffer) | finding only | - | fix deferred to Y (one arena for the run), far off |
| P | conv's im2col prep: overlap it with the NPU (or remove it, J) | `conv1d_npu` + nn_npu start / wait split | up to 0.39 s | bit-identical; J is the kernel alternative |
| Q | norm `[x \| y]` rows: no torch copies to build them | kernel input change or producers writing into the halves | ~0.13 s | smallest; after N |

Suggested order: N, then P, then Q. O's fix is Y (far off).

### N — producers write straight into NPU-visible memory

L step 1 put the ff and norm hand-offs in `npu_shared_alloc` pool memory, so those NPU launches bind the tensor in place.
The ops it did not cover still go through the in-flight path's call-sized pool staging buffer: the iGPU copies an
ordinary torch input into it before the launches, or copies the result out of it to an ordinary torch tensor after
them (output side: the consumer is an iGPU op). Both copies happen while the NPU is idle. N allocates those tensors in
the pool instead (`npu_shared_cast` / `npu_shared_empty`, wrapped with `torch::from_blob`), so nn_npu binds them in
place and the copy disappears. The tensors stay ordinary torch tensors to TxModel; only where their memory lives changes.

Split of the copies by side (same trace):

| op | copy | side | s | change |
|---|---|---|---|---|
| out_proj | attention output -> staging | input | 0.164 | `linear_maybe_npu`: cast the input with `npu_shared_cast` instead of `x.to(kBFloat16).contiguous()` |
| wqkv | NPU result -> torch tensor read by attention | output | 0.144 | `linear_maybe_npu`: bf16 output in the pool also when the consumer is on the iGPU |
| crf | NPU result -> torch tensor read by the CRF decode | output | 0.042 | same as wqkv |
| conv | bf16 im2col matrix -> staging | input | 0.055 | `conv1d_npu`: `npu_shared_cast` for the bf16 A |
| wqkv | input -> rope-extended staging rows (2-D copy) | input | 0.040 | left out: the staging rows are wider than the input (rope-table columns, D / R52) |

About 0.40 s in total. Behind a switch (e.g. `OPENFISH_NPU_CHAIN=2`) for an A/B with one binary. Risk: pool memory is
uncached, so iGPU consumers that now read it directly (wqkv's output cast before attention, the CRF decode) may get
slower; fc1's input cast already writes pool memory cheaply, reads at these sizes are not measured.

Same values, same kernels, so basecalls should stay identical. Check: the 50-read run, plus a trace to confirm the waits
shrink.

### O — one-off staging stalls

About 10 waits per 50-read run each lose 80-210 ms, with the iGPU idle, before the first copy into a staging buffer
that was just allocated with `hipExtMallocWithFlags`. They fall on the first call of each conv layer, the first wqkv /
out_proj calls in batch 0, and one conv + one addrmsnorm in batch 1 (likely a new size for the smaller last batch).

Why it is fixed per run: the stalls come at the first use of each new buffer (ops x sizes). After that the pool
and staging buffers are reused for every later call and batch, so more reads add more batches of the same size but no
new stalls. Only a smaller last batch can add a few (batch 1 here: one conv, one addrmsnorm). ~1 s per slorado run
whatever the read count: ~6% of the 50-read benchmark, well under 1% of a run of thousands of reads.

Not fixed now: the fix (one arena for the run) is Y, kept as a far-off item: small fixed gain, and it replaces the
allocator under every NPU path.

### P — conv's im2col prep

For each slice of 8 chunks, `conv1d_npu` (`thirdparty/dorado/CRFModel.cpp:51`) has the iGPU pad, unfold / permute and
materialize the im2col matrix, pad K to 256 and cast to bf16 (0.39 s in waits), then runs the NPU GEMM, then copies the
result into `out`. 16 slices per layer, each a strict iGPU -> NPU -> iGPU round.

Option 1, overlap: split the NPU call into start and wait (the in-flight run cache from R62 already holds the runs), so
slice b + 1's prep is queued and runs on the iGPU while the NPU runs slice b. The NPU then waits only when the prep is
longer than the GEMM. Needs two alternating input buffers. Same values, so bit-identical. This is overlap, like Z, but
local to one op: no batch split, no attention.

Option 2, remove: J (im2col inside the kernel), which also cuts the bytes the conv GEMM reads. More work, bigger payoff.

### Q — norm `[x | y]` rows

`addrmsnorm_npu_dev_xy` takes x and the residual y side by side in one buffer, and torch copies build those rows before
each norm (norm1 + norm2: 0.13 s in waits). Either the kernel reads x and y from two separate inputs (kernel and
nn_npu change), or the producers (out_proj, fc2 and the previous norm) write their outputs into the two halves of a pool
buffer with a row pitch. Smallest of the four; the second form shares N's plumbing, so it goes after N.

### Y — one NPU-visible arena for the whole run (far off; fixes O)

Kept far off: the gain is a small fixed cost per run (O), and the change has real risk: it replaces the allocator
under every NPU path (pool, staging, chained tensors), a wrong range or a reuse too early gives silently wrong values
rather than a crash, and the size has to cover the peak of every batch shape. Do it only if the 50-read benchmark
number itself matters.

Why it happens: the NPU-visible memory grew one step at a time, not by design. B1 gave every kernel its own shared
buffers, L step 1 added the `npu_shared_alloc` pool (entries reused by size, best fit within 2x), and the in-flight path
added call-sized staging buffers (`inflight_staging`). Each new size is allocated (`hipExtMallocWithFlags`), exported
as a dma-buf and imported into XRT the first time it is needed, in the middle of the first batch.

**Design:**
- At startup: one large uncached allocation, exported and imported into XRT once.
- Every pool tensor and staging buffer is an offset in it, bound per launch as an XRT sub-buffer
  (`xrt::bo(parent, size, offset)`, ~0.1 us, `test/subrange_bo_test.cpp`, R60). 4 KiB-aligned ranges.
- A free-list allocator behind the existing calls (`npu_shared_alloc` / `npu_shared_free`, the staging allocation), so
  no call site changes. Ranges are released in any order (torch `from_blob` deleters), so not a bump allocator.
  Reusing a range at once is safe for the reason the pool already relies on: every NPU launch waits for all queued
  iGPU work first.
- Size: the peak pool use depends on the batch size (128 chunks x T for SUP); computed from the config, or today's
  peak measured once plus headroom. If it runs out, fall back to today's on-demand path. Memory is not a constraint
  (peak RSS of the whole run 1.8 GB).

Works with N: N decides which tensors live in NPU-visible memory, the arena how that memory is provided, so N's new
pool tensors add no stalls of their own.

**A small standalone test first** (allocate, optionally export + import, then time the first `hipMemcpyAsync`, for a
few sizes). It decides how much the arena gains on the 50-read benchmark (16.77 s; stalls ~0.99 s):
- cost per allocation / import: one arena pays it once (~0.1 s), **~0.9 s saved** (-> ~15.9 s);
- cost per page on first touch: the arena has to be touched once, proportional to its size, and the model loads
  inside the first batch, so that still counts in inference time; the gain is only what bulk touching saves over ~10
  separate stalls, **~0.1-0.3 s**.

Either way it is a fixed cost per run: ~6% of the 50-read benchmark, well under 1% of a run of thousands of reads. N
(~0.4 s per 50 reads, growing with the read count) is the bigger item for throughput; the arena matters most for the
benchmark number.

## N — results (2026-12-26, R67-R69; not promoted yet)

`OPENFISH_NPU_CHAIN=2` (slorado a016ab1, TxModel `npu_gemm_in_bf16` / `npu_gemm_out_empty`): every `linear_maybe_npu`
GEMM casts its bf16 input into pool memory and writes its output there, also when an iGPU op reads it (wqkv ->
attention, crf -> decode). Binaries `~/p0/bin/exp-chain2b`. Basecalls 50/50 identical in every run.

- R67, first version incl. conv (im2col A and output in pool): 18.07 s vs R63 16.77. conv's part was dropped: its
  copies saved 0.07 s, and making the im2col matrix into / copying the strided output out of uncached memory looked
  slower (its sdp_attn +1.1 s was noise, R68).
- R68, without conv, same binary back to back: CHAIN=1 17.09 s, **CHAIN=2 16.80 s** (-0.29). out_proj 0.89 -> 0.74,
  norm1 1.03 -> 0.64, wqkv host out 0.14 -> 0, crf host in / out 0.24 / 0.04 -> 0. Run-to-run noise ~0.3 s (CHAIN=1 is
  R63's code: 17.09 vs 16.77 s).
- R69, traced CHAIN=2 (`2026-12-26_042946_exp-chain2b_trace`): NPU waits for the iGPU **2.08 -> 1.12 s** vs the R62
  trace (out_proj 0.40 -> 0.02, wqkv 0.38 -> 0.16, crf 0.04 -> 0, norm1 0.16 -> 0.07); one-off stalls 10 -> 6;
  neither-busy 2.83 -> 2.23 s. conv's im2col copy time varies run to run on its own (0.47 vs 0.26 s busy in the two
  traces), which is R68's conv difference.
- Left in the waits: conv 0.78 s (im2col prep, P; 5 first-call stalls, O), wqkv 0.16 s (2-D rope-row copy + a
  first-call stall), the norms' `[x | y]` copies 0.14 s (Q).

## Promoted to the default — 2026-12-26 (N, OPENFISH_NPU_CHAIN=2; R70)

`configs/default.env` now sets `OPENFISH_NPU_CHAIN=2`. `~/p0/bin/default` rebuilt at slorado e5feaa1 (rocm-npu
637022f8); the R63 binaries are in `~/p0/bin/default-2026-12-25-r63/`. Check run `2026-12-26_051311_default_check_r70`:
basecalls 50/50 identical to R63, inference **16.15 s** (R63 16.77 s).

## P, option 1 — results (2026-12-26, R71; not promoted)

`OPENFISH_NPU_CONV_OVERLAP=1` (slorado 230ba7e; openfish 4023e54 adds `openfish_linear_npu_dev_bf16_start` /
`openfish_linear_npu_dev_wait`, the in-flight call in two halves): `conv1d_npu` queues slice b + 1's im2col / pad / cast
before waiting for slice b's GEMM. Basecalls 50/50 identical.

- The overlap works: in the trace, the waits before a layer's 2nd..last slices fall 0.25 -> 0.10 s.
- But that was the small part. Most of conv's 0.78 s wait is the **first slice of each layer** (10 per run, 0.53-0.67
  s): the one-off allocation stalls (O) plus per-layer iGPU work before it (the previous layer's swish, bias add and
  layout copies, this layer's input permute). Nothing is on the NPU then, so nothing hides it.
- conv's NPU kernel time rose (1.29 -> 1.48 s untraced A/B, 1.23 -> 1.31 s traced), possibly DDR contention with the
  concurrent iGPU copies. Net: no gain (A/B conv_stack 2.23 -> 2.43 s).
- Kept behind the switch (off by default). The start / wait API is reusable (e.g. for Z).

## I, part 2 — the fused norm writes packed bfp16 A for fc1 / wqkv (2026-12-26, R72; not promoted)

`experimental/norm_pack`: addrmsnorm also writes its output rows as packed bfp16 blocks (the GEMMs' own conversion) in
row-group order; fc1 (op `fc1_rg`) and the next layer's wqkv (`wqkv_rg`, rope table kept in a persistent A buffer)
read them and skip their in-kernel A conversion; wqkv's 2-D input copy and fc1's input cast go away too. Kernel check:
norm output, fc1 and wqkv outputs **bit-identical**; fc1 1.13x, wqkv 1.09x, norm +15%. slorado
(`2026-12-26_075740_exp-normpack_50`): basecalls **50/50 identical**, 16.03 s (R70 16.15); traced: ~-0.36 s per run
in steady state (ff -0.36, wqkv -0.16, norms +0.17), most of it eaten in a 50-read run by one-offs (three more kernel
loads +0.3 s, first-touch stalls on the new buffers). Details: `norm_pack/NOTES.md`.
Switch: OPS `addrmspack,fc1_rg,wqkv_rg` + the three artifact folders (NOTES). Promotion would be: kernels into
`kernels/` + build_artifacts.sh, default.env, default binaries rebuilt (they predate the nn_npu / TxModel changes).
Off / on pair, same binary (`2026-12-26_085444_exp-normpack_off`, `_085507_exp-normpack_on`): both identical; over the
stages it touches ff -0.38, mm -0.09, norm1 + norm2 +0.46 s -> ~0 net at 50 reads (the off run also had a one-off 3 s
norm1 stall on the default path). Not promoted: worth it only once its one-off costs (three kernel loads, first-touch
on the new buffers) are gone, or on longer runs.

## J — conv (2026-12-26, R73; not promoted)

Per layer (R69 trace, steady batch): NPU 55 / 122 / 111 / 103 / 209 ms, iGPU im2col etc. 12 / 69 / 39 / 35 / 17 ms.
- **J-a** `OPENFISH_NPU_CONV_ROWS=32768` (CRFModel): at least that many rows per conv call, so conv4 / conv5 fill whole
  launches (conv5 ran 8,192 rows on a 16,384-row kernel). conv5 NPU 209 -> 104 ms per batch, bit-identical.
- **J-b** `OPENFISH_NPU_CONV_POOL=1`: the im2col gathered straight into pool memory. Slower (strided writes into that
  memory); dropped.
- **J-c** `experimental/conv_win`: conv2-5's GEMM reads each output row's window from the padded time-major input with
  its own DMA (no im2col on the iGPU; K in [tap][channel] order). Kernel bit-identical to the default fed the same K
  order. slorado with J-a (`2026-12-26_094330_exp-convj2_jc`): conv_stack 2.20 -> 2.02 s; basecalls 9/50 identical
  (summation order), accuracy median 0.9702 / mean 0.9374 (R70 0.9686 / 0.9359). Switch:
  `OPENFISH_NPU_GEMM_ARTIFACTS_CONV=<conv_win artifacts>` (+ J-a). Details and the DSL / nn_npu gotchas:
  `conv_win/NOTES.md`. Open: conv3's stale-output guard takes 62 ms per batch here (2 ms before), no launch waits.

