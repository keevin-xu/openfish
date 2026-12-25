# launch_overhead — taking the CPU out from between NPU launches (plan, 2026-12-25)

Plan below (12-25). Step 1 of "Suggested order" is done: `launch_queue_test.cpp`, results in NOTES.md (R61). It
changes the order: see "After step 1" at the end.
Server output goes to `~/p0/exp/launch_overhead/`.

## Why (R60 trace, `2026-12-25_082707_exp-chain-l1_trace`)

L step 1 (R60, `OPENFISH_NPU_CHAIN=1`) changed the data flow: NPU → NPU tensors now stay in NPU-visible pool memory,
so nothing is copied between ops. It did not change the control flow. The CPU still runs every launch as a
round trip:

```
wait for queued iGPU work -> bo.sync TO_DEVICE -> run.start + wait2 -> bo.sync FROM_DEVICE -> stale-output guard
```

Between ops it also returns to slorado and patches arguments with `set_arg`, which costs 0.06–0.55 ms per argument
on a GEMM ELF even for the same BO (`test/setarg_cost_test.cpp`). The NPU sits idle through all of it.

| op | rows per launch | launches per call | per run | wait_igpu + syncs + guard (s) | median gap before 1st launch |
|---|---|---|---|---|---|
| addrmsnorm | 8,192 | 16 | 1,152 | 0.27 + 0.29 + 0.10 = **0.65** | 0.01 ms |
| wqkv | 32,768 | 4 | 144 | 0.38 + 0.22 + 0.02 = 0.61 | 2.45 ms |
| fc1 | 32,768 | 4 | 144 | 0.11 + 0.20 + 0.02 = 0.33 | 4.89 ms |
| fc2 | 32,768 | 4 | 144 | 0.12 + 0.16 + 0.03 = 0.31 | 2.42 ms |
| out_proj | 65,536 | 2 | 72 | — | 1.78 ms |

A call is 131,072 rows (128 chunks); there are 36 calls per op (72 for the norm). In ff, neither device is busy for
1.41 s of 4.6 s.

## The approaches

| # | idea | removes | expected | effort | risk |
|---|---|---|---|---|---|
| 1 | fewer, bigger launches (one per call) | per-launch round trips inside a call | 0.5–1 s (norm most) | artifact rebuilds | ELF / instruction size |
| 2a | XRT runlist | CPU between launches and ops | ff idle time; unknown until probed | small nn_npu change | driver support |
| 2b | multi-launch ELF per layer | every boundary in out_proj → norm1 → fc1 → fc2 → norm2 | largest | large | compile blockers (BDs, channels) |
| 3 | pipelining (several runs in flight) | iGPU waits and start latency | overlaps 2a | moderate | ordering, buffer reuse |
| 4 | XRT allocates, HIP imports | maybe cheaper BO syncs | < 0.2 s | moderate | iGPU bandwidth on XRT memory |
| 5 | no guard / sync on NPU → NPU pool buffers | 0.3–0.65 s per op of syncs + guard | 0.6–0.8 s | small | silent stale data |

Approaches 1, 2a and 3 share a prerequisite: **cached run objects**. Keep one `xrt::run` per (op, argument set) with
its arguments set once, so no `set_arg` runs in steady state. Alternating between already-set runs costs nothing
extra (`setarg_cost_test`: run2 = run_same). The pool from L1 makes the argument sets finite: the same pool entries
come back every layer.

### 1. Fewer, bigger launches

- **What:** build each kernel for a whole call (`--m 131072`), so one launch covers what 4–16 do now. The
  per-launch round trip is then paid once per call: the norm goes from 1,152 launches to 72, the GEMMs from 144 to 36.
- **How:**
  1. Sweep `--m` (32,768 / 65,536 / 131,072) for one GEMM and the norm, and check that the instruction stream and ELF
     size grow modestly. `rope_rows` already runs 262,144 rows per launch, so row kernels should be fine. GEMMs
     with `--a-resident` loop over segments and may unroll more.
  2. Check bit-identity at the new m with the existing harness, then measure kernel time per row. It should not get
     worse.
  3. nn_npu needs no structural change: `m` comes from the manifest, so the launch loop just runs once.
     Add new artifact dirs selected by `OPENFISH_NPU_GEMM_ARTIFACTS_<OP>`, then run the 50-read check.
- **Start with:** the norm (the most launches, nothing else in the way).

### 2a. XRT runlist

- **What:** `xrt::runlist` (XRT 2.21, `xrt/experimental/xrt_kernel.h`): add the runs for fc1's launches, fc2's
  launches and norm2's launches, call `execute()` once and `wait()` once. The NPU runs them back to back.
- **How (probe first):** add `test/launch_queue_test.cpp` (see "Suggested order"). The questions to answer:
  1. Does runlist work on this driver at all?
  2. Does it accept runs from *different* ELFs? A runlist needs one `hw_context`, and we create one context per ELF.
     If it doesn't, a runlist can still batch the launches of one kernel, which is 1 with no rebuild.
  3. Are the outputs bit-identical with no syncs or guard between launches? That makes 2a depend on 5.
- **Then:** in nn_npu, a `npu_batch_begin()` / `npu_batch_end()` pair that TxModel puts around the ff block. Calls
  inside it append cached runs instead of starting them.

### 2b. Multi-launch ELF per layer

- **What:** merge out_proj → norm1 → fc1 → fc2 → norm2 into one ELF with several `air.launch` ops (mlir-air skill
  `opt-merge-multi-launch-kernels`; `debug-multi-launch-merge` has the 6 known compile blockers). Then there is one
  host round trip per layer piece instead of about 5 calls with 2–16 launches each.
- **How:**
  1. Start with fc1 + fc2: two GEMM launches, packed tensor between them as an extra argument.
  2. Gate each output separately: `rms_qkv_rope` had a multi-launch ELF whose outputs never reached the iGPU
     (LESSONS.md line 65). That visibility bug was fixed later.
  3. Add norm2, then norm1 / out_proj.
- **When:** after 1 and 2a. It is the structural answer and the most work. Do it only if 2a can't cross ELFs or
  leaves real idle time.

### 3. Pipelining

- **What:** do not block on launch i before starting launch i+1. Simplest form: with all inputs already in pool
  buffers (L1), sync once, `start()` every launch of a call on its own cached run, then `wait()` them in order. XRT
  queues the runs on the context. A fuller form double-buffers staging so iGPU work for launch i+1 overlaps the NPU
  running launch i.
- **How:** probe the simple form in the same `launch_queue_test`. If it's as fast as a runlist, it replaces 2a for
  launches within one call.
- **Note:** the fuller form overlaps with Z (iGPU/NPU overlap), which comes last.

### 4. XRT allocates, HIP imports

- **What:** the reverse of today's `shared_buf_t`: allocate the BO with XRT, export it (`bo.export_buffer()` → dma-buf
  fd) and import it into HIP (`hipImportExternalMemory` + `hipExternalMemoryGetMappedBuffer`). The NPU then owns the
  memory, and its syncs may be cheaper.
- **How:** extend `test/subrange_bo_test.cpp` with a third mode. Measure `bo.sync` time and iGPU copy bandwidth into
  the imported memory, against today's HIP-allocated uncached buffers.
- **When:** last. Syncs are about 0.04–0.2 s per op, so the ceiling is small, and the iGPU may read XRT memory more
  slowly.

### 5. Skip the guard and syncs on NPU → NPU pool buffers

- **What:** when both the producer and the consumer of a pool buffer are NPU ops, skip `bo.sync FROM_DEVICE`, the
  guard and the next `bo.sync TO_DEVICE`. Keep all three wherever the iGPU reads or writes.
- **Risk:** the guard exists because of the October stale-output bug, where output was sometimes not yet visible
  after `wait2` when HIP was active. If it hits an NPU → NPU hand-off, the result is silent wrong numbers.
- **How:**
  1. Measure first. Add a counter-only guard mode: arm as today, and after `wait2` count how often the tail is still
     0xFF, without waiting. Run it through 50 reads plus a stress loop (fc1 → fc2 → norm chained 10,000 times, checked
     against the guarded result).
  2. If the count is 0 on NPU → NPU hand-offs, put the skip behind an env flag (`OPENFISH_NPU_POOL_NOSYNC=1`, name to
     decide). Record the basecalls and accuracy.

## Suggested order

1. **One probe, one NPU session:** `test/launch_queue_test.cpp` on the norm ELF, 16 launches over one pool buffer.
   Time and compare outputs for:
   - (a) today's loop;
   - (b) the loop without syncs or guard;
   - (c) all starts, then all waits;
   - (d) a runlist of one ELF;
   - (e) a runlist mixing fc1 + fc2 runs.

   This answers 2a, 3 (simple form) and the cost side of 5 together.
2. **1 for the norm** (rebuild at m 131,072), whatever the probe says. Then the GEMMs, if instruction size allows.
3. **Run-object cache + 2a or 3** for the ff block (which one depends on the probe), with **5** done alongside under
   its stress test.
4. **2b** if idle time between ops is still large after 3.
5. **4** only if syncs still show in the trace.

## After step 1 (2026-12-25, R61; NOTES.md)

- **3 (simple form) wins.** Cached runs, with all launches of a call in flight, are bit-identical and run at kernel
  time:
  - fc1 -> fc2: 112.4 -> 89.8 ms per call;
  - norm: 16.6 -> 13.1 ms per call.
- **2a adds nothing over that within an op**, and a cross-ELF runlist is refused (same kernel name in both GEMM ELFs).
- **1 is worth ≤ 0.1 s per run on top**, so it drops to optional.
- **Next:** in nn_npu (behind an env flag), `linear_dev_impl` and `run_rows_dev` get:
  - one cached run per (op, launch buffer set);
  - all of a call's launches started, then waited;
  - one input sync and one output sync per call;
  - a per-call guard (every launch tail armed, all checked once after the last wait);
  - staging per launch for inputs that are not pool tensors.

  Then the 50-read check with a trace. Estimate: ≈0.8 s in ff + ≈0.25 s in the norms, plus wqkv / out_proj.
- 5 then reduces to dropping the per-call guard and syncs on NPU -> NPU hand-offs, once a stress run with iGPU load
  shows no stale tails.

## After step 2 (2026-12-25, R62; NOTES.md)

- **Step 2 done.** `OPENFISH_NPU_INFLIGHT=1` with `OPENFISH_NPU_CHAIN=1`:
  - basecalls 50/50 identical to R59;
  - inference 18.63 -> 16.76 s;
  - in ff, "neither device busy" went 1.41 -> 0.50 s.
- **Not promoted yet.** Promoting means setting both flags in `configs/default.env` and rebuilding `~/p0/bin/default`.
- **What is left:**
  - Host gaps that wait for queued iGPU casts / copies (conv, out_proj, wqkv, norm). That is Z.
  - 5: dropping the per-call guard and syncs on NPU -> NPU hand-offs, under a stress run with iGPU load.
  - 1 and 2b are now small: the launches inside a call already run back to back.

## Approach 5 (2026-12-25, R64; NOTES.md)

- `OPENFISH_NPU_BO_SYNC=0` (+ `OPENFISH_NPU_GUARD=0`): safe in everything tried.
  - Stress test: 34,000 launches with wiped outputs, with and without iGPU load: 0 stale, 0 wrong.
  - Slorado with syncs off: the guard never had to wait.
  - Basecalls identical.
- But no measurable slorado gain: 17.32 / 17.06 s vs 16.77 s, with stage noise and an iGPU-side `sdp_attn` swing
  dominating. NPU-call spans fall ~0.4 s summed, but the time shows up as waits elsewhere.
- **Not promoted.** Open: a traced run, or a back-to-back A/B against the default, to see where the time goes.
