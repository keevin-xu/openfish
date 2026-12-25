# launch_overhead — notes (append-only)

## 2026-12-25 — step 1: launch_queue_test (ledger R61)

`launch_queue_test.cpp` (this folder; openfish f821338). One call's worth of launches (131,072 rows) over pool-style
tensors: one uncached iGPU allocation per tensor, imported once, an XRT sub-buffer per launch (nn_npu's L1 path, no
copies). Random inputs. Every mode's output is compared byte for byte with mode a / e1 (today's protocol). Server:
`~/p0/exp/launch_overhead/` (binary + run1.log). Kernels: `artifacts/addrmsnorm_n512.elf` (8e4cbcbf, m 8,192),
`gemm_bfp16w_silu_ares_pack` (b0fe6c3c, m 32,768), `gemm_bfp16w_abfp16` (b5e974d8, m 32,768). NPU idle (no hardware
contexts) before the run; under `$HOME/.npu.lock`. 20 calls per mode.

Modes:
- a: today, per launch: set_arg, guard marker, hip sync, sync TO_DEVICE, start + wait2, sync FROM_DEVICE, guard check.
- b: per launch set_arg + start + wait2, with no syncs or guard.
- c0: one cached run per launch (arguments set once), start + wait2 each.
- c: cached runs, all started, then all waited.
- d: an xrt::runlist of the cached runs.
- e1–e4: the same ideas for fc1 → fc2, 4 + 4 launches:
  - e1: today;
  - e2: each op's launches all in flight, then the next op;
  - e3: one runlist per op;
  - e4: one hw_context holding both ELFs, one mixed runlist.

b–e sync the whole input once per call, inside the timing. They sync the output once, after the timing.

| mode | ms per call (median / min) | vs today | output |
|---|---|---|---|
| norm a (today) | 16.59 / 16.55 | — | reference; CPU sanity on 5 rows: worst rel. error 0.023 |
| norm b (no syncs / guard) | 14.17 / 14.15 | −2.42 | bit-identical |
| norm c0 (cached runs, serial) | 14.16 / 14.15 | −2.43 | bit-identical |
| **norm c (cached, all in flight)** | **13.14 / 13.13** | **−3.45 (−21%)** | bit-identical |
| norm d (runlist) | 14.09 / 13.41 | −2.50 | bit-identical |
| fc1 → fc2 e1 (today) | 112.40 / 111.17 | — | reference (fc2 output 100% nonzero) |
| **fc1 → fc2 e2 (cached, in flight per op)** | **89.84 / 89.12** | **−22.6 (−20%)** | bit-identical (packed tensor and fc2 output) |
| fc1 → fc2 e3 (runlist per op) | 90.10 / 89.66 | −22.3 | bit-identical |
| fc1 → fc2 e4 (one context, mixed runlist) | — | — | XRT: "kernel already exists, cannot use this ELF with this hw ctx" |

Stale tails: every launch's last 4 KiB was set to 0xFF before the call. The iGPU read it right after the last wait,
before any sync. Result: 0 stale in every mode. Today's guard waited 0 times. Unwritten values: 0 in every mode.

Reading:
- **In flight (c / e2) reaches kernel time with no kernel rebuild.**
  - fc1 → fc2 at 89.8 ms equals the trace's NPU-run time for the pair: R60, (2.463 + 0.770) s / 36 calls = 89.8 ms.
  - The norm at 13.1 ms is 1.5 ms over its kernel time (16 × 0.729 ms, add_rmsnorm_cc NOTES), and that includes one
    268 MB input sync.
- **Within one op, a runlist adds nothing over starting every run and then waiting** (d ≈ b, e3 ≈ e2).
  - A cross-ELF runlist (e4) fails because both GEMM ELFs name their kernel `main:matmul_bf16_x_bfp16`. Renaming
    the kernel in one build might get past this, but it would save only one wait/start boundary per call.
- **The norm's set_arg costs nothing** (c0 = b). The GEMMs' costs more (`test/setarg_cost_test.cpp`), which is part
  of e1 − e2.
- **Approach 1 (bigger norm launches) can now save at most ~1.5 ms per call** (≈0.1 s per run), on top of c.
- **Caveats:**
  - The output's sync FROM_DEVICE is not timed. It is needed once per call wherever the iGPU reads the output.
  - No iGPU work ran alongside. The October stale-output race was frequent with HIP active, so 0 stale here does not
    show the guard can go.
  - In nn_npu, keep a per-call guard: arm every launch's tail, check all of them once after the last wait.
- **Slorado estimate if nn_npu does c / e2:**
  - ff: 22.6 ms × 36 calls ≈ 0.8 s;
  - norms: 3.45 ms × 72 calls ≈ 0.25 s;
  - wqkv / out_proj: some more.
  - Copies of non-pool inputs need one staging buffer per launch (or per call) to stay in flight.

## 2026-12-25 — step 2: in-flight launches in nn_npu (ledger R62)

openfish 32912a0, slorado 6a6f393. Off unless `OPENFISH_NPU_INFLIGHT=1`. Binaries `~/p0/bin/exp-inflight`:
rocm-npu a0b9804c, trace 167f3cbe, cpu 6c783ffe.

`linear_dev_impl` (every zero-copy GEMM) and `run_rows_dev` (addrmsnorm, rmsnorm, rope) changes:
- Each launch range gets a cached `xrt::run` per (input range, output range). Ranges are XRT sub-buffers of pool
  entries.
- Arguments are set once. The GEMM weight is re-bound only when it changes.
- Inputs / outputs that are not pool tensors use a call-sized staging tensor from the pool, one slot per launch.
  For rope_a, the table columns are written into every slot when the staging is allocated.
- Per call:
  1. queue the input copies and the guard markers of every launch;
  2. one hip sync;
  3. for each launch: sync its input, then start;
  4. for each launch: wait, then sync its output;
  5. one guard check over all launch tails;
  6. queue the output copies.
- The stats line gains "in flight N (M runs created)".

Run with `OPENFISH_NPU_CHAIN=1 OPENFISH_NPU_INFLIGHT=1` (`2026-12-25_203056_exp-inflight_50`, ref R59 FASTQ):
- Basecalls **50/50 identical to R59**, 164,419 bases, so the accuracy is R59's.
- Inference **16.756 s** (R59 18.634 s, −1.88 s, −10%), wall 18.72 s, peak RSS 1.81 GB, 54.7 W.
- Guard waited 0 times in every op.
- Cached runs created: addrmsnorm 64, conv 9, fc1 8, crf 8, wqkv / out_proj / fc2 / upsample 4 each.

| stage (s) | R59 | in flight | Δ |
|---|---|---|---|
| conv_stack | 2.547 | 2.257 | −0.29 |
| wqkv (mm) | 1.947 | 1.719 | −0.23 |
| out_proj | 0.900 | 0.892 | −0.01 |
| norm1 | 1.122 | 0.970 | −0.15 |
| ff | 4.720 | 3.860 | −0.86 |
| norm2 | 0.982 | 0.672 | −0.31 |
| crf | 0.579 | 0.665 | +0.09 |
| inference | 18.634 | 16.756 | −1.88 |

Traced run (`2026-12-25_203137_exp-inflight_trace`):
- 17.57 s (R60 traced 18.58 s), 50/50 identical.
- Device time: NPU busy 6.97 s, iGPU 7.77 s, neither **2.83 s** (R60 4.57 s). In ff: NPU 3.27 s, neither **0.50 s**
  (R60 1.41 s).
- NPU-run time summed over launches: addrmsnorm 1.106 -> 0.818 s, because submissions now overlap.
- The remaining host gaps are mostly waits for queued iGPU work (cast / copy kernels): conv 0.99, out_proj 0.40,
  wqkv 0.28, rmsnorm 0.23 s. That is Z (iGPU/NPU overlap) territory.
- The tree check reports FAIL for two reasons, neither an error:
  - it expects one `launch` marker per launch, and the in-flight path has one `ph:npu_run` span per call instead;
  - `setup:alloc under stage:ff`, as in R60.

## 2026-12-25 — approach 5: no BO syncs / no guard (ledger R64)

openfish 3adce90's parent (slorado 3adce90). `OPENFISH_NPU_BO_SYNC=0` skips the per-launch `bo.sync` of in-flight
inputs and outputs. The existing `OPENFISH_NPU_GUARD=0` drops the stale-output check. Binary
`~/p0/bin/exp-nosync/slorado-rocm-npu` ab1dd5d2.

In slorado, only fc1 -> fc2's packed tensor goes straight from one NPU op to the next. fc2 / out_proj outputs are
copied by the iGPU into the norm's rows, and the norm's output goes through an iGPU cast. So both switches apply to
every in-flight output.

**Stress test** (`launch_queue_test --stress 1000 200`, `~/p0/exp/launch_overhead/stress1.log`):
- in-flight calls with no syncs and no guard;
- every output wiped to 0xFF before each call;
- right after the last wait, every launch's tail is checked, then the whole output is compared with the reference;
- each case run twice: iGPU idle, then a concurrent iGPU load (512 MB read-modify-write kernel, back to back).

| case | calls (launches) | iGPU load kernels | stale tails | outputs != reference |
|---|---|---|---|---|
| norm, idle | 1,000 (16,000) | 0 | 0 | 0 |
| norm, load | 1,000 (16,000) | 12,998 | 0 | 0 |
| fc1 -> fc2, idle | 200 (1,600) | 0 | 0 | 0 (packed tensor and fc2 output) |
| fc1 -> fc2, load | 200 (1,600) | 10,610 | 0 | 0 |

**Slorado** (default config + switches, ref R63 FASTQ):

| run | inference | basecalls | guard waited | NPU-call spans (nn_npu "kernel", summed) |
|---|---|---|---|---|
| R63 default (`2026-12-25_232615_default_check_r63`) | 16.765 s | — | 0 | ~7.20 s (R62) |
| syncs off, guard on (`2026-12-25_233320_exp-nosync_guard`) | 17.321 s | 50/50 identical | **0 in every op** | 6.94 s |
| syncs + guard off (`2026-12-25_233402_exp-nosync_noguard`) | 17.064 s | 50/50 identical | — | 6.78 s |

Reading:
- **Safe so far.** No stale data in the stress test under load, and the guard never had to wait with the syncs off
  in slorado. Accuracy = R59 / R63 (identical basecalls).
- **No measurable gain.** The NPU-call spans shrink by ~0.4 s summed, but the stage totals do not follow.
  - Run 1's +0.56 s is the iGPU-only `sdp_attn` (5.65 -> 6.32 s), which this change does not touch. Its NPU stages
    together came out −0.1 s.
  - Run 2's NPU stages together came out +0.25 s: conv +0.25 (host in 1.05 vs ~0.8 s: iGPU waits), norm2 +0.11.
  - Both are within single-run stage noise (±0.2–0.3 s).
  - In ff (run 2), the time outside nn_npu grew ~0.2 s while fc1 + fc2 spans fell ~0.16 s. The time appears to move
    into waits rather than disappear. A trace would show where.
- **Not promoted.**
