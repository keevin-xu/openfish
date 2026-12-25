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
