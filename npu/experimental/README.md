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

## Experiments

| name | idea | status |
|---|---|---|
| (none yet) | | |
