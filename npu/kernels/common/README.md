# kernels/common — headers shared by the microkernels

- `ktrace.h` (to do): `KTRACE_BEGIN(region)` / `KTRACE_END(region)`, the microkernel-profiler markers. Empty unless the
  kernel is compiled with `-DOPENFISH_KTRACE=KT_<REGION>`; then only that region's markers become `event0()` /
  `event1()`. Plan and region list: `../../ktrace/README.md`.

`build.sh` skips this folder (no Makefile or build_artifacts.sh).
