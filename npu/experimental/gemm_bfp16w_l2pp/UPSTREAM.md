# gemm_bfp16w_l2pp — provenance

Copy of `npu/kernels/gemm_bfp16w/` (Makefile unchanged; mm_bf16_x_bfp16.cc only its ktrace.h include path) at openfish 0b4d997. Change, in
`matmul_bf16_x_bfp16.py` only: `build_module(..., l2_bufs=2)`: `l2_bufs` L2 staging sets for A and B used in rotation,
K-chunk loop unrolled at trace time (Python `range` instead of `air.sequential`). `l2_bufs=1` = the upstream schedule.
