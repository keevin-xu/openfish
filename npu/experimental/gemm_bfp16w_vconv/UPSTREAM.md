# gemm_bfp16w_vconv — provenance

Copied from `npu/kernels/gemm_bfp16w/` at openfish 114395a (npu-exp-microkernels; itself mlir-air
`programming_examples/matrix_multiplication/bf16_x_bfp16/`, see that folder's UPSTREAM.md): build_artifact.py,
build_artifacts.sh, Makefile, matmul_bf16_x_bfp16.py, mm_bf16_x_bfp16.cc.

Changes vs the copy (`diff ../../kernels/gemm_bfp16w/mm_bf16_x_bfp16.cc mm_bf16_x_bfp16.cc`):
- `f32_to_bf16_mn_impl`: `aie::accum<accfloat,16>::from_vector` + `to_vector<bfloat16>()` per 16 values instead of
  the per-value `vb[j] = (bfloat16)v[j]` loop.
- include path of `ktrace.h` (`../../kernels/common/`).
- build_artifact.py: manifest field `"variant": "vconv (experimental)"`; build_artifacts.sh: header comment.
