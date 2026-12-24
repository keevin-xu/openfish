# gemm_bf16_convpad — provenance

No copied sources: builds `npu/kernels/gemm_bf16/` (mlir-air `matrix_multiplication/bf16_in_bf16_out/`, see its
UPSTREAM.md) unchanged, with different build settings (tile_n, herd_n, tile_k_l2, M) via `run.build_module_gemm_cast`
and the kernel Makefile's compile command without the bfp16-emulation define (= artifacts/gemm_native's "native").
