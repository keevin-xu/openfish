# add_rmsnorm — provenance

New DSL design from `npu/kernels/rmsnorm/weighted_rms_norm.py` (mlir-air weighted_rms_norm; its row loop, reduction,
rsqrt and epilogue lines unchanged) and `npu/kernels/axpy/axpy.py` (its `ops.fma(alpha, x, y)` expression). Args X,
YW = [weight | y], O. Debug options `stage` (full / add / norm_x / rms_only). Does not produce correct output (NOTES.md).
