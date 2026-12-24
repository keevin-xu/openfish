# rope_rows — provenance

From `npu/kernels/rope/` (mlir-air `programming_examples/rope_halfsplit/`, unmodified there). Changes:
- `rope_rows.cc` = `rope_halfsplit.cc` + `rope_rows_kernel` / extern `rope_rows(input, lut, output, dims, nrows)`: the
  upstream per-row loop body, applied to nrows consecutive rows.
- `rope_rows.py`: new design (launch `rope_blocks`): contiguous row range per core, `rows_per_dma` rows per DMA and per
  call. `Makefile`: compiles rope_rows.cc to rope.o. `build_artifact.py`: manifest `rows_per_dma`, `lut_rows`.
