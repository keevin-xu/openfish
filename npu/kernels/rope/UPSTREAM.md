# rope — provenance
Copied unmodified from mlir-air `programming_examples/rope_halfsplit/` (md5 .py e5c348aee2d4f08513c934581ff418d2, .cc 75c075a2d3f4fe3c02a986c3a11471d9, Makefile 93b29730b8eefd95f76ae2bcdc0d0b68; identical on server). Half-split RoPE, LUT row = [cos_0..cos_{D/2-1}, sin_0..sin_{D/2-1}]. SUP: head_dim 64, rotary_dim 32 = D/2, q and k rows extracted from the strided qkv tensor on the host side; LUT built from SUP's own sin/cos tables.

2026-12-24 (R47): added `rope_rows.cc` (= `rope_halfsplit.cc` + `rope_rows_kernel` / extern `rope_rows(input, lut,
output, dims, nrows)`: the upstream per-row loop body over nrows consecutive rows) and `rope_rows.py` (launch
`rope_blocks`: contiguous row range per core, `rows_per_dma` rows per DMA and call), from `experimental/rope_rows`.
Makefile: `KERNEL_SRC` (default `rope_halfsplit.cc`, so the upstream object is unchanged). `build_artifact.py
--rows-per-dma / --lut-rows` builds the block design; `build_artifacts.sh` builds it into `artifacts/rope_rows/`.
The upstream files are unchanged.
