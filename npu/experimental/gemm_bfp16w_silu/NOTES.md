# gemm_bfp16w_silu — notes (append-only)

## 2026-12-24 — idea (step 5, fused epilogue fc1 + silu_mul)
In the default, fc1 writes [rows, 4096] bf16, then the silu_mul NPU op reads it back and writes [rows, 2048]
(silu_mul: 2.7 s NPU kernel + ~1.8 s copies per 50 reads). Fused: fc1's kernel applies silu(gate) * y in each
core before writing, so it writes [rows, 2048] and silu_mul disappears. fc1's weight rows are interleaved per 32 on
the host so each 64-column output tile holds 32 y columns and the matching 32 gate columns.
Integration: nn_npu reads the manifest's `out_n` (output columns) and `openfish_npu_gemm_out_n()` tells TxModel; the
fused kernel is selected per op with `OPENFISH_NPU_GEMM_ARTIFACTS_FC1=<folder>` (no new switch).
Gates: `check.py` (bit-identical to default fc1 kernel + silu_mul kernel on real layer-0 data), slorado 50 reads.
