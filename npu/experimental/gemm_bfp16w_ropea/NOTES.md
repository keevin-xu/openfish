# gemm_bfp16w_ropea — notes (append-only)

## 2026-12-24 — idea (item D, second design; the first is experimental/gemm_bfp16w_rope, blocked)
The first design added the rope table as a 4th input: a 3rd input flow into every core (A and B already use both
core input channels) and one more shim stream (12 of 16 used). Here the table rides in A instead, the way B's fix
rides y in x's stream: A' = [x | table row for t = row % T] (K + 64 columns), B' = weights + one K chunk of zero
mantissas whose bfp16 exponent bytes mark the column tile (1 = q / k: rotate, 2 = v: plain). Budget: shim and core
streams unchanged (A 8 + B 4 shim inputs; A, B per core); L1 + 8 KB table tile + flag (~59 of 64 KB). The marked step
skips the multiply, so the accumulation is the default's; output should be bit-identical to wqkv -> rope.
Costs: +12.5% A bytes and one more K step of DMA (no multiply) in wqkv; on the host, A' per launch (in slorado: the
table columns written once, x rows by a strided copy).
Gate: `check.py` (real L0 data, 16,384 rows) bit-identical to the default wqkv kernel -> rope kernel.
- First compile (K' = K + 64 = 9 K steps, tile_k_l2 192): L1 allocation failed. 9 steps is odd for every chunking,
  and the L1 ping-pong unroll then allocates a third A and B tile (3 x 8 KB + 3 x 4.6 KB) -> ~70 KB. Fix: K' = K + 128
  (table step + a skip step, marker 3), 10 steps; +25% A bytes instead of +12.5%.

## 2026-12-24 — result: works, bit-identical (kernel only; not in slorado)
Compile check first (`--compile-only`): K' = K + 128 at tile_k_l2 128 and 640 both build circuit-switched (0
npu_dma_packet), 20 shim allocations (= the default wqkv: 12 in + 8 out), per core 2 A + 2 B tiles + acc + drain +
the 8 KB table tile + flag. Real L0 data, 16,384 rows (`~/p0/exp/gemm_bfp16w_ropea/check/2026-12-24_213023/`, `_213056/`):

| tile_k_l2 | ROPE_ROUNDING | vs wqkv -> rope | fused ms / 16,384 rows | separate (wqkv + rope) |
|---|---|---|---|---|
| 128 | floor | **bit-identical** (0 of 25,165,824) | **4.59** | 3.92 + 1.77 = 5.69 (**1.24x**) |
| 128 | conv_even | 8.3 M q/k values differ (max 0.031; v identical) | 4.46 | |
| 640 | floor | bit-identical | 6.07 | 3.78 + 1.69 = 5.47 |

corr vs CPU 0.999985 (same as separate). The fused GEMM is 17% slower than the plain wqkv GEMM (3.92 -> 4.59 ms: +25%
A bytes and two more K steps of DMA), and removes the rope kernel. tile_k_l2 256 / 320 do not divide 640 into an even
step count (L1 overflow, see above), so 128 is the setting.
Projected slorado effect (estimate): rotary_emb (1.53 s in R47: iGPU q / k permute + bf16 cast, rope kernel 0.54 s,
host copies 0.80 s) goes away; wqkv's kernel +17% (~+0.2-0.3 s); the iGPU writes x into A' with a strided copy
(1 KB rows at 1,280 B pitch; the table and pad columns are written once, launches are T-aligned) instead of a plain
copy: unmeasured. Net ~1.0-1.2 s of 22.7 s. Integration = nn_npu (A' shared buffer with the table columns, marked B
packing, epilogue manifest) + TxModel (skip rotary_emb when wqkv's manifest says rope).

## 2026-12-24 — what promoting would take (plan only, nothing done)
1. Kernel into `kernels/gemm_bfp16w` (as fc1 + silu_mul was): `epilogue="rope_a"` in the design, the two functions under
   `#ifdef OPENFISH_EPILOGUE_ROPE_A`, `build_artifact.py --epilogue rope_a` (K' = K + 128, tile_k_l2 128, ROPE_ROUNDING
   floor) -> `artifacts/gemm_bfp16w_ropea/gemm_k512_n1536.json` (keyed by the real K; manifest: epilogue rope_a,
   k_ext 640, lut_rows 1024, rope_cols 1024, markers 1 / 2 / 3). Check the plain kernel's object and MLIR are unchanged.
2. nn_npu: (a) weight packing for this manifest: weights extended with 128 zero K rows, then the marker bytes (once,
   at weight upload, like today's packing); (b) A' shared input buffer [m, 640]: table and zero columns written once
   when the buffer is created (needs the T x 64 cos / sin table: a new call from TxModel, as rope_lut_host already
   builds), x rows copied per launch with a strided copy; (c) the launch / output path unchanged (C [m, 1536]);
   (d) a query like npu_gemm_out_n for "wqkv has the rope epilogue". Zero-copy path only (as fc1 + silu_mul).
3. iGPU side (nn_hip.c): a `hip_copy_2d_async` (hipMemcpy2DAsync: width 1,024 B, src pitch 1,024 B, dst pitch
   1,280 B) next to `hip_copy_async`; same bytes as today's plain copy. rotary_emb's iGPU work (q / k permute, bf16
   cast, copy of the result back into qkv) no longer runs. Net the iGPU does less.
4. TxModel (HAVE_NPU-guarded, in MultiHeadAttention::forward): when wqkv reports the rope epilogue, hand nn_npu the
   table once and set `qkv_rotated = true` after wqkv (the existing flag that skips rotary_emb).
5. default.env: `OPENFISH_NPU_GEMM_ARTIFACTS_WQKV=$ART/gemm_bfp16w_ropea` (rope stays in OPS, unused while wqkv is
   fused, as silu_mul).
6. Measure first (not promote): experiment binary at default settings (identical to R47 expected) and with the
   setting (50 reads, basecalls vs R47, rotary_emb / wqkv stage times, the strided copy's cost); promote only on the
   human's say, then rebuild ~/p0/bin/default and re-run default_check.

## 2026-12-24 — promoted (R52)
Merged into kernels/gemm_bfp16w (`--epilogue rope_a`), nn_npu + TxModel + hip 2-D copy as planned above; default.env
`OPENFISH_NPU_GEMM_ARTIFACTS_WQKV`. Default check with nothing set (`2026-12-24_214228_default_check_r52`): 21.57 s
(R47 22.73 s), basecalls 50/50 identical; rotary_emb 1.53 -> 0 s, wqkv stage 1.91 -> 2.22 s (kernel +0.16 s, the
strided x copy +0.03 s). This folder stays as the record.
