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
