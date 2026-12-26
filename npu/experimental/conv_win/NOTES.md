# conv_win — J-c: conv's NPU GEMM reads its im2col windows straight from the padded conv input

Copy of kernels/gemm_bf16 (fused-cast native bf16 GEMM, the gemm_native_conv tiles). `build_module(..., conv_x=(tpad, c,
s, tout))`: A is X [m / tout chunks, tpad, c] bf16 (time-major, zero-padded rows), and the L3 -> L2 A load reads
output row (chunk n, t)'s window X[n, t * s : t * s + k, :] flattened, so K is in [tap][channel] order (weights
permuted to [Cout, k, Cin]). Per DMA nothing overlaps (row stride s * c >= the K chunk), only different K chunks do.
conv1 (Cin 1: 2-byte rows, not whole 32-bit words) stays on the im2col path.

## Gotchas found (2026-12-26)
- A DMA offset map with floordiv / mod (chunk = segment // segments_per_chunk) compiled and ran but the last segment of
  every chunk read one output row late (wrong fraction = exactly 1 / segments per chunk). Fix: launch grid
  [segments per chunk, chunks] (conv has one output-column block), offsets linear in both ivs.
- build_module_gemm_cast writes the stitched func signature itself: A's type had to follow conv_x.
- nn_npu's manifest_field stops at commas: conv_x is written "<tpad>x<c>x<s>x<tout>".
- nn_npu pool sub-buffers need 4 KB-aligned offsets: a launch's chunks (m / tout * tpad * c * 2 bytes) must be a
  multiple of 4 KB (conv2 tpad 12292 -> 12304; build_artifact.py asserts it).

## Results
Kernel check (`~/p0/exp/conv_win/check/2026-12-26_093401`, random data): conv2-5 bit-identical to the default kernel fed
[tap][channel] im2col rows, corr 0.999997 with an f32 conv, ms per 1k rows 1.07 / 1.09 / 1.04 / 1.03x faster.
slorado R73 (`2026-12-26_094330_exp-convj2_jc`, with OPENFISH_NPU_CONV_ROWS=32768): conv_stack 2.20 -> 2.02 s; basecalls
9/50 identical to R70 (K summation order), accuracy median 0.970248 / mean 0.93743 / n 57 (R70 0.968647 / 0.9359 / 57).
Traced: steady batch conv 797 -> 644 ms. Artifacts: `build_artifacts.sh` (conv1 copied from gemm_native_conv).
