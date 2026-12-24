# gemm_bfp16w_aonce — notes (append-only)

## 2026-12-24 — idea (step 4, microkernel part)
Step 4 of the plan is "bfp16 activations": today each A block is converted bf16 -> bfp16ebs8 inside the K loop for
every N pair it meets (colB / 2 = 4 times at tile_n 64), with a multiply by 1.0 to move A1 into an accumulator
(disassembly R40: 6 bundles per step for 4 MACs). This experiment converts the call's A tile once into an L1 scratch
and makes the K loop loads + 4 MACs. Same conversion, so the output should be bit-identical.
Not this experiment: activations arriving already packed from the producer (saves A bytes in DDR / L2 / L1; needs a
bfp16 packer in front of every GEMM, matching the hardware's rounding, and a packed-A data layout in the design).
Gates: `../compare_bfp16w.py --candidate experimental/gemm_bfp16w_aonce`, ktrace fc1, slorado 50 reads.

## 2026-12-24 — result: slower, rejected
`compare_bfp16w.py` (`~/p0/exp/gemm_bfp16w_aonce/compare/2026-12-24_120043/`), herd 8x4, default settings: output
bit-identical at all 5 shapes, gates pass, but **0.55-0.62x** the default's speed (ms/launch default -> aonce: fc1
21.12 -> 33.86, fc2 8.05 -> 13.54, wqkv 7.22 -> 12.90, out_proj 4.89 -> 8.90, upsample 4.94 -> 9.06).
Why (from R40's disassembly of the default K loop): the A conversions (`vconv.bfp16ebs8.fp32`) and the A loads ran
in VLIW slots alongside the MACs, so they were nearly free; this version adds a serial pre-pass (load, convert, store
per 8x8 block) and replaces two plain vector loads per step with two block-stream pops from the scratch, which
compete with B's pops. Converting A once is not where the K loop's time goes; not pursued further (a ktrace of this
build would show the pre-pass, not done).
