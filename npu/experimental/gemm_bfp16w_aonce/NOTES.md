# gemm_bfp16w_aonce — notes (append-only)

## 2026-12-24 — idea (step 4, microkernel part)
Step 4 of the plan is "bfp16 activations": today each A block is converted bf16 -> bfp16ebs8 inside the K loop for
every N pair it meets (colB / 2 = 4 times at tile_n 64), with a multiply by 1.0 to move A1 into an accumulator
(disassembly R40: 6 bundles per step for 4 MACs). This experiment converts the call's A tile once into an L1 scratch
and makes the K loop loads + 4 MACs. Same conversion, so the output should be bit-identical.
Not this experiment: activations arriving already packed from the producer (saves A bytes in DDR / L2 / L1; needs a
bfp16 packer in front of every GEMM, matching the hardware's rounding, and a packed-A data layout in the design).
Gates: `../compare_bfp16w.py --candidate experimental/gemm_bfp16w_aonce`, ktrace fc1, slorado 50 reads.
