# add_rmsnorm — provenance
openfish's own kernel (not from mlir-air), promoted 2026-12-25 from `experimental/add_rmsnorm_cc` (H + B; R55).
`out = rmsnorm(alpha * x + y) * w` for SUP's deepnorm norm1 / norm2: data movement from experimental/add_rmsnorm v3
(XY [M, 2N] = [residual row | sublayer row], weight on its own channel), per-row math in `add_rmsnorm.cc`, written to
repeat the arithmetic of kernels/axpy + kernels/rmsnorm (mlir-air DSL) exactly: bit-identical on real SUP data.
Files copied unchanged from the experiment (add_rmsnorm.cc, add_rmsnorm_cc.py, Makefile); build_artifact.py only
changes its import path. Details: `experimental/add_rmsnorm_cc/NOTES.md`.
