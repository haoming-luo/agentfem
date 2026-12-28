# Rotated quadrilateral heat patch

[Cast3M input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/equ_chaleur2D.dgibi)
SHA-256: `a4b9c8873d32a0f1f8387fe047a206f2819a04466b9aa23b4fd9e67b9dde0c6e`.

Run `agentfem check`, then `agentfem run --name patch --require-verified`
with serial PETSc and Gmsh. Append `-- --delta 2.0` for a uniform offset,
or `-- --omit-xy` to break only the QUAF trace (expected exit 3).

The [NAVI families](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/notice/navi.notice)
use Q2 (QUAF), Q1 on four subcells (MACR), and Q1 (LINE). Each runs LU
(nodal RMS < 1e-14) and CG, BiCGSTAB and GMRES(50) with no, diagonal or
incomplete factor preconditioning (RMS < 1e-12). Only LU fields are saved.

Each iterative solve also checks the [KRES](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/notice/kres.notice)
criterion `||b − Ax||₂ / ||b||₂ ≤ 1e-13` on the assembled system. PETSc
uses a tighter internal tolerance of 1e-14 because its reported norm may
be preconditioned or estimated. Try `-- --delta 2.0 --rtol 1e-13` to see
where solver convergence alone can miss the target on a given machine.

These are **30 of 66** comparable analytic checks, not identical algorithms.
Gmsh replaces SURF, the Gaussian sample is fixed, and PETSc uses ICC(0)
for CG and ILU(0) for the other iterations. D-ILU, MILU, ILUT and ILUT2
are outside this subset. Values are dimensionless.
