# Rotated tetrahedral heat patch

[Cast3M input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/equ_chaleur3Dtet.dgibi)
SHA-256: `c6de7da2ca7450135fc78f8212571898ca5a02f52c77aafe9c6efb30e384f8e5`.

Run `agentfem check`, then
`agentfem run --name patch --require-claim LINE_nodal_rms --require-claim QUAF_nodal_rms`.
Both nodal RMS errors must be strictly below 1e-14. The source tests this
bound but comments out its error stop. The command enforces both claims.

This is an analytic patch comparison. Continuous P1 and P2 use a structured
tetrahedral split, fixed Gaussian realization and direct solve, not Cast3M's
VOLU mesh, random sample or Crout implementation. No dimensions are supplied.
For the negative control append `-- --omit-xy` to the run command.
