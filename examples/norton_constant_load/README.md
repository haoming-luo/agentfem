# Norton constant-load structural patch

Run `agentfem run --name baseline` in this folder with AgentFEM installed.
No source checkout or project-level solver is required.

A unit cube uses small-strain elasticity (E=200000 MPa, nu=0.3), axial
traction 100 MPa and free lateral contraction. Norton parameters are
A=1e-4/s, reference stress 100 MPa, exponent 3, duration 2 seconds.
The constant stress gives exact axial creep strain 0.0002 and transverse
creep strains -0.0001. The case checks these independent values before
publishing the result. This is a numerical fixture, not a P92 material card.

The model declares N/mm/MPa/s. Displacement and stress field metadata inherit
the declared base/derived units; creep strain is dimensionless. Nodal reaction
uses N and energy histories use N mm. The generalized reaction is conjugate
to dimensionless load amplitude and therefore also uses N mm, not N.
The final accepted displacement and recovered cell fields are exported to
`results.xdmf` with its HDF5 data in the run directory. Histories remain in
the standard result record; this example does not reconstruct unsaved frames.
Recovery and 4/8/16-step comparisons are covered by
`tests/test_norton_constant_load.py` in the development repository.
