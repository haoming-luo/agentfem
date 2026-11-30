# Tabulated isotropic J2

Run `agentfem check`, then `agentfem run --name baseline` in this directory.
Open the published `results.xdmf` to inspect displacement, stress and plastic
strain. No project-owned constitutive adapter or nonlinear solver is needed.

The synthetic SI material has E=210 GPa, nu=0.3 and yield stresses
200, 240 and 280 MPa at equivalent plastic strains 0, 0.002 and 0.01.
The table is piecewise linear with a constant tail; its first strain is zero.
These are yield stress versus **plastic** strain, not total-strain test data.

A unit cube extends by 0.008 m with free transverse contraction. Independent
uniaxial equilibrium gives `E*(epsilon-p)=Y(p)`. The case verifies the final
axial stress to relative error 1e-8 before publishing its result.

The material uses the existing J2 state, structural Newton solver and energy
ledger. At a table knot the algorithmic tangent uses the right branch. This
example verifies a small-strain material implementation; it is not alloy
calibration or a finite-strain forming model.
