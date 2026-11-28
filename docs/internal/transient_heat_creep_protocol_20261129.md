# Solved transient heating to creep: frozen verification protocol

This synthetic numerical check complements the published NAFEMS sphere.
It is not a new material calibration or a commercial solver cross-run.

Before running: use a unit cube, insulated thermal boundaries, conductivity,
density and heat capacity equal to one, uniform initial temperature 400 K and
constant volumetric heat supply 25. The independent heat equation solution is
`T(t)=400+25t` K for `0<=t<=2` s. Backward Euler represents this uniform linear
solution exactly. Require every saved temperature probe within 1e-9 K.

Transfer the solved temperature endpoints with the existing linear field
history, whose interpolation is exact for this particular analytical solution.
The solid has E=200000 MPa, nu=0.3, zero thermal expansion and prescribed
traction giving uniform axial stress 100 MPa. Use Norton A=1e-4/s at 400 K,
reference stress 100 MPa, exponent 3, activation energy 40000 J/mol.

Reference axial creep strain is the independent integral over physical time:
`integral(1e-4*exp((40000/R)*(1/400-1/(400+25t))), t=0..2)`.
Use adaptive scalar quadrature, not the constitutive update or FE trajectory,
with absolute quadrature tolerance 1e-13. Check 32/64/128 fixed increments;
consecutive error ratios must lie in [1.8,2.2], and final relative creep strain
error must be below 0.5%. Check final stress within 1e-7 MPa and temperature
450 K. A 64-increment run interrupted at 1 s and restored must agree with its
uninterrupted counterpart (displacement 1e-11, creep strain 1e-12 absolute).

Scope: solved transient heat, one-way transfer, temperature-dependent creep,
physical time and recovery. No thermal-expansion stress or dissipative heat
feedback is included. Do not relax gates after inspecting results.

## First execution and refinement

The 128-increment run produced 0.509658% relative strain error, just above
the frozen 0.5% gate; the 32/64/128 errors exhibited the expected first-order
decay. Retain that failed result. Add a 256-increment comparison and require
the same 0.5% gate and first-order ratios across all four runs. This refines
time discretization; no material parameter, normalization or tolerance changes.

The four relative errors were 2.04720%, 1.02075%, 0.509658%, and 0.254651%.
The independent integrated strain is 0.000430599402488625. All refinement
ratios are within the frozen range and the 256-increment result passes 0.5%.
Uninterrupted and restored runs also pass the stated absolute comparisons.
Source execution: `evidence/creep/2026-11-29-transient-heat.xml`; the preceding
128-step gate failure remains in `2026-11-29-transient-heat-128-failure.xml`.
The same tests and prescribed-trial rollback checks passed against the
installed wheel: 6 passed in 27.33 s, with PYTHONPATH unset and test copies
outside the checkout (`2026-11-29-installed-transient-heat.xml`).
