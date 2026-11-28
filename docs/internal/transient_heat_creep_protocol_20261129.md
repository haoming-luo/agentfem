# Solved transient heating to creep: frozen verification protocol

This synthetic numerical check complements the published NAFEMS sphere.
It is not a new material calibration or a commercial solver cross-run.

Before running: use a unit cube, insulated thermal boundaries, conductivity,
density and heat capacity equal to one, uniform initial temperature 400 K and
constant volumetric heat supply 25. The independent heat equation solution is
`T(t)=400+25t` K for `0<=t<=2` s. Backward Euler represents this uniform linear
solution exactly. Require every saved temperature probe within 1e-9 K.

Transfer the accepted solved temperature snapshots with the existing linear field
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

## Accepted-history life consumer: frozen check

Use the existing `heat_step.capture_history` to retain all accepted heat
snapshots and inherit the model clock automatically. No project-owned
sampling loop is needed. Record stress and temperature at the same raw
constitutive point in a 32-increment structural run. The first accepted
sample is at 0.0625 s; assess only [0.0625,2] s, not an invented initial stress.

Supply a synthetic rupture curve
`tR=1000*(100/sigma)^3*exp(-(40000/R)*(1/400-1/T))` seconds. The independent
damage reference is scalar adaptive quadrature of `1/tR(100,400+25t)` on
the recorded interval. The existing consumer's 1/2/4 subdivisions must
show error ratios in [3.5,4.5] and final relative damage error below 1e-5.
Retain the original sampling gap (0.0625 s), point identity and stress array.
Reject mixed material locations and any dwell starting before recorded coverage.
This verifies time-fraction integration and source identity, not an empirical
rupture law, fatigue interaction or a certified engineering lifetime.

### Execution

Independent damage on the recorded interval is 0.004242006540512641.
The 1/2/4-subdivision relative errors are 1.13450336e-4, 2.83627286e-5
and 7.09068932e-6. Ratios and the unchanged 1e-5 final gate pass. Mixed-point
temperature and out-of-coverage dwells are rejected. Source arrays and sample
spacing remain unchanged. Restart additionally preserves every accepted
S/E/CE/CEEQ/TEMP sample and its units, not only the final displacement.

All three transient heat/creep/life tests passed in the ordinary installed
wheel environment with PYTHONPATH unset (28.56 s), including automatic heat
history capture. Evidence: `evidence/creep/2026-11-29-installed-transient-heat-life.xml`.
This is a bounded synthetic verification of the existing life consumer.

## Restrained thermal expansion: additional frozen protocol

Retain the solved uniform ramp and all material/rate constants above. Set
thermal expansion to 1e-5/K relative to 400 K, constrain axial displacement
on both end faces, remove axial traction, and keep lateral faces traction-free.
The initial state is stress-free. The independent uniaxial equations are

`sigma_dot = -E * (alpha * 25 + A(T) * (sigma/100)^3)`,
`epsilon_creep = -sigma/E - alpha*(T-400)`.

Integrate the scalar ODE with DOP853 at rtol 1e-11, atol 1e-12, independently
of the FE constitutive update. Compare the entire accepted stress history,
not just its endpoint, at 32/64/128 increments. Normalize maximum stress
error by E*alpha*50 = 100 MPa; require first-order error ratios in [1.7,2.2]
and final error below 1%. Require final axial creep error below 1% of the
thermal strain 0.0005, lateral stresses within 1e-6 MPa of zero, and no
tensile axial stress. This extends the verification to stress generated by
thermal restraint; it is still one-way heat transfer, not dissipative heating.

### Restrained-heating execution

The independent final axial stress is -79.58029729990679 MPa. The maximum
history errors at 32/64/128 increments, normalized by 100 MPa, are
0.731888%, 0.369170% and 0.185411%. First-order ratios and the unchanged
1% gate pass. Final axial creep error / 0.0005 is also 0.185411%; all lateral
stress and sign checks pass. The source check exited 0 in 11.57 s:
`evidence/creep/2026-11-29-restrained-heating-source.xml`.

All four heat/creep/history checks then passed against the final installed
candidate with PYTHONPATH unset (44.92 s, exit 0), including this restrained
case and the existing load-controlled, restart and life-consumer checks.
Record: `evidence/creep/2026-11-29-restrained-heating-installed.xml`.
