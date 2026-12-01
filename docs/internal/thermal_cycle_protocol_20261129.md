# Solved heating–cooling cycles: frozen verification protocol

This extends the one-way thermal-creep checks to reversing thermal stress.
It is a manufactured numerical reference, not a material calibration.
Use the existing restrained cube and Arrhenius material from
`test_transient_heat_to_creep.py`, with E=200000 MPa, alpha=1e-5/K,
A(400 K)=1e-4/s, Q=40000 J/mol, n=3, sigma_ref=100 MPa.

Insulated uniform heat conduction with rho*c=1 and volumetric source
`25*pi*sin(pi*t)` gives `T=400+25*(1-cos(pi*t))` K for 0–4 s.
The source changes sign: cooling removes heat, not negative material
dissipation. Solve this heat problem first and transfer accepted field history.
Both heat and creep use 64/128/256 windows; no analytic temperature is passed
into the FE material. The independently integrated stress equation is
`sigma_dot=-E*(alpha*T_dot+A(T)*(sigma/100)^3)`, initially stress-free.

Freeze gates before execution:

- Reference ODE DOP853/Radau agreement <=1e-7 MPa at 257 common times.
- Maximum temperature error / 50 K and stress error / 100 MPa decrease
  with refinement; final errors each <1%.
- Both tensile and compressive stress occur; lateral stress <=1e-6 MPa.
- Over the recorded interval [0.25,4] s, synthetic creep damage integrates
  `abs(sigma)**3/1e9` independently. Final relative error <5% and decreasing.
- Same-point TEMP/S histories retain matching physical-time axes and units.
- Mid-cycle checkpoint continuation agrees with the identical uninterrupted
  discretization to relative 1e-10, absolute 1e-9 for stress and temperature.

No fatigue extrapolation to an infinite periodic life and no generated-heat
feedback are inferred. This checks that cooling, stress sign changes and
source history recovery work through the existing public workflow.

## First execution and time refinement

At 64/128/256 windows the normalized temperature errors are
5.06948%/2.49454%/1.23722%, stress errors
5.33889%/2.71116%/1.36371%, and damage errors
1.94870%/0.82302%/0.37307%. The 256-window temperature and stress fail the
unchanged 1% gate. Their near-first-order reduction is consistent with the
backward-Euler heat and creep integration. The mid-cooling restart already
passes. Initial evidence: `2026-11-29-thermal-cycles-initial.xml`.

Extend the same comparison to 512 windows, retaining all earlier levels.
No source amplitude, material, reference ODE or tolerance changes. Also
compare the solved temperature to the independent right-endpoint sum of
the prescribed heat supply (absolute 1e-8 K) to separate expected temporal
discretization from a field-transfer or source-assembly error.

## Refined acceptance

The 512-window errors are 0.616102% temperature, 0.683739% stress and
0.176859% damage. All frozen gates pass. The independent damage reference
is 0.0005556731995194243. The discrete heat-supply sum agrees within 1e-8 K
at every level; both tensile and compressive phases and restart pass.
Seven cycle and original-ramp checks passed against the isolated installed
candidate in 80.54 s (`2026-11-30-thermal-cycles-refined.xml`).
