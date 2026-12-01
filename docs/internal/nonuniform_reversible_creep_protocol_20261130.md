# Nonuniform reversible creep: continuum combination gate

Status: frozen gates passed in source and isolated installation. Synthetic SI problem, no P92 fit and
no claim of an executed commercial comparison. Reuse the admitted heat
equation and ordinary creep Step; the independent reference is not a second
runtime solver.

## Problem

A prismatic body has length L=0.01 m and square width 0.001 m. Constrain the
two transverse displacement components everywhere. Fix u_x at x=0 and apply
constant axial traction S=1e8 Pa at x=L. End temperatures are 400 K; all other
thermal faces are insulated. Initial temperature is
T(x,0)=400+10*sin(pi*x/L), initial creep is zero. Initial axial displacement
is the integral of elastic equilibrium strain. Use the same continuous
temperature/displacement fields and full quadrature as the existing route.

E=2e11 Pa, nu=.3, alpha=3e-5/K, C_sigma=1e6 J/(m^3 K),
k=10 W/(m K), beta=.9, A_ref=1e-3/s, sigma_ref=1e8 Pa, n=3,
Q=60000 J/mol, R=8.31446261815324 J/(mol K), reference T=400 K.
Duration is 2 s. Mechanical properties and conductivity are constant.

## Independently reduced equations

Let c=epsilon_creep_xx, with transverse creep strains -c/2, and
M=K+4G/3, a=2G/M, b=3GK/M, d=6GK*alpha/M. Then

    q = sigma_xx-sigma_yy = a*S-b*c+d*(T-400)
    r = A_ref*exp(Q/R*(1/400-1/T))*sign(q)*(abs(q)/sigma_ref)^n
    c_dot = r
    [C_sigma-2*alpha*d*T]*T_dot
        = k*T_xx + [beta*q-d*T]*r
    epsilon_xx = [S+2G*c+3K*alpha*(T-400)]/M
    sigma_yy = sigma_zz = S-q; sigma_xx = S.

The tensor stress trace derivative is 2*b*c_dot-2*d*T_dot; substituting it
into the admitted reversible heat equation yields the temperature equation.
Do not replace q with axial traction S in the creep rate: transverse restraint
creates a genuinely triaxial stress. The coefficient C_sigma-2*alpha*d*T is
the constrained-path capacity, distinct from the local full constant-strain
capacity check. Both must be positive in this fixture.

## Reference and gates

- Independent centered finite differences, 100/200/400 axial intervals;
  sparse BDF and Radau cross-check at 200. Reference normalized temperature
  change between 200/400 <1e-4 of the initial 10 K excursion; creep and stress
  reference relative L2 changes <0.1%. Tight ODE tolerances are not by
  themselves evidence of spatial convergence.
- FEM meshes 8/16/32 axial cells at 512 physical windows; compare temperature
  at common x stations, cell-mean transverse stress and cell-mean axial creep
  against the independent continuum reference, not recovered extrema.
- Finest maximum temperature error/10 K <1%, transverse-stress relative L2
  <1%, axial-creep relative L2 <2%. Spatial differences decrease.
- On 32 cells, use 128/256/512 windows. Consecutive differences decrease;
  do not require a misleading exact ratio when temporal and spatial errors
  cancel. All physical heat/free-residual gates stay at 1e-8.
- Record actual observation times, accepted/rejected windows and initial
  displacement projection error. Do not retune the reference material or
  normalize by a convenient final near-zero quantity after seeing errors.
- Reuse the existing failure/restart/installed evidence for unchanged
  infrastructure; independently exercise this combined spatial fixture before
  expanding the reported validated scope.

This gate complements the already verified uniform Arrhenius relaxation and
creep-free nonlinear diffusion. Its derivation and source convention are
linked from the [reversible protocol](thermo_creep_reversible_protocol_20261130.md).

## Isolated prototype evidence

The independent reference and all spatial/time gates first passed against the
isolated thermal-batch prototype, before its subsequent source promotion. Three
checks completed in 68.14 s; exact properties are in
`evidence/creep/2026-11-30-nonuniform-coupled-gate.xml`.

- FD temperature changes: 1.89825e-5 and 4.74555e-6 of 10 K. Creep and
  transverse-stress fine-reference relative changes: 3.84437e-6 and 1.65783e-6.
  The independent Radau/BDF check passes.
- FEM temperature errors at 512 windows: 0.444117%, 0.0903357%, 0.133503%
  for 8/16/32 cells. The middle mesh has partial space/time cancellation;
  do not describe this as monotonically decreasing total error.
- Consecutive spatial differences are 0.403025% and 0.100536%; consecutive
  time differences on 32 cells are 0.286101% and 0.145914%. Both decrease.
- Finest cell-mean creep relative L2 is 0.381008%; transverse stress is
  0.213523%. Both pass the predeclared 2%/1% gates. All nominal windows are
  accepted and all heat/free-residual checks pass at 1e-8.

The initial displacement integrates the piecewise-linear FE temperature using
the trapezoidal rule, preserving weak initial axial equilibrium. This is a
projection of the same analytic initial condition, not a fitted initial stress.
The same numerical implementation is now promoted. All three benchmark checks
pass in the source admission (whose separate contact-output assertion failed
and was fixed independently) and the 36-test isolated-installed selection in
`evidence/creep/2026-11-30-thermal-batch-installed.xml`. The permanent benchmark
is `tests/test_creep_heat_nonuniform_reference.py`. Broad final regression
remains a separate engineering gate.
