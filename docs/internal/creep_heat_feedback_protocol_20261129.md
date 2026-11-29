# Creep heat feedback: bounded admission protocol

This is the next gate, not an assertion that two-way inelastic heating already
exists. Reuse the existing thermal Step, creep state transactions and common
staggered iteration; do not introduce a project-owned solver.

## Source and definition

[COMSOL 6.4, Creep and Viscoplasticity](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.039.html)
defines creep dissipation from the stress–creep-rate contraction, with energy
density obtained by time integration. The first implementation should be
limited to the supported isotropic Norton/Arrhenius model without stored
hardening energy. General user materials need to declare their own dissipative
energy contract before they can supply heat.

[Abaqus, Fully Coupled Thermal-Stress Analysis](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-couptempdisp.htm)
distinguishes user-declared heat conversion from simply enabling thermal
coupling. It also treats backstress-dependent plasticity differently from
basic plastic work. Consequently, neither the full plastic work nor the
backward-Euler numerical dissipation may silently be used as heat. A conversion
fraction must be explicit and dimensionless in consistent SI units.

## Gate A: current dissipative-energy foundation

Before implementing feedback, use the existing structural Norton fixture.
At fixed strain, E=200000, |sigma0|=200, A=1e-4, sigma_ref=100, n=3,
duration=2. Verify tension and compression at 32/64/128/256 increments.
The continuous stress magnitude is
`s(t)=(s0^-2+2*E*A*t/sigma_ref^3)^(-1/2)`.
The independent dissipated energy per unit volume is
`(s0^2-s(t)^2)/(2E)`.

Require positive increments, decreasing error, final relative error <1%, and
the exact discrete identity
`initial elastic - final elastic - recorded creep dissipation
 = sum((s[k]-s[k-1])^2/(2E))`
within 1e-9 absolute. This last term is the integration defect, not heat.
The existing constant-stress fixture must give `sigma*A*t=0.02` per unit
volume to relative 1e-8. These are pre-frozen numerical gates.

## Gate B: bounded coupled execution (pending)

Start with one same-mesh 3D isotropic material, small strain, constant E/rho/c,
explicit heat fraction, no plastic hardening, contact, remeshing or finite
strain. At each trial window restore the same committed creep state, update
temperature/rate, solve mechanics and heat, then jointly accept or roll back.
Thermal source accumulation must occur once per accepted window, not per
fixed-point iteration. Record generated heat, conducted heat and thermal
storage separately from numerical integration defects.

Admission references: (1) constant-stress constant-rate adiabatic heating,
linear temperature rise; (2) Arrhenius feedback against an independently
integrated two-variable ODE; (3) prescribed-temperature/zero-conversion limits;
(4) forced rejection, retry and restart; (5) spatial heat conduction with a
known source. Freeze each fixture and tolerance before its implementation test.
Do not claim this gate from Gate A or from the existing linear thermoelastic
procedure.

## Gate A evidence

`evidence/creep/2026-11-29-creep-dissipation-foundation.xml`: three tests pass.
Both tensile and compressive relaxation give relative dissipation errors
2.25711%, 1.15069%, 0.58113%, 0.29205% for 32/64/128/256 increments.
The independent continuous value is 0.07619047619047618 per unit volume in
the declared stress units. The discrete integration-defect identity and the
constant-stress value pass. No heat-feedback functionality is inferred from
these foundation checks. The next implementation starts at Gate B.

## Implementation review, 2026-11-30 (not yet admitted)

The existing `StaggeredFieldIteration` already provides field-wise fixed-point
convergence and relaxation. It deliberately does not own accepted state.
The thermoelastic Procedure supplies the joint transaction pattern, and
`ImplicitCreepStep` supplies constitutive trials and accepted energy records.
Reuse those responsibilities; do not run and commit an ordinary creep solve
inside each outer thermal iteration.

Two details must be addressed before adding a coupled provider:

1. Prescribed temperature/history is currently part of the creep input identity.
   A solved temperature is instead evolving state. The coupled identity must
   freeze material, heat fraction, capacity, boundary histories and layout;
   its checkpoint must jointly store displacement, absolute temperature,
   material state and accepted time. Do not weaken ordinary prescribed-field
   identity checks or use a mutable field hash as a fixed input identity.
2. The source is the current trial's physical `beta * sigma:DeltaCE / dt` for
   the admitted pure-creep material. Assemble it on the existing quadrature
   layout. Never use a smoothed visualization field, cumulative dissipation
   divided by one increment, or the backward-Euler mechanical energy defect.

The first public route should remain Model/Step based with explicit SI units
and absolute Kelvin temperature. Use the existing heat operator and prepared
linear solver. Each outer iteration reuses the same committed material state;
accept only after both mechanical and thermal residuals meet their declared
tolerances. Commit the source ledger once. Rejection, cancellation and restart
must restore both participants, not merely their visible fields.

For the first independent adiabatic fixture, freeze E=2e11 Pa, nu=0.3,
sigma=1e8 Pa, A(400 K)=1e-3/s, sigma_ref=1e8 Pa, n=3,
rho*c=4e4 J/(m3 K), beta=0.9, duration=2 s and alpha=0. For Q=0,
the exact rise is 4.5 K. For Q=40000 J/mol, use the independent implicit
integral `integral(1/A(T), T0..T)=beta*sigma*t/(rho*c)` plus
`epsilon_c=(rho*c)*(T-T0)/(beta*sigma)`. These are synthetic verification
parameters, not a P92 material card. Before implementation, add tolerances,
time refinement and the conduction fixture to Gate B; no pass is claimed yet.

The [COMSOL adiabatic-heating documentation](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_solid.07.103.html)
explicitly separates heat capacity, conversion fraction and dissipative source
selection. This supports an explicit source contract rather than assuming
every inelastic work channel is heat. Its local adiabatic equation alone is
not verification of our spatially conducting coupled solver.

## Frozen Gate B comparison details

These targets are set before implementing the coupled provider. Use 64/128/256
equal physical windows for the adiabatic case above. For nonzero activation
energy, independently solve the stated scalar integral by adaptive quadrature
and root finding, and cross-check with an ODE integrator. Require final
temperature-rise and accumulated-creep relative errors below 1%, decreasing
temporal error, and generated heat versus capacity storage within relative
1e-8 in the insulated domain. For Q=0 the constant-stress source is constant;
temperature rise should match 4.5 K within absolute 1e-8 K. Zero conversion
must keep temperature at 400 K and match the existing isothermal creep path.
Initialize the mechanical field in constant-stress elastic equilibrium at
400 K before advancing the physical clock. An unintended first-step load ramp
would be a different reference history, not a coupled-solver error.

For spatial conduction, use Q=0, the same constant axial stress/rate, alpha=0,
and a 0.01 m long prism. Set both axial end temperatures to 400 K, insulate
the sides, and use conductivity 10 W/(m K), rho*c=4e4 J/(m3 K). The uniform
source is 9e4 W/m3. The independent transient solution for theta=T-400 is

`theta(x,t) = sum over odd n of 4*q*L^2/(k*pi^3*n^3)
             * (1-exp(-k*n^2*pi^2*t/(rho*c*L^2))) * sin(n*pi*x/L)`.

Its stationary midpoint rise is 0.1125 K. Compare at fixed stations
x/L={0.25,0.5,0.75} and t={0.05,0.1,0.5,2} s. Verify reference-series
truncation separately, then use 8/16/32 axial cells and 128/256/512 windows;
hold the other resolution fixed while refining. Require temperature maximum
absolute error normalized by 0.1125 K below 1% at the final resolution, and
generated heat = storage + boundary outflow to relative 1e-8. Use assembled
Dirichlet reactions for the discrete heat ledger rather than differentiating
a recovered nodal temperature and calling it exact energy balance.
If the declared refinement ladder misses the frozen accuracy gate, retain that
failure and extend resolution; do not remove the early-time stations or loosen
the gate after inspecting the result.

Fault injection must cover each outer solve, source publication and final
joint commit, followed by retry and restart against the uninterrupted path
(relative 1e-10, absolute 1e-12 for the declared fields/history). This is a
pending admission plan; no result is claimed from the reference equations.

MOOSE's [heat-source kernel](https://mooseframework.inl.gov/docs/doxygen/modules/classPlasticHeatEnergy.html)
also separates the scalar heat-conversion coefficient from the supplied
inelastic-power field. This supports reusing our existing source/Step contracts,
not introducing a second project-level solver. Its plastic-work convention
does not automatically qualify a hardening material's physical dissipation.
