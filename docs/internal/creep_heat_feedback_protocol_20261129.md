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
