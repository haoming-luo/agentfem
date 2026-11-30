# Creep heat feedback: bounded admission protocol

This records the predeclared admission gate and subsequent implementation
evidence. The bounded route reuses heat operators, creep state transactions and
the common staggered iterator; it does not introduce a project-owned solver.

**Current status:** bounded Gate B passes; see [final acceptance](#final-bounded-acceptance-2026-11-30).
Earlier design decisions and failed experiments below remain historical evidence.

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

## Gate B: bounded coupled execution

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

## Pre-implementation review, 2026-11-30

The following records the initial design decision; the final bounded admission
and installed evidence appear at the end of this document.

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

Implementation decision (2026-11-30, before numerical execution): extend the
ordinary creep Step with explicit `heat_fraction`, a scalar temperature unknown,
and separate `thermal_constraints`. Reuse conductivity and heat capacity from
the material's constant thermoelastic properties, the shared heat operators,
prepared linear problem, staggered iterator and existing creep acceptance
controller. No new public Study or project-side time loop is needed. The first
admission is serial Cartesian 3D, homogeneous pure power-law/Arrhenius creep,
constant thermal properties and zero thermal expansion (reversible thermoelastic
heating is a separate contribution). Thermal strong values are constant.
Unsupported plastic/hardening, regional, nonzero-expansion and MPI combinations
must reject explicitly. Existing prescribed-temperature creep is unchanged.

Use strict outer field tolerances and additionally check the assembled free
thermal residual after the final material/source update. The thermal source,
temperature, heat ledger and creep state belong to the existing accepted
increment transaction. The same checkpoint stores both fields and the heat
ledger; solved temperature is state rather than a frozen prescribed input.
The initial-temperature field, thermal properties, boundary data and conversion
fraction remain scientific identity. Fixed-point failure uses ordinary cutback.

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

### Numerical normalization decisions retained during implementation

The first SI patch used a 1e-8 N absolute Newton tolerance for a 1e8 N load.
At the fifth window it stagnated at 1.083e-8 N (about 1e-16 of applied load).
The fixture now uses 1e-6 N absolute and 1e-12 relative Newton tolerances;
the independently frozen temperature/creep/energy gates above are unchanged.
This is dimensional residual scaling, not a change to the reference accuracy.

The zero-conversion test exposed a separate zero-denominator problem in the
heat ledger, even after rewriting the heat equation in temperature increments.
Report the roundoff allowance `64*eps*integral(rho*c*T)` explicitly in joules.
Heat acceptance uses the original relative 1e-8 gate with normalization
`max(abs(generated), abs(storage), abs(outflow), roundoff/1e-8)`, equivalent to
an absolute roundoff allowance only when the physical exchanged heat vanishes.
Store this normalization alongside the residual; do not label a roundoff-scaled
zero-source check as a nonzero-source relative conservation measurement.
The absolute-temperature increment form avoids subtracting two assembled
large heat-capacity vectors and retains the same backward-Euler equation.

### Additional coupled relaxation discriminator (frozen before execution)

Retain the SI material, beta, initial temperature and 2 s duration above, but
hold axial total strain at +/-0.0005 after an equilibrated elastic preload
of +/-1e8 Pa. Lateral faces remain traction free and the body is insulated.
Use Q=40000 J/mol. The independent scalar ODE is
`ds/dt=-E*A(T)*(s/sigma_ref)^3`, with
`T=400+beta*(s0^2-s^2)/(2*E*rho*c)` for its continuous solution.
Cross-check two independent ODE integrations (DOP853/Radau). Compare at all
accepted stations for 64/128/256 increments, with final stress error normalized
by |s0| and temperature error by the continuous final rise; both must decrease
and finish below 1%. If needed retain the failed ladder and refine further.

This test discriminates actual dissipative heating from the backward-Euler
elastic integration defect: the discrete gap between lost elastic energy and
generated_heat/beta must equal `sum((s[k]-s[k-1])^2/(2E))` per unit volume.
Require relative 1e-8 for that identity and for the cumulative heat ledger.
Tension and compression must produce the same nonnegative heat, with opposite
stress/creep signs. This is still a numerical fixture, not experimental data.

MOOSE's [heat-source kernel](https://mooseframework.inl.gov/docs/doxygen/modules/classPlasticHeatEnergy.html)
also separates the scalar heat-conversion coefficient from the supplied
inelastic-power field. This supports reusing our existing source/Step contracts,
not introducing a second project-level solver. Its plastic-work convention
does not automatically qualify a hardening material's physical dissipation.

## Numerical evidence, 2026-11-30

The original frozen targets above are retained. These measurements come from
the initial scientific runs; final-code, installed-use and recovery gates
remain separately recorded rather than inferred from them.

| Reference | Refinement | Measured error | Gate |
| --- | --- | --- | --- |
| Adiabatic Arrhenius temperature rise | 64 / 128 / 256 windows | 0.120806% / 0.060344% / 0.030157% | Decreasing, final <1% |
| Restrained Arrhenius relaxation, either load sign | 64 / 128 / 256 windows | Stress 1.087259% / 0.559056% / 0.283655%; temperature 2.947843% / 1.522669% / 0.774366% | Both decreasing, final <1% |
| Conducting prism, 32 cells | 128 / 256 / 512 / 1024 windows | 5.918720% / 3.186846% / 1.676577% / 0.840572% | Final <1% at all specified stations |
| Conducting prism, isolated spatial error at 512 windows | 8 / 16 / 32 cells | 0.461014% / 0.114856% / 0.028680% | Decreasing spatial error |

The independent final adiabatic temperature is 404.83211976983273 K. The
continuous relaxation temperature rise is 0.5006791588534725 K. The constant
source fixture satisfies its original absolute 1e-8 K target.

The initial conduction ladder **failed** its 1% target at 512 windows.
`2026-11-30-creep-heat-conduction-first.xml` retains that failure. Extending
to 1024 windows passes without dropping the early 0.05 s observation. At
fixed 512 windows, spatial and temporal errors partially cancel; total errors
therefore increase with spatial refinement. To isolate spatial error, apply
backward Euler analytically to each continuous Fourier mode using exactly the
accepted time windows: replace `exp(-lambda*t)` by
`product(1/(1+lambda*dt))`. This independent spatial reference gives the
approximately fourfold decrease above. The final 1% gate still compares with
the original continuous-time series, not this discrete-time reference.

Evidence is under `evidence/creep/`: `2026-11-30-creep-heat-first.xml`,
`2026-11-30-creep-heat-relaxation-first.xml`, and
`2026-11-30-creep-heat-conduction-extended.xml`. The last file also contains
an output-test harness failure (obsolete reader-key assumption), corrected in
`2026-11-30-creep-heat-output.xml`; it is not a failed conduction gate.
Earlier recovery/contract files retain the zero-source normalization failure
and test-interface corrections. Do not count superseded partial passes as a
final whole-batch pass.

### Physical-clock source check (predeclared)

Keep the insulated constant-stress SI fixture, set Q=0 and time exponent m=1
with reference time 1 s. Then `A(t)=(0.001/s)*(t/(1 s))` and the exact rise,
with t numerically expressed in seconds, is `0.9*1e8*0.001*t^2/(2*4e4)` K. For uniform
backward-Euler windows, the final rise at 2 s is exactly `4.5*(1+1/N)` K.
Verify N=32/64/128, decreasing error and final continuous-solution error <1%,
while matching the discrete identity within absolute 1e-8 K. Recover at 1 s
and finish on the same accepted grid; require temperature and creep agreement
at relative 1e-10/absolute 1e-12. This checks that joint restart does not reset
the creep clock; it is not a new material model.

The initial 128-window check failed the discrete-temperature identity by
1.3097406e-8 K against its frozen 1e-8 K limit. Its continuous-solution error
was within 1%; the failed discrete gate was retained rather than relaxed.
Holding physics fixed and tightening only the local material root tolerance
from 1e-12 to 1e-14 reduced the discrete error to 1.8866331e-10 K. A separately
constructed known material root at dt=1/64 s reproduced a 6.0831470e-9 relative
increment error, without a thermal equation or structural trajectory.

The original local residual normalization used `max(1, bracket, increment,
dt*rate)`. That unit-strain floor permits disproportionately large relative
error for small creep increments. The implementation now scales by the actual
local strain bracket/increment/rate, with only the smallest normal floating
value as a zero guard. Scalar and batch paths use the same rule. No material
parameter, time grid or scientific gate changes. Known-root tests cover both
Pa and MPa representations. The in-memory candidate first passed 17 root/clock
tests (`2026-11-30-creep-heat-relative-local-experiment.xml`); final source and
installed impact checks must independently confirm it.

The pre-polish full-regression attempt was intentionally interrupted after
2248 passes and 52 skips; pytest reported 1006.13 s and exit 2. Its XML is
retained as an **incomplete** breadth check, not full regression acceptance.
Final validation selects the changed material, thermal, state, output and
checkpoint paths; no remote CI or release is implied.

### Different field orders

The shared quadrature must integrate temperature capacity as well as the
mechanical terms. A quadratic temperature field paired with linear displacement
therefore selects degree four by default; an explicit smaller degree rejects.
The three dedicated tests check the adiabatic constant solution, the late-time
quadratic conduction profile on two axial cells, and this rejection. The
late-time continuous correction is bounded by exp(-49.35); the fixed absolute
temperature gate is 1e-8 K. All three pass, and a separate standard-output read
confirms temperature and displacement remain readable together. A discontinuous
temperature space is not admitted by the continuous-conduction operator.

## Final bounded acceptance, 2026-11-30

The serial homogeneous pure-creep route passes the frozen independent gates.
It retains the ordinary `creep_solid` / `model.step` workflow: supply a scalar
temperature unknown and an explicit conversion fraction. No project solver,
P92 parameter fitting, PR, release or daily-environment replacement is involved.
Zero thermal expansion, constant thermal properties and fixed thermal supports
remain the admitted scope. The route is experimental rather than a general
plastic-work heating implementation.

### Final-code and installed evidence

All paths below are relative to `evidence/creep/`, with prefix
`2026-11-30-creep-heat-`. Counts are per invocation, **not** a sum of distinct
tests across overlapping runs.

| Record | Outcome | Purpose |
| --- | --- | --- |
| `installed-reviewed.xml` | 73 passed, 1 skipped; process exit 0 | Final frozen candidate, all current heat/root tests and public example |
| `installed-final.xml` | 64 passed, 1 skipped | Installed numerical references, local roots, output, joint restart and rollback |
| `installed-cutback.xml` | 1 passed | Actual outer-iteration exhaustion, smaller accepted windows, fixed-grid replay |
| `installed-tetrahedra.xml` | 6 passed | Tetrahedra, linear/quadratic temperature, beta=0/0.5/1, exact conversion |
| `installed-nonuniform.xml` | 1 passed | Spatially varying temperature: independent pointwise Arrhenius-power identity |
| `local-precision.xml` | 148 passed, 1 skipped | Source numerical/state/precision regression |
| `precision-impact.xml` | 160 passed | Related material, structural, thermal and life paths |
| `cross-route-review.xml` | 163 passed | Manufactured fields, activation, joint plasticity, sinh and sequential thermal routes |
| `interface-final.xml` | 60 passed | Public example, capability, checkpoint and documentation contracts |
| `field-orders.xml`, `field-order-output.xml` | 3 + 1 passed | Capacity quadrature and readable higher-order fields |
| `evidence-plot.xml` | 9 passed | Safe legacy evidence reading; refusal to plot failed/nonconvergent acceptance |
| `final-documentation.xml` | 29 passed | Final documentation and evidence-plot checks |

The single installed scientific skip is the multi-rank scope check, not a
missing serial reference. A separate two-rank run of
`test_parallel_inelastic.py`, `test_parallel_creep_activation.py`, and the
`mpi_feedback` scope test passed eight selected tests per rank and exited zero.
It verifies existing distributed routes and collective rejection of the new
serial-only route, **not** distributed creep-heating support.

The unmodified installed candidate was built with native extensions and
installed into an isolated target. Pytest's repository `pythonpath` insertion
was disabled; imported package location and the five changed core-file hashes
matched the installed target. The candidate wheel SHA-256 is
`5922104e999b20e765140a4fd51c7048731a159e1d08c4afc6d32fa8f821a4ae`.
Its packaging version remains 0.5.0; this is an **unreleased source candidate**,
not an assertion that the published 0.5.0 contains this feature.

The ordinary `examples/creep_heat_feedback` project ran outside the checkout
through `agentfem run --supervise --timeout 180`, completed and exited zero.
`agentfem check --json` passed; `agentfem verify --json` returned no issues.
Temperature-rise error was 0.1208074% at 64 windows. The result seal is
`sha256:7b4518af5a15a6b6e208845669516747e507cca1b1e02d6abd3172d5e873bee7`.
The relocated result verified with the same seal, exercising relative output
references. The ordinary example remains the reproducible public entry point;
the local run is retained under workspace `outputs/creep-heat-feedback-20261130/installed-run`.

![Independent creep-heating refinement](../assets/creep_heat_feedback_051.png)

The figure is generated from the final installed XML, without rerunning or
fitting a solver. Panel D checks spatial convergence against the discrete-time
Fourier reference; it does not invent a new 1% spatial gate. Earlier coarse
conduction failures and the superseded local-precision failure remain above
and in their original XML. The intentionally interrupted full suite is still
incomplete; these selected gates do not replace release-wide regression.

### Reproduce and next boundary

Run `tests/test_creep_heat_feedback.py`, `tests/test_creep_return_bracket.py`
and `tests/test_creep_heat_example.py` in the normal numerical environment.
Use two ranks only for the explicit MPI rejection/unchanged distributed paths.
Render the retained evidence with
`python tools/plot_high_temperature_acceptance.py --study creep-heat --output docs/assets/creep_heat_feedback_051.png`.

Nonzero expansion and reversible thermal work have a separate
[verification protocol](thermo_creep_reversible_protocol_20261130.md).
Temperature-dependent thermal properties and regional/MPI feedback remain
separate extensions. None is silently enabled by passing this zero-expansion gate.
