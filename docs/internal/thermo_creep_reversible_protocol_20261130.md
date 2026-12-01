# Reversible thermal work in creep: next admission gate

Status: bounded source verification passed, including independent spatial/time
refinement and temperature-dependent creep. The ordinary isolated installed
project and 32-test installed impact gate pass. This does not admit
regional/MPI feedback, plastic hardening heat or variable thermal properties.

## Physical contract

Retain the existing small-strain, isotropic, homogeneous, serial 3D pure-creep
route, constant elastic/thermal coefficients, Kelvin and SI. Do not include
plastic hardening, temperature-dependent properties or finite strain here.
Use the material's specific heat as **constant-stress** heat capacity in this
new route, explicitly selected with
`coupling_options={"heat_capacity_basis": "constant_stress"}` when alpha is
nonzero. An unlabelled capacity must not acquire a different interpretation
silently. Denote volumetric capacity by C, linear expansion by alpha and
creep strain by ec. The equations to test are

```
sigma = Ce : (epsilon - ec - alpha*(T-Tref)*I)
C*Tdot - div(k*grad(T)) = beta*sigma:ecdot - alpha*T*tr(sigmadot)
```

The first source is nonnegative irreversible creep heating for the admitted
law; the second is signed reversible thermoelastic power. Keep both separately
in state, output and the heat ledger. Never clamp a negative reversible source
to zero or multiply it by beta. The zero-alpha equations remain unchanged.

The mechanical-only residual is not a total thermodynamic balance when thermal
strain changes: its existing external-work/elastic/creep channels omit thermal
strain work. Expose that boundary in result metadata; do not relabel the signed
reversible heat as mechanical expansion work. Uniform patches additionally
check `W_thermal = integral(alpha*trace(sigma)*dT)` independently where useful.

The stress-rate form and constant-stress capacity are documented in
[COMSOL 6.3 heat theory](https://doc.comsol.com/6.3/doc/com.comsol.help.heat/heat_ug_theory.07.007.html).
[COMSOL 6.4 thermoelastic theory](https://doc.comsol.com/6.4/doc/com.comsol.help.mems/mems_ug_sme.08.7.html)
derives the reversible contribution from entropy. These are formulation
references, not executed commercial comparisons. Read 2026-11-30.

An equivalent strain-rate formulation uses constant-strain capacity
`C_epsilon(T)=C-9*K*alpha**2*T` for bulk modulus K. Its positivity must be
checked over the admitted temperatures. Do not combine C with the existing
strain-rate heat operator without that conversion. The existing linear
thermoelastic Procedure retains its declared constant-strain convention.

## Integration and state design

Reuse the current staggered iteration and joint creep transaction. At the
beginning of a window, freeze accepted stress and temperature; every outer
iteration uses those same old values. Evaluate reversible endpoint power as
`-alpha*T_trial*trace(sigma_trial-sigma_old)/dt` at the existing quadrature
points. No recovered cell field or visualization average enters the equation.

Reuse the existing capacity/conduction solve with the sum of both sources.
Require the final free thermal residual as well as field convergence. Accepted
heat balance becomes `creep_heat + reversible_heat = storage + outflow`.
Record each contribution and its units. Backward-Euler integration defects
remain distinct from physical heating.

Old stress must be reconstructed consistently from the accepted displacement,
temperature and internal variables before the first window, including an
elastic preload. Checkpoint identity declares the heat-capacity convention and
equation version for nonzero expansion. Preserve reading of the already
supported zero-expansion checkpoints. Failed iterations, cutback, cancellation,
checkpoint rejection and retry must restore both heat channels together.

## Frozen independent fixtures

Use E=2e11 Pa, nu=0.3, C=4e4 J/(m3 K), alpha=1e-5/K, Tref=T0=400 K,
k=10 W/(m K). The bulk capacity correction at 400 K is 6e4 J/(m3 K),
so this deliberately inherited low-capacity fixture is **inadmissible** for
nonzero alpha. Reject it rather than silently solving a thermodynamically
invalid model. For accepted nonzero-alpha references set C=4e6 J/(m3 K).
This is a synthetic verification material, not a P92 calibration.

1. **Pure thermoelastic stress ramp, beta=0, creep coefficient zero.**
   Insulated uniform uniaxial stress from 0 to +1e8 Pa, unload to zero, then
   -1e8 Pa and unload. The exact solution is
   `T=T0*exp(-alpha*sigma/C)`. Tension cools, compression heats, closed cycle
   returns to T0 in the continuous limit. Compare 32/64/128 windows per leg;
   normalized maximum temperature error (scale=max exact excursion) must
   decrease and finish below 1%; stress and free lateral traction within 1e-8
   relative to peak applied stress. This distinguishes signed reversible
   heating from dissipation and checks load-path transitions.
2. **Constant-stress creep with expansion.** Equilibrated preload sigma=1e8
   Pa, beta=0.9, Norton A=1e-3/s, reference stress 1e8 Pa, exponent 3, no
   temperature activation. At t=2 s, rise is exactly 0.045 K and axial strain
   is `sigma/E + A*t + alpha*(T-T0)`. Temperature absolute error <=1e-8 K,
   strain absolute error <=1e-10, and reversible heat <=1e-8 J per unit volume
   (up to a separately reported stress-roundoff allowance). No accidental
   thermal pulse from an uninitialized preload is allowed.
3. **Restrained creep relaxation with expansion.** Same constants and
   sigma0=+/-1e8 Pa, fixed axial strain sigma0/E, free lateral traction.
   Independently integrate the two-state ODE, with signed creep rate r:
   `Tdot=(beta*sigma*r + alpha*E*T*r)/(C-E*alpha**2*T)` and
   `sigmadot=-E*(r+alpha*Tdot)`.
   Check DOP853 against Radau before using either as a reference. Run
   64/128/256 windows; normalized stress and temperature errors decrease and
   end below 1%. Normalize temperature by its own nonzero exact excursion,
   not by the 400 K background. Tension/compression are no longer assumed to
   have identical temperatures when alpha is nonzero.
4. **Actual spatial transfer and compatible limits.** Zero alpha reproduces
   the existing adiabatic/conducting references. Zero beta retains reversible
   coupling rather than forcing isothermal behavior. Use a manufactured
   nonuniform thermoelastic field to check quadrature-local source evaluation
   separately from a uniform patch before claiming spatial admission.
5. **Acceptance/recovery.** Heat ledger and final residual meet the existing
   1e-8 gates. Half-run restart matches continuous accepted arrays/history at
   rtol1e-10/atol1e-12. Inject failed outer solve and late publication; retry
   matches a fresh accepted path. Altered alpha/capacity convention must fail
   checkpoint identity checking before mutating receiver state.

Freeze these reference targets before implementation. Keep failed coarse
ladders; additional resolution may be tested without removing observation
stations or loosening a gate. The current 0.5.1 candidate can close without
this extension if its independent admission does not pass.

## Initial independent results

The independent ODE/entropy references pass 11 checks. First implementation
screen: four passes and one test expecting the wrong rejection exception;
the latter is a provider capability rejection, not a failed numerical solve.
The first full uniform gate passes eight tests. At 64/128/256 windows the
compressive relaxation stress errors are 1.08646%, 0.55871%, 0.28355% and
temperature errors 1.52255%, 0.78241%, 0.39693%; tension gives 1.08692%,
0.55895%, 0.28367% and 1.72116%, 0.88559%, 0.44957%. All finest errors meet
the frozen 1% gate. The reversible elastic cycle normalized maximum errors
are 0.0015623%, 0.0007812%, 0.0003906%, decreasing with refinement.

The rollback/corrupt-checkpoint and existing zero-expansion contract selection
passes 28 tests (29 intentionally deselected), including five failure phases
and restoration of the signed source. These are source checks, not installed
acceptance or general spatial verification. Records have prefix
`evidence/creep/2026-11-30-reversible-`.

## Independent spatial continuum gate (before execution)

To activate heat transfer and reversible coupling together, use a 0.01 m
prism with zero lateral strain, traction-free axial end, symmetry-fixed axial
origin, insulated sides and T=400 K at both ends. Set E=2e11 Pa, nu=0.3,
alpha=3e-5/K, C=1e6 J/(m3 K), k=10 W/(m K), zero creep rate, beta=0.
Initial temperature is `400+10*sin(pi*x/L)` K. Let K be bulk modulus, G shear
modulus and M=K+4G/3. Axial equilibrium gives

```
epsilon_x = 3*K*alpha*(T-400)/M
sigma_x = 0
trace(sigma) = -12*K*G*alpha*(T-400)/M
[C - 12*K*G*alpha**2*T/M] * Tdot = k*Txx
```

This scalar nonlinear diffusion equation is an independently derived continuum
reference, not another implementation of the 3D staggered solver. Integrate
centered finite differences with implicit Radau, 100/200/400 axial intervals,
strict ODE tolerances and an independent BDF cross-check. Reference change
at x/L={.25,.5,.75}, t={.05,.1,.25,.5,1} s must fall below 1e-4 of the initial
10 K amplitude. Record both spatial and temporal reference checks.

For 3D FEM use 8/16/32 axial cells and 128/256/512 physical windows over 1 s.
First separate spatial/time refinements rather than assuming their errors add
monotonically. Require the final maximum station temperature error /10 K <1%,
the same heat-balance and free-residual gates, and correct signed stress with
spatial refinement. For stress, compare volume-averaged cell tensors with the
independently integrated continuum cell averages; require final relative L2
error <1%. Do not compare a recovered smooth surface field or divide by the
identically zero axial component. The stated window counts are nominal fixed
grids; exact observation stations split their containing windows and the
actual accepted count is recorded. Initialize an equilibrium-compatible displacement, not an
unintended first-step mechanical ramp. A linearized constant-capacity oracle
may be a diagnostic, but cannot replace this nonlinear reference.

## Physical convergence correction

The first spatial screen exposed premature termination of the staggered
iteration: field changes passed their tolerances while the final free heat
residual did not. The failed evidence is retained in
`2026-11-30-reversible-diffusion-first.xml`. No physical tolerance was relaxed.
The shared iterator now accepts an optional Boolean physical-acceptance check;
failure continues within the existing iteration budget rather than accepting
the state or immediately rejecting a nearly converged window. The caller
retains transaction ownership. A callback exception is coordinated across MPI
ranks, and all ranks must accept before returning.

The corrected coarse spatial screen and iterator/reference selection pass
12 tests (`2026-11-30-reversible-diffusion-acceptance.xml`). The coarse
temperature error is 0.48047% of the initial 10 K amplitude. All ten iterator
checks also pass on each of two MPI ranks, including single-rank rejection and
exception propagation. This does not extend the serial creep-heat route to
MPI; it validates the shared iteration infrastructure. The full spatial/time
refinement gate subsequently passed, as recorded below.

The ordinary `examples/reversible_creep_heat` project passes source-routed
`agentfem check`, `run` and `verify` in a separate directory. Its full accepted
history errors are 0.283672% for stress and 0.449568% for temperature excursion,
both below the frozen 1% gate. The result contains both signed reversible and
nonnegative dissipative heat fields; no project-specific solver/writer is used.
This first run used the source candidate; later installed evidence is recorded
below rather than attributed to that source-only run.

The additional rejection test exposed a diagnostic omission: the fixed-step
failure wrapper discarded the coupling rejection reason, although state was
correctly rejected. The wrapper now includes the last rejection, matching the
automatic-cutback diagnostic. Preserve the first failed diagnostic test in
`2026-11-30-reversible-identity-acceptance.xml`; this fix changes the message,
not the convergence or rollback policy.

## Temperature-dependent rate combination (before execution)

The uniform constant-coefficient references do not by themselves verify a
temperature-dependent creep rate combined with reversible heat. Add the same
restrained tension/compression experiment with volumetric C=1e5 J/(m³ K),
alpha=1e-5/K and Arrhenius activation energy 60000 J/mol. Keep E, nu, initial
temperature, stress, duration and beta unchanged. This capacity is positive
under the full constant-strain conversion and produces appreciable feedback.
Replace only the independent ODE's rate by
`r=0.001*exp((60000/R)*(1/400-1/T))*(sigma/1e8)^3`, R=8.31446261815324.
Cross-check DOP853 with Radau. Compare 64/128/256 accepted physical windows;
normalize stress by 100 MPa and temperature by each path's own exact excursion.
Require decreasing errors with both final errors below 1%, unchanged heat
residual gates and positive converted capacity throughout. No fit or reference
temperature substitution is allowed. Failure of this combination must remain
separate from the already passing constant-coefficient route.

## Spatial and temperature-dependent results

The independent spatial/time gate passes (`2026-11-30-reversible-diffusion-refinement.xml`).
At 512 nominal windows, 8/16/32 axial cells give maximum temperature errors
0.611723%, 0.120209%, 0.002509% of the initial 10 K amplitude. Finest
cell-average stress relative L2 error is 0.071105%. Spatial differences are
0.491513% then 0.122718%; time differences at 32 cells are 0.086183% then
0.043409%. Their separate decrease matters: cancellation between space and
time errors makes the smallest total error unusually small and is not an
accuracy guarantee for another mesh/time ratio. Observation times split two
windows, giving actual accepted counts 130/258/514.

The Arrhenius combination passes both signs with decreasing 64/128/256 errors
(`2026-11-30-reversible-arrhenius.xml`). Finest compression errors are 0.304619%
stress and 0.432080% temperature excursion; tension errors are 0.310560% and
0.469362%. The independent Radau/DOP853 agreement, positive converted capacity,
heat balance and free residual gates all pass. These are synthetic numerical
verification cases, not a newly fitted high-temperature alloy.

The isolated native installation also runs the ordinary project successfully
and verifies its result seal. Candidate identity is recorded in
`evidence/creep/2026-11-30-reversible-native-candidate.json`. This packaging
step does not replace the user's daily environment or publish a release.

The installed gate passes 32 tests, covering uniform refinement, joint restart,
fault injection, source locality, field reading and shared convergence checks.
Both ordinary heat examples additionally pass their installed output/warp
checks. The broad source regression is the next engineering closure gate.
