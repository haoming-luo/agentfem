# Material execution screen: 0.5.1

## Initial observation and rejected priority

A warmed 64-Hex8, eight-increment Norton/J2 solve, profiled with one BLAS and
OpenMP thread, recorded 19.506 seconds of instrumented solve time. Material
quadrature updates account for 19.373 seconds and 36,864 coupled point updates.
Those point updates call the plastic return 150,580 times. The instrumentation
cost is significant; these are attribution observations, not wall-clock speed
claims. The profile is locally retained at
`/private/tmp/agentfem-051-creep-profile-before.pstats`.

Matrix/KSP reuse is therefore not the first optimization for this fixture.
[PETSc SNES documentation](https://petsc.org/release/manual/snes/) recommends
reusing matrix storage when the nonzero pattern remains fixed, but that does
not establish meaningful benefit in a material-dominated solve or authorize
reuse of stale matrix values/preconditioners. Read 2026-11-30.

## Candidate scope and admission

First examine repeated invariant calculation and residual-only material work,
then consider a scalar reduction for the genuinely coaxial isotropic J2/creep
composition. Chaboche with backstress remains a full tensor problem; it cannot
be silently sent through a coaxial shortcut.

Before any fast path is admitted:

- Preserve public input validation, state ownership and rollback.
- Check stress, internal state, energy channels and consistent tangent against
  the retained general path under loading, hold, reversal and mixed directions.
- Check zero creep, elastic/plastic switching, zero hardening, table knots and
  activation/temperature boundaries.
- Use independent roots and directional derivatives, not only old-code parity.
- Alternate isolated baseline/candidate processes on the same complete solve,
  with fresh state, fixed parameters and equal thread limits. Warm-up and
  installation time are reported separately. No concurrent benchmark runs.
- Admit only a measured end-to-end improvement; keep an unsuccessful experiment
  as evidence rather than adding another permanent runtime option.

This screen does not promise speedup for the composite damage/contact case.

## Coaxial reduction to test before implementation

For isotropic elasticity, isotropic J2 hardening and isotropic creep only,
form the elastic trial deviator from the current mechanical strain minus both
committed inelastic strains. Let its equivalent stress be q0 and G the shear
modulus. Both new inelastic increments share this trial direction even when
the loading path changes direction between accepted increments. This does not
hold for a translated yield surface with backstress.

For a candidate equivalent creep increment c, apply the existing plastic
consistency relation to `qtrial=q0-3G*c`, obtaining p(c) and q(c). Solve
`F(c)=c-dt*rate(q(c),t)=0` on `[0,q0/(3G)]`.
On an elastic branch `dq/dc=-3G`; on a plastic segment with slope H,
`dq/dc=-3G*H/(3G+H)`. Hence F is monotone for the admitted nondecreasing table
and creep rates. Bracketed Newton is applicable, including H=0 and table
corners; no parameter search or modified physical rate is involved.

Once c converges, call the original complete plastic update once and retain
the existing condensed tensor tangent `(I+dt*Cp*L)^(-1)*Cp`. This limits the
new algebra to local root finding and avoids separately rederiving energy or
the fourth-order derivative. The final original tensor residual remains a
required acceptance check. Preserve the general tensor implementation for
Chaboche and as the independent old-code comparison during development.

First compare an isolated prototype against the original full tensor update
on random accepted histories and the independent local fixtures. Do not
modify numerical source while the material/unit full regression is running.

[MOOSE's combined creep/plasticity update](https://mooseframework.inl.gov/moose/source/materials/ComputeCreepPlasticityStress.html)
provides a related coupled-effective-increment formulation and explicitly
requires compatible isotropic update models. Its documented incremental
kinematic convention is not identical to this total-small-strain implementation;
we borrow the mathematical reduction, not a claim of solver equivalence.
Read 2026-11-30. The existing full tensor tangent remains our derivative check.

The isolated prototype `tools/probe_coaxial_creep.py` compares 270 successive
random symmetric-strain trials (linear H=0 and H=1500, monotone table; three
creep coefficients including zero) against the current tensor implementation.
Observed maximum relative stress difference is 4.26e-11, tangent 8.03e-15,
creep tensor 3.25e-10, plastic tensor 3.44e-13 and plastic-energy channels
2.08e-13. Each trial also checks the original tensor residual. These are
algebra-screen results only: public input validation, wider rate/temperature
coverage, whole-structure behavior and isolated timing are still required.

The expanded screen covers 540 successive trials with zero rate, Norton,
time-hardening, sinh, Arrhenius and activation-time branches; 54 independently
perturbed directional derivatives are checked. Maximum relative differences
are stress 5.22e-11, tangent 1.24e-12, creep tensor 4.70e-10, plastic tensor
3.60e-10 and energy 8.23e-10 (absolute tolerances also apply near zero).
Maximum relative directional-derivative error is 3.50e-9. Trial states are
carried separately on the original and candidate paths, so this also checks
history accumulation rather than restarting from identical state every time.
These are still algebra results, not a timing claim or production admission.

Ninety additional boundary points cover a vanishing deviator, yield switching,
zero and positive hardening, two rate exponents and durations from 1e-8 to 1e4.
The whole-path probe `tools/probe_coaxial_structure.py` passes an eight-increment
Hex8 load/hold/reverse/hold fixture: 256 material evaluations, final displacement,
committed histories, stress, tangent and all numerical energy channels agree
with the original path at the declared tolerances. This probe deliberately
evaluates both algorithms and therefore provides no performance measurement.

Production design remains bounded: select only the built-in linear/table J2
classes, retain the public validation and pure-creep predictor initially, and
keep the tensor method for Chaboche and zero-deviator boundary handling.
Respect the supplied local iteration limit; verify the original tensor residual
before returning a candidate. Do not silently retry with a different material
law, loosen a tolerance, or commit an intermediate point state on failure.
If retaining common validation removes the measured benefit, reject the fast
path or optimize shared validation separately with its own tests.

## First production-path comparison

The first 167-test gate had 166 passes and one energy comparison failure after
20 primary-creep/reversal increments with linear hardening. The candidate/old
default plastic-work difference was 3.65e-10. A three-way diagnostic compared
both with the retained tensor method at tighter local tolerance 1e-12: candidate
energy differed by 2.19e-13 at that point, while the old default differed by
3.65e-10. Original tensor residuals were respectively 1.12e-12 (candidate),
1.91e-8 (old default) and 2.45e-13 (tight reference). The old default met its
own stress-scaled tolerance, but was insufficient as the reference for the
stricter accumulated-energy comparison.

The history comparison now uses the tighter **reference** solve. Candidate
defaults and all stress/state/energy acceptance tolerances are unchanged.
This is not an excuse to erase the first failure: it remains in
`2026-11-30-coaxial-first.xml`. Across the diagnostic path, maximum candidate
energy difference from the tighter reference was 1.89e-12. Whole-solve timing
and physical/reference checks remain required before admission.

## Whole-solve measurement gate (before timing)

Use `tools/benchmark_creep_coaxial.py` in separate sequential processes with
one BLAS/OpenMP thread, order tensor/coaxial/coaxial/tensor. Each process has
one warm-up and three fresh 64-Hex8 solves of the fixed eight-increment
load/hold/reverse/hold path. Record warm-up separately. Require at least a 10%
reduction of the combined warm-solve median, with the same accepted increments
and no numerical gate failure. Archive the actual state arrays and every
energy channel, not only wall time or hashes. Compare displacement and state
at relative 1e-9 / absolute 1e-12; stress at 1e-9 / 2e-8; tangent at 1e-8 /
1e-6; energy at 1e-9 / 1e-10. Report hardware/thread settings and do not
extrapolate to composite contact, MPI or different materials.

## Measured candidate

The corrected evidence run (A/B/B/A, three warm samples per process) passes:
combined tensor median 10.327046 s; coaxial median 7.196715 s, a 30.31197%
reduction. Maximum absolute differences across the retained arrays are state
7.31e-15, stress 7.93e-12, tangent 4.08e-10 and energy 1.24e-11. All frozen
numerical gates pass; each solve accepts eight increments to physical time 2.
Hardware: macOS arm64, Python 3.11.15, one BLAS/OpenMP thread.

`evidence/creep/2026-11-30-coaxial-performance.json` records times, hashes,
scope and gates. Raw arrays are retained outside the repository under
`outputs/creep-coaxial-performance-20261130`. The first measurement collector
encoded an absent natural-load-work channel as an object array; the assessor
correctly refused pickle loading. The collector now stores a separate Boolean
availability channel and numeric values, and the full alternating sequence was
rerun. No numerical implementation or timing gate changed for that correction.

The refreshed targeted gate has 187 passes; the final local contract gate has
41 passes including rotation covariance and extension dispatch. The broader
impact gate has 151 passes, including rotating-load independent references,
manufactured fields, elastic follow-up and activation. The frozen native
installed target gate passes 102 tests. Its broad run records 8,073 passes,
247 conditional skips and three source-checkout path assumptions in the CI
scope tests; the corrected 64-test module passes separately outside the
checkout. Preserve the original broad result rather than relabelling it as
all-green. Candidate hashes and import paths are recorded in
`evidence/creep/2026-11-30-coaxial-native-candidate.json`. Historical prototype
tools now reject current-source use so they cannot accidentally compare the
new algorithm against itself; their original pre-optimization wheel remains
the appropriate environment. Current tests explicitly retain the tensor path.
