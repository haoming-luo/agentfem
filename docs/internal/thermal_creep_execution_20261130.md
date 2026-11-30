# Thermal creep execution: measured batch admission

The experiment started from the reversible-heat candidate `2245f204`, isolated
from its running full source regression. The selected implementation is now
promoted after the alternating timing and physical gates below; source and
installed regression closure are recorded separately.

## Observed route

`tools/profile_thermal_creep.py` runs 64 Hex8 cells, eight accepted restrained
Arrhenius-creep windows with thermal expansion and both heat sources. The
installed kernel is `73f8825b9b5d00a2d9811fe441b7c943c7d9e87c1010908ff35ec21bbf5065b8`.
Instrumented solve time is 11.624 s, including 87,040 point updates taking
9.740 s cumulatively. Scalar temperature evaluation creates 228 expressions
and accounts for 1.107 s cumulatively. These nested figures must not be added
and are attribution evidence, not ordinary timing or an achieved speedup.

## Two hypotheses

1. Reuse the compiled scalar expression while retaining its live field
   coefficients. Cache at most the current expression on the owning state,
   invalidate when the field object changes, and do not cache numerical values.
   Mesh/quadrature identity stays owned by the existing state. Verify value
   changes, replaced fields, restart and two-rank behavior.
2. Extend the existing homogeneous batched corrector to constant-elasticity
   thermal expansion and Arrhenius power-law rates. Use point temperatures,
   never a global average. Keep time-hardening on physical endpoint time and
   activation on its actual active duration. Do not reinterpret either clock.
   Temperature-dependent elastic tables and custom providers initially retain
   scalar dispatch. Check rate overflow/underflow, zero stress, n=1 tangents,
   short/long intervals, temperature reversals and rotated strain histories.

Keep the same safeguarded return equation and consistent tangent. Before
promotion, compare with scalar material updates and directional derivatives,
then accepted structural histories, heat balance, failed-trial recovery and
checkpoint equivalence. No new user switch or alternate material model.

[NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
describes moving array loops out of Python, with an explicit warning about
memory-heavy intermediates. `numpy.vectorize` is not an acceleration strategy.
The [DOLFINx external-operator plasticity example](https://a-latyshev.github.io/dolfinx-external-operator/demo/05_demo_plasticity_mohr_coulomb.html)
illustrates batched constitutive evaluation; it does not justify adopting a
new JAX dependency or borrowing its timing results. Read 2026-11-30.

## Measurement gate

Confirm the selected design using fresh state and sequential A/B/B/A runs,
three warmed solves in each process, the same 64-cell/eight-window problem,
one BLAS/OpenMP thread and no concurrent numerical timing jobs. Keep cold
construction/warm-up separately. Require state/displacement agreement at
rtol1e-9/atol1e-12, stress at rtol1e-9/atol2e-8, tangent at rtol1e-8/atol1e-6,
temperature at rtol0/atol1e-8 K, and all accepted heat/energy channels at
rtol1e-8/atol1e-8 J. Existing physical residual gates remain unchanged.
At least 10% median whole-solve reduction is the promotion target for this
combined route; a lower or noisy result is retained as inconclusive rather
than changing the threshold. This is not a composite-contact speed claim.

## Initial prototype observations

Expression reuse removes the repeated scalar expression construction from the
leading profile. The combined thermal batch prototype reduces instrumented
Python calls from about 32.8 million to 0.317 million in the same fixture, with
the same eight windows, 32 outer iterations and final temperature. This is a
mechanism observation, not a confirmed wall-clock performance claim.

The first 2,448-point history screen exposed near-zero tangent cancellation
for n=1: the scalar and batched formulas produced differences of order 1e-5 Pa
in components whose exact value is zero, against E=2e11 Pa. The prototype now
sets the analytically vanishing radial tangent coefficient to zero for linear
flow. That branch is compared with the independent closed-form isotropic
viscous tangent; the original 1e-6 absolute gate is unchanged. Nonlinear
branches retain scalar comparisons. The full history screen then passes,
including changing temperatures, delayed activation, rotated strains and
n={0.7,1,3}. Maximum stress difference is 5.82e-7 Pa and creep-strain
difference 1.52e-18; maximum tangent difference across nonzero components is
6.11e-5 Pa and satisfies the relative gate. At that checkpoint, extreme-rate
arithmetic, field replacement, whole-path parity and sequential timing were
still open; the following sections record their closure.

The initial prototype represented the Arrhenius multiplier as a temporary
pointwise integration weight (`dt*factor`, with physical endpoint time kept
unchanged). A finite extreme input exposes an additional intermediate overflow:
dt=1e300 s, reference coefficient 1e-320/s and factor approximately1e20.
With an explicitly equal 100-iteration budget the scalar path returns while
the prototype rejects. This is not a realistic component test, but it reveals
an avoidable numerical representation defect. Replace that transformation
with pointwise rate coefficients in the shared corrector before promotion;
do not cap rates, change the physical clock or quietly ignore this input.
The scalar derivative also forms `G*dt` before multiplying a tiny slope;
any arithmetic reordering there needs its own independent tangent check.

## Whole-path cancellation gate review (before fresh confirmation)

The original componentwise stress gate failed at near-zero lateral stresses:
one first-window component differed by 6.33e-8 Pa with an absolute allowance
of 2e-8 Pa. Across all eight windows the maximum stress difference was
2.683e-7 Pa, normalized by the full stress tensor scale 3.482e-15. Temperature
differed by 5.685e-14 K, strain by 1.627e-19, and heat/energy histories passed
their original tolerances (maximum storage difference 4.457e-10 J).
The initial failure is not counted as passing the original absolute gate.

For a structure-generated near-zero lateral component, the initial allowance
was below a few floating-point cancellation units at E=2e11 Pa and axial
strain 5e-4. The fixture's independent elastic operation bound is now explicit:
32 epsilon E/(1-2nu) times the initial strain for stress, and the corresponding
stiffness bound for tangent. Also require each frame's full tensor normalized
error below 1e-12. This retains a strict numerical-identity test without
requiring relative precision on a theoretically zero component. Fixed-input
material-point gates remain unchanged. Reconfirm this declared rule on a fresh
mesh/time fixture before promotion; do not derive a new bound from its errors.
`tools/compare_thermal_creep_paths.py` owns the reproducible comparison.

The fresh 27-cell/12-window confirmation passes: temperature arrays are equal,
maximum stress difference is 9.686e-8 Pa, maximum frame-normalized stress
difference is 2.644e-15 and all original heat/energy gates pass. The 64-cell/
eight-window comparison also meets the declared roundoff-aware gate. Neither
run is a performance measurement because another numerical regression was
active. The prototype also passes 17 focused boundary checks, 91 activation/
return/nonuniform-field checks and 66 independent heat/ODE/diffusion/output
checks (one multi-rank-only check is handled separately). A single-rank
temperature failure is now coordinated across MPI ranks before local work;
accepted state is unchanged. Two-rank tests include an empty local partition.

## Unprofiled confirmation and promotion

After the frozen source regression exited, A1/B1/B2/A2 ran sequentially without
other numerical jobs. Each process built fresh states, retained its first
warm-up separately and timed three complete eight-window solves. Both paths
accepted eight windows in eight attempts and 32 outer iterations. The six
warmed baseline samples have median **6.387400 s**; the six candidate samples
have median **0.266728 s**, a **95.8242%** reduction (23.9473 times in this
particular 64-Hex8 material-dominated fixture). This is not a general solver or
composite-contact acceleration claim. Construction is approximately 0.07–0.08 s
per warmed solve and is recorded separately, not hidden inside the speed ratio.

The raw blocks, cold construction/warm-up and exact kernel hashes are in
`evidence/creep/2026-11-30-thermal-batch-timing.json`. This actual elapsed-time
comparison replaces the exploratory profiler numbers as performance evidence.
No equation, accepted-window count, material parameters or output cadence was
changed. The two source files match the timed prototype hashes exactly at
promotion. Tests now live in `tests/test_creep_thermal_batch.py`, including the
2,448 evolving material-point updates, and the independent nonuniform benchmark
in `tests/test_creep_heat_nonuniform_reference.py`.

The preceding `2245f204` full regression completed with 8,151 passes, 267
conditional skips and one load-factor unit assertion failure. Inspection of
the actual result exposed mixed declarations: solver diagnostics used `1`,
but finite-J2 physics histories still used an absent unit. Changing only the
assertion did not fix it; that second failure is retained in
`2026-11-30-thermal-batch-source-admission.xml` (20 other tests passed).
The finite-J2 and shared nonlinear/output producers now consistently declare
dimensionless load factors as `1`; arbitrary user coordinates and unknown
physical units are not guessed or rewritten. No numerical tolerance, result
array or old file is changed. Keep `2026-11-30-reversible-full-source.xml`
as the original full failure record and verify the actual exported manifest.

The corrected source output/CI/material-history gate passes 151 tests. A
further 224 transitive source checks pass, including the moving-contact and
nonproportional periodic histories. Two-rank thermal batch/activation passes
19 tests per rank. An independently installed native wheel passes 36 selected
checks, including all three nonuniform reference gates, reversible failure
recovery, public output examples and heat-to-life history. Its ordinary project
completes `check`, `run` and sealed `verify`; no daily environment is changed.
Those were impact gates, not a full-regression claim. The subsequent frozen
`44c415ef` full source/installed runs and later lifecycle candidates are recorded
separately in the [current version plan](../release_051_verification_plan.md).
