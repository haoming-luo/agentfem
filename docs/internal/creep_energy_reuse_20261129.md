# Reusing creep energy assembly preparation

## Mechanism and scope

Profiling six warmed eight-increment joint Norton/J2 solves on one Hex8 cell
recorded 5.037 s in solve(), including 2.760 s in energy recording. Profiling
overhead is included in these diagnostic numbers. Repeated QuadratureField
creation and fem.form preparation accounted for much of the recording cost.

The step now owns one tensor scratch/form and, when needed, one scalar
scratch/form. Values are completely overwritten before each assembly. Current
stress and geometric coordinates remain live coefficients; no quadrature
weights, constitutive response, history or accepted energy values are cached.
Both buffers are transient implementation details, absent from checkpoint
identity. Axisymmetric integration retains its existing weight.

## Screening and correctness

Uninstrumented order: baseline, candidate, candidate, baseline. Each process
warms one complete solve, then measures five fresh eight-increment solves,
excluding model construction. The baseline is the isolated installed wheel
identified in `2026-11-29-energy-reuse-screening.json`. Baseline samples span
0.371–0.419 s; candidate samples 0.156–0.168 s. All recorded energy channels
and final displacement match exactly in this joint-material fixture.

This is a small-problem result with high preparation overhead, not a composite
full-run speedup or a prediction for large models. Fresh-state screening and
instrumented diagnostic times are not combined into one speedup claim.

The initial exact-parity test mixed interrupted and uninterrupted solve calls.
Its sinh branch differed after the interruption, when response refresh can
change last-bit arithmetic. The test now uses identical interruption points
on both paths; exact parity is retained, not replaced by a looser gate.
The initial failed report remains `2026-11-29-energy-reuse-source.xml`.

Corrected reuse, constant-load and external axisymmetric references: 38 passed.
Combined joint/sinh/failure/reuse tests: 73 passed. Two-rank normal creep:
five tests passed on each rank. Scratch tests also change geometry and values
between calls to check that preparation reuse does not retain old integrals.

The reviewed isolated wheel (SHA-256
`72222acf08d7d5d199725a9a4974f1fdd0a6eaca98a9c851af959052d4caf8a8`)
passes 95 installed checks, including the recording-failure tests, scratch
reuse, declared units, variable-width XDMF arrays and real viewer rendering.
Evidence: `2026-11-29-energy-output-installed.xml` (12.11 s).
Spatial/nonuniform/thermal/precision regressions: 88 passed in 262.17 s.
The larger 64-Hex8 fixture retained exact energy/displacement parity, but
baseline and candidate timings overlap (roughly 23–26 s); some windows also
overlapped short regression processes. The benefit is inconclusive there,
where local material computation dominates. Do not extrapolate the small-case
gain. Evidence: `2026-11-29-energy-reuse-64-cells.json`.
No simulation data or requested diagnostic cadence is removed.
