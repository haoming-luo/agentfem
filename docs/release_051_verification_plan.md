# 0.5.1 high-temperature verification plan

Recorded 2026-11-28; updated 2026-11-29. This page owns current gates and
completion status. Numerical measurements and unsuccessful trials are in
[the acceptance report](internal/high_temperature_batch1_20261129.md);
source acquisition and permissions are tracked separately.

## Development mandate

Start with the [source and implementation guide](reference/high_temperature_evidence.md)
for existing artifacts, their status, and the report checklist.

- First inventory existing capabilities, tests and evidence. Reuse the public
  Study/Model workflow and existing solvers; do not build case-specific solvers.
- Batch 1: constant-stress creep, constant-strain relaxation, thick-cylinder
  creep. Batch 2: prescribed-temperature and sequential thermal/mechanical
  workflows. Batch 3: accepted material-point histories to life assessment.
- Pause P92-specific parameter tuning. Keep unresolved experimental prediction
  separate from numerical software acceptance; do not lower either gate.
- Establish equations, units, reference quantities and tolerances before runs.
  Record any subsequent protocol revision and rerun affected comparisons.
- Preserve external research as traceable sources, usable reference data and
  reproducible examples. Update this plan with evidence and remaining gaps at
  each batch boundary. Do not treat a successful CI run as scientific validation.
- This plan does not authorize a release or merge.

## Acceptance ownership

The [evidence guide](reference/high_temperature_evidence.md) owns source
references, implementation mapping and reporting rules. Existing executable
test gates take precedence over broad planning targets:

- Relaxation: 16/32/64 steps; error ratios between 1.7 and 2.2;
  maximum stress error / initial stress <1%; synthetic block damage error <5%.
- Axisymmetric cylinder: each stress relative L2 <0.005, final relative
  residual <=2e-8, creep integration error <=5e-4. The separate 3D-sector
  8% threshold must not substitute for the axisymmetric gate.
- Constant stress: audit existing precision and sinh/restart checks first;
  freeze a distinct Norton structural protocol before extending coverage.

Do not weaken these gates or change normalization after seeing results.
Installed examples and refinement remain separate completion requirements.

## Batch completion checklist

- [x] Persist mandate, source register and evidence rules.
- [x] Index existing tests and reports; rehash the three cached BAM originals
  against the historical audit and record their CC BY 4.0 attribution.
- [ ] Audit existing artifacts and source licenses; acquire permitted originals.
- [x] Freeze three Batch-1 protocols with reference tables and tolerances.
- [x] Run Batch-1 installed examples and refinement/restart comparisons.
- [x] Installed normal-project entry: Norton constant load, Norton relaxation
  and NAFEMS cylinder ran and their published result seals verified.
  Cylinder steady-state spatial comparisons and four full-integration
  transient histories passed. Reviewed candidate: 138 installed regressions;
  final physical-time output correction: 21 installed regressions and three
  normal-project reruns with real VTK field reading.
- [x] Source-checkout focused gate: 72 tests passed, exit code 0 (20.78 s).
  Evidence: `evidence/creep/2026-11-28-batch1-targeted.json`. This covers existing
  precision, sinh/restart, Norton relaxation and cylinder tests. Subsequent
  installed and refinement evidence is listed above and in the acceptance report.
- [x] Fix demonstrated Batch-1 gaps and publish evidence-linked reports.
- [x] Fix declared creep field-unit propagation; 22 installed regressions pass.
- [x] Add force/energy units and preloaded elastic-energy origin; test recovery
  and preserve unknown origins for legacy checkpoints.
- [x] Complete prescribed-temperature NAFEMS sphere endpoint verification:
  all five published values within 2%, spatial/time changes within 1%.
  Radial and angular refinement, tighter time integration and final-code
  confirmation passed. Evidence:
  `evidence/creep/2026-11-29-thermal-sphere-final-assessment.json`.
- [x] Audit existing thermal routes: 10 installed sequential-recovery,
  manufactured-field and rotating-reference tests pass. This is bounded
  coverage, not completion of every thermal-coupling benchmark.
- [x] Add a standalone solved steady heat-to-creep benchmark: 400/450 K
  analytical Arrhenius response, 4/8 increments and checkpoint continuation.
  Installed `examples/thermal_creep_hold` completed with physical-time XDMF.
- [x] Verify a solved transient uniform temperature ramp to creep: independent
  time integral, 32/64/128/256-step first-order convergence, final error
  0.2547% against 0.5%, and checkpoint continuation. Six installed ramp/trial
  checks passed. [Protocol](internal/transient_heat_creep_protocol_20261129.md).
- [x] Connect solved thermal/creep accepted material-point histories to the
  existing time-fraction life workflow: independent quadrature convergence,
  source identity, coverage rejection and full-history recovery passed.
- [x] Verify restrained thermal expansion with temperature-dependent creep:
  independent scalar ODE and complete stress-history refinement passed;
  final normalized error 0.1854% against the frozen 1% gate.
- [x] Extend life verification to independently referenced fatigue/interaction
  workflows: published COMSOL counting/usage, historical interaction-diagram
  branches, and analytical relaxing-stress damage pass. See the
  [protocol and evidence](internal/life_workflow_protocol_20261129.md).
  Synthetic rupture integration is not a calibrated lifetime.
  The completed one-way thermal checks do not cover two-way heat feedback
  or arbitrary spatially varying thermal-stress histories.

Executed numerical evidence is recorded in
[the 2026-11-29 acceptance report](internal/high_temperature_batch1_20261129.md).
Existing BAM hashes were reverified; other source acquisitions remain pending.
Derive report figures/tables from comparison outputs, not reconstructed values.

## Thermal/life closure gates (2026-11-29)

1. Solved restrained heating to combined life: use the existing independent
   stress ODE, not fitted material data. On the common recorded interval
   [0.25, 2] s, refine 32/64/128 increments. Fatigue half-cycle damage and
   time-fraction creep damage must each approach their independent references,
   with final relative errors below 1% and combined margin absolute error
   below 1e-4. Use the same point and explicit signed-stress convention;
   no invented time-zero sample or cyclic repetition prediction.
2. Reuse the accepted heat/creep restart fixture to compare combined damage
   before/after restart and NPZ history reload (relative 1e-10, absolute
   1e-12), including material-point identity and physical units.
3. Rerun bounded two-way thermoelastic procedure tests for heat balance,
   motion work, rejection and joint restart. This does not admit creep/plastic
   dissipation as a heat source. Keep this experimental scope separate from
   the one-way thermal-creep release evidence.
4. Repeat affected checks against an installed wheel and preserve commands,
   source versions, initial failures and successful comparisons.

Engineering material-life qualification remains separate: matched-condition
rupture/fatigue data, temperature coverage and uncertainty. Acquisition of all
candidate external models is not required to close an already independently
verified numerical workflow. P92 fitting stays paused.

Execution: gates 1–4 above passed in this bounded scope. Final fatigue/creep
errors are 0.55089%/0.52181%; archive/restart checks pass. The independent
installed candidate passed all 41 selected tests (51.38 s), including the
existing complete transient-ramp refinement. See the
[closure report](internal/thermal_life_closure_20261129.md).

Spatial follow-up: nonuniform solved-temperature shear-creep/life refinement,
restart and archive checks now pass against independent references. The public
thermal-cylinder comparison also passes after documented radial refinement;
an isolated installed package passes eight checks and its ordinary project
runs with readable temperature and stress output. See the
[spatial report](internal/spatial_thermal_life_20261129.md). These are bounded
spatial fixtures, not arbitrary component-history qualification.

The ordinary thermal run exposed cancellation in global force normalization;
the generic correction passes 86 source regressions plus four normalization
checks. Reviewed installed revalidation passes 88 tests; thermal work is now
explicitly labelled as an algebraic identity, and physical plane-strain
thermal stored-energy density includes its out-of-plane contribution. No
stress error norm or threshold changed. A broader batch passes 416 checks;
its one serial-only skip was separately passed on two ranks.

Remaining numerical expansion: creep/plastic heat-generation feedback with an
independent energy reference. This is not included in the completed one-way gate.
The [heat-feedback admission protocol](internal/creep_heat_feedback_protocol_20261129.md)
now has three passing foundation tests for physical creep dissipation versus
backward-Euler integration defects; coupled execution remains the next gate.
Remaining release engineering: review the aggregate 0.5.1 change set and its
impact-selected CI, then request release authorization. No PR/release yet.

Accepted-state follow-up: energy-publication and point-history failures now
restore the coherent creep state and plastic-work scratch arrays. Earlier
accepted increments survive a reporting exception and can be checkpointed.
Installed and fault-injection evidence is in the
[transaction report](internal/creep_acceptance_transaction_20261129.md).
Energy-assembly preparation reuse has passed installed acceptance; its bounded
timing evidence does not imply a new composite full-run speedup.

The runnable `examples/thermal_creep_life` now covers the complete one-way
workflow with independent damage references and same-point history provenance.
Source and isolated installed acceptance verify active cancellation, diagnostic
physical-time axes, and shared final-field completion at the accepted time.
The final installed candidate passes 39 checks; its ordinary CLI example
completed and its result seal verified. Two-rank creep tests pass separately.

The public variable-load primary-creep reference now passes eight constitutive
checks for uniaxial/biaxial stress, subdivisions and hour/second representations.
The [frozen protocol](internal/variable_load_creep_protocol_20261129.md)
distinguishes rate and accumulated-strain exponents and excludes unsupported
strain-hardening claims. No new material model or fitted parameter was added.

Heating–cooling follow-up: two solved thermal cycles, reversing restrained
stress and same-point damage now pass an independent ODE/integral reference.
The unchanged 1% temperature/stress gates require 512 time windows;
final errors are 0.6161%/0.6837%, with 0.1769% damage error (5% gate).
Mid-cooling restart passes. See the
[cycle protocol and retained coarse failure](internal/thermal_cycle_protocol_20261129.md).
Installed impact regression: 755 passed; all 15 single-rank skips passed in
a separate two-rank run. A later checkpoint-cancellation correction passes
77 focused source tests; full local regression is in progress.
