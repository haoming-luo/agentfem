# 0.5.1 high-temperature verification plan

Recorded 2026-11-28; updated 2026-11-30. This page owns current priorities,
acceptance boundaries and release status. Detailed measurements, unsuccessful
trials and source provenance stay in the linked reports.

## Development mandate

- Keep the public Study/Model workflow; software owns solvers, state and output.
- Verify generic creep, relaxation, thermal coupling and life workflows first.
  P92 parameter fitting remains paused.
- Freeze equations, units, observation locations, error norms and tolerances
  before testing. Record a failed coarse result rather than relaxing its gate.
- Preserve permitted external originals and their hashes outside the package;
  keep independently authored tests and compact evidence in the repository.
- Numerical software verification, experimental material qualification and CI
  are separate. A successful solve is not an engineering lifetime certification.
- No new PR, merge or release in this work batch. The user's daily environment
  is not replaced by an experimental verification candidate.

Start with the [source and implementation guide](reference/high_temperature_evidence.md).
Historical batch evidence remains in the
[acceptance report](internal/high_temperature_batch1_20261129.md).

## Verified capability increments

| Capability | Accepted scope | Evidence |
| --- | --- | --- |
| Constant-load creep and relaxation | Norton/sinh analytical checks, structure, physical clock, restart; ordinary installed examples | [Batch 1](internal/high_temperature_batch1_20261129.md) |
| Pressurized thick cylinder | Axisymmetric steady stress profiles, full-integration spatial and transient refinement | [Source/implementation map](reference/high_temperature_evidence.md) |
| Prescribed-temperature creep | NAFEMS sphere published endpoints and spatial/time refinement | [Sphere protocol](internal/thermal_creep_protocol_20261129.md) |
| Solved heat to creep | Uniform ramp, restrained expansion and nonuniform temperature; independent integral/ODE references | [Transient protocol](internal/transient_heat_creep_protocol_20261129.md), [spatial report](internal/spatial_thermal_life_20261129.md) |
| Thermal stress | Public hot-cylinder analytical comparison, installed project, field output, force/work semantics | [Cylinder protocol](internal/thermal_cylinder_protocol_20261129.md), [spatial report](internal/spatial_thermal_life_20261129.md) |
| Same-point life workflow | Accepted stress/temperature histories, fatigue counting, time-fraction integration, interaction arithmetic, restart/archive equivalence | [Life protocol](internal/life_workflow_protocol_20261129.md), [closure](internal/thermal_life_closure_20261129.md) |
| Heating–cooling cycles | Two solved cycles, reversing restrained stress, independent ODE and damage integrals; mid-cooling restart | [Cycle protocol](internal/thermal_cycle_protocol_20261129.md) |
| Variable-load primary creep | Published uniaxial/biaxial time-hardening material-point equations, subdivisions and time-unit conversion | [Protocol](internal/variable_load_creep_protocol_20261129.md) |
| Delayed creep activation | Physical-clock-preserving activation, scalar/batch/joint updates, adaptive accuracy and restart; ordinary installed gate | [Activation protocol](internal/creep_activation_protocol_20261130.md) |
| Generic visualization | Installed scalar/vector/tensor/arbitrary-history reading; real aerogel and composite results | [Installed recheck](internal/installed_viewer_recheck_20261129.md) |
| Accepted state and recovery | Failed trials, cancellation, checkpoint reads and late energy publication; joint thermoelastic and distributed-creep acceptance | [Creep transaction](internal/creep_acceptance_transaction_20261129.md), [joint review](internal/thermal_commit_review_20261130.md) |

The ordinary `examples/thermal_creep_life` project connects solved temperature,
creep, co-located histories, synthetic damage references and readable output.
It does not duplicate the framework's nonlinear solver.

## Frozen numerical gates

These selected gates remain unchanged. Per-test protocols own additional
fixtures and metrics; a broad planning target cannot replace them.

| Fixture | Gate |
| --- | --- |
| Relaxation | 16/32/64 increments; error ratios 1.7–2.2; maximum stress error / initial stress <1%; synthetic damage error <5% |
| Axisymmetric creep cylinder | Each stress relative L2 <0.005; residual <=2e-8; integration error <=5e-4. The separate 3D-sector 8% gate is not a substitute. |
| Thermal sphere | Five published endpoints within 2%; radial/angular/time refinement changes within 1% |
| Restrained heating to life | Common interval [0.25,2] s, 32/64/128 refinement; fatigue and creep errors <1%, margin absolute error <1e-4 |
| Nonuniform thermal life | Declared spatial refinement and independent continuum references; stress/creep-strain and damage errors <5% |
| Heating–cooling cycles | Temperature-rise and stress normalized errors <1%, damage <5%. Coarse failures retained; 512 windows pass at 0.6161%, 0.6837% and 0.1769%. |
| Recovery/archive | Same accepted point identity and physical units; relative 1e-10, absolute 1e-12 where specified |

Published commercial reference values are distinguished from an executed
commercial solver comparison. Synthetic fatigue/rupture curves validate the
calculation workflow, not a calibrated component lifetime.

## Engineering closure

- Completed: first-batch installed project runs and seals; readable temperature,
  displacement and stress; diagnostic force/energy units and physical time.
- Completed: thermal plane-strain stored-energy correction and cancellation-safe
  global force normalization. Local solver convergence remains a separate check.
- Completed: energy-form preparation reuse and fixed-size tensor validation.
  The latter reduces median solve time by 39.81% in one 64-Hex8 joint-creep
  fixture with matching state/energy fingerprints. See the
  [performance admission](internal/symmetric_tensor_screen_20261130.md);
  no new composite full-run speedup is claimed.
- Completed: final source regression after activation, 7,895 passed and 265
  conditionally skipped, zero failures (8,160 collected). Earlier failures
  remain in the [regression review](internal/thermal_commit_review_20261130.md).
- Completed: broad native installed regression, 7,856 passes and 246 skips;
  eleven checkout-bound checks rejected the installed context and were verified
  separately in their required source context (47 passes, one scientific skip).
  Original failures remain in the [review](internal/thermal_commit_review_20261130.md).
- Completed: activation's installed impact gate (217 tests) and two-rank
  regional activation/recovery gate (eight tests per rank). Keep the separate
  native candidate identities recorded in their protocols.
- Remaining before release: aggregate review, impact-selected remote CI when
  authorized, then explicit release authorization. No PR/release yet.

## Next physics gate, without reopening P92 fitting

1. **Creep heat-generation feedback.** Gate A distinguishes physical dissipation
   from backward-Euler energy defects and passes. Gate B now has bounded serial
   implementation and independent numerical passes: same-mesh coupled execution,
   explicit conversion fraction, adiabatic and conducting references, tensile/
   compressive relaxation, coherent rejection and joint restart. The ordinary
   installed example also passes. The final installed gate has 73 passes and
   one MPI-conditional skip; separate two-rank checks pass. The bounded Gate B
   is closed, with independent references, actual cutback and joint restart.
   This does not admit plastic hardening, nonzero thermal expansion, regional
   materials or MPI feedback.
   [Admission protocol](internal/creep_heat_feedback_protocol_20261129.md).
2. **Exact commercial-model compatibility.** HT-05 needs the published unified
   viscoplastic/softening/recovery equations; HT-06 needs tabulated J2,
   its original numerical target file. Delayed activation is now independently
   verified; it does not supply the missing plasticity law or target data.
   [Capability audit](internal/commercial_material_reference_audit_20261130.md).
   Do not approximate either benchmark by retuning a different existing law.
3. **Engineering material qualification.** Obtain matched-condition rupture
   and fatigue evidence with temperature coverage and uncertainty. NIMS data
   acquisition/terms and applicable standard editions remain open; these are
   not hidden prerequisites for using the already verified numerical routes.

The [source register](reference/high_temperature_evidence.md) owns acquisition
status. Raw-source gaps and failed P92 transfers remain visible; no scientific
claim is promoted merely because it appears in this plan.
