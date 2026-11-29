# AgentFEM product roadmap

Updated 2026-11-29. This page owns current priorities, not historical run logs.

AgentFEM keeps one public workflow:

`Study -> Model -> model.step(...) -> SimulationResult`

Reuse FEniCSx, Basix, PETSc and MPI. Software owns state, recovery, output and
verification; projects define physical models.

## Current work: 0.5.1

| Order | Deliverable | Gate |
| --- | --- | --- |
| 1 | Constant-stress creep, relaxation, thick cylinder | Existing strict tests, independent references, refinement and observed process exit |
| 2 | Prescribed-temperature creep, then sequential heat/mechanics | Units, physical-time transfer, reference response and restart |
| 3 | Accepted point histories to life assessment | Independent counting/integration, source identity and uncertainty scope |
| Alongside | Reviewed viewer Fit and lifecycle maintenance | Installed launch/close and representative viewer regression |
| Alongside | Portable material-state output and legacy reading | Arbitrary component counts; XML/HDF shape agreement; real reader/render checks without editing old results |

P92 parameter fitting is paused. Preserve research evidence without making
further fitting a release dependency. No new solver framework is needed.

Current evidence: constant-load/restart, relaxation, full-integration cylinder
stress and transient refinement, and prescribed-temperature sphere reference
gates have passed, including radial, angular and temporal sphere refinement.
Installed regression and steady/transient heat-to-creep analytical/recovery
checks have passed. Restrained thermal-expansion stress also matches an
independent creep ODE through complete-history temporal refinement.
Final field output carries accepted physical time and
has been read and warped through VTK. Solved thermal/creep point histories
also pass independent time-fraction integration and full-history recovery.
Next: review this batch, then verify independently referenced fatigue and
interaction workflows using the existing life consumers. Broader thermal
coupling remains separately scoped; no P92 fitting is needed.

## Authoritative entries

- [0.5.1 plan](release_051_verification_plan.md): scope and batch progress.
- [Evidence guide](reference/high_temperature_evidence.md): sources, tests,
  reporting rules and case-specific acceptance definitions.
- [Verification results](creep_fatigue_verification.md): historical science evidence.
- [P92 evidence](p92_validation.md): experimental comparisons.
- [Testing policy](development_testing.md): proportional checks and CI.

The local changelog records 0.5.0 dated 2026-11-25.
The [0.5.0 preparation record](release_050.md) retains its original sequence;
candidate instructions there are not today's pending tasks. Check live remote
status before merging or publishing; this plan grants neither authorization.

## History

The previous 2,452-line document is preserved in the
[historical snapshot](product_roadmap_history_20261128.md), in the same directory
so its relative links remain valid. Old release states, branch counts and
research next steps are dated evidence, not current instructions.
Append new progress to the active version plan, not the snapshot.
