# AgentFEM product roadmap

Updated 2026-12-02. This page owns current priorities, not historical run logs.

AgentFEM keeps one public workflow:

`Study -> Model -> model.step(...) -> SimulationResult`

Reuse FEniCSx, Basix, PETSc and MPI. Software owns state, recovery, output and
verification; projects define physical models.

## 0.5.1: published

[PR #204](https://github.com/haoming-luo/agentfem/pull/204) is merged. Its complete
Linux/MPI and macOS installed-wheel CI passed. Version 0.5.1 is published on
[PyPI](https://pypi.org/project/agentfem/0.5.1/) and
[GitHub](https://github.com/haoming-luo/agentfem/releases/tag/v0.5.1).
The [exact-artifact publication run](https://github.com/haoming-luo/agentfem/actions/runs/46732081108)
passed all gates; see [release notes](release_051.md). Development resumes as
0.5.2.dev0 without changing the immutable 0.5.1 tag or distributions.

| Order | Deliverable | Gate |
| --- | --- | --- |
| 1 | Constant-stress creep, relaxation, thick cylinder | Existing strict tests, independent references, refinement and observed process exit |
| 2 | Prescribed/solved temperature and bounded two-way creep heat | Physical time, independent response, dissipation/reversible heat and joint restart |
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
Fatigue counting and interaction arithmetic now have independent workflow
checks. The current sprint adds tabulated J2 hardening, creep-heat feedback,
reversible thermal work, accepted-state recovery and measured execution reuse.
The active version plan records their exact admitted scope and candidate
identity. Corrected-candidate source regression and installed workflow/recovery
checks now pass. The 512/8,000-cell architecture and backend confirmations also
pass complete accepted-state comparisons. Development and integration gates
are closed, including final distribution acceptance. Distributed two-way feedback, regional materials and a public total
thermomechanical energy ledger remain separate gates.

## Authoritative entries

- [0.5.1 plan](release_051_verification_plan.md): scope and batch progress.
- [Evidence guide](reference/high_temperature_evidence.md): sources, tests,
  reporting rules and case-specific acceptance definitions.
- [Verification results](creep_fatigue_verification.md): historical science evidence.
- [P92 evidence](p92_validation.md): experimental comparisons.
- [Testing policy](development_testing.md): proportional checks and CI.

## Next development priorities

1. Improve real installation-to-result workflows from user evidence, retaining
   one public API and asking before optional follow-on simulations.
2. Extend generic material/thermal combinations one verified scope at a time:
   regional materials and temperature dependence, then contact or MPI as needed.
3. Strengthen common mesh/element compatibility and the lightweight result
   viewer; preserve direct opening, smooth interaction and recoverable results.
4. Profile complete accepted paths before choosing further execution changes.

P92 fitting and exact HT-05/06 commercial-model studies remain separate research
work. They do not hold up the verified release scope.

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
