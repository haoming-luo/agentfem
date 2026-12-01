# 0.5.1 high-temperature verification plan

Recorded 2026-11-28; updated 2026-12-02. This page owns current priorities,
acceptance boundaries and release status. Detailed measurements, unsuccessful
trials and source provenance stay in the linked reports.

## Publication closure — 2026-12-02

0.5.1 is published from immutable commit
`9796639325404b2e7329d39507990548a9c54f99`.
[Final publication](https://github.com/haoming-luo/agentfem/actions/runs/46732081108)
passed Linux/MPI, macOS, the full Chaboche reference, optional learning and
candidate-bound platform audit. PyPI file hashes match the original build.
Checksums and verification reports accompany the
[release](https://github.com/haoming-luo/agentfem/releases/tag/v0.5.1).

The first publication attempt exposed missing result-reader dependencies in
the CI environment. Recovery then exposed macOS evidence bound to the dispatch
branch rather than the checked-out release tag. Both were corrected in
[PR #205](https://github.com/haoming-luo/agentfem/pull/205), with regression tests.
Recovery reused the original Linux wheel and source archive; no release tag
was moved and no scientific threshold was relaxed. The post-release branch
uses 0.5.2.dev0, preserving a distinct installed version identity.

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
- The 2026-12-02 authorization covers merging #204, freezing 0.5.1 and
  publishing after exact-artifact acceptance. The user's daily environment
  is not replaced by a verification candidate.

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
| Creep dissipation heat feedback | Serial homogeneous small-strain 3D, constant thermal properties, zero expansion; independent insulated/conducting/relaxation references and joint recovery | [Heat-feedback acceptance](internal/creep_heat_feedback_protocol_20261129.md) |
| Reversible thermal work with creep | Bounded nonzero expansion: entropy cycle, relaxation, Arrhenius feedback and nonlinear diffusion; installed example, output and recovery checks | [Reversible-heat protocol](internal/thermo_creep_reversible_protocol_20261130.md) |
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
- Baseline complete (before heat feedback and tabulated J2): source regression
  after activation, 7,895 passed and 265
  conditionally skipped, zero failures (8,160 collected). Earlier failures
  remain in the [regression review](internal/thermal_commit_review_20261130.md).
- Baseline complete (before heat feedback and tabulated J2): broad native
  installed regression, 7,856 passes and 246 skips;
  eleven checkout-bound checks rejected the installed context and were verified
  separately in their required source context (47 passes, one scientific skip).
  Original failures remain in the [review](internal/thermal_commit_review_20261130.md).
- Completed: activation's installed impact gate (217 tests) and two-rank
  regional activation/recovery gate (eight tests per rank). Keep the separate
  native candidate identities recorded in their protocols.
- Aggregate local review is complete. The authorized integration review now
  includes main's installation improvements (#203). PR #204 is merged after
  complete CI passed at `a9fb8c13`; its development identity remains recorded.
  Version 0.5.1 is now frozen for exact release-artifact acceptance.

## Release closure checklist (2026-12-02)

| Item | Required closure | Current status |
| --- | --- | --- |
| Integration | Preserve #203; complete numerical, installed Linux/macOS and MPI CI | Passed; #204 merged as `ce4d8d35` |
| Version and capability contract | Package, documentation, citation and immutable contract agree | Frozen to `0.5.1`; no numerical change during promotion |
| Exact release artifacts | Clean wheel/sdist, source/native identity and installed release gate on those artifacts | Required by tag publication workflow; development-wheel evidence is not substituted |
| Installation and recovery | Ordinary installed project loop, checkpoint/output and platform gates | Passed in #204; exact final artifact checks repeat in publication workflow |
| Release notes and provenance | Features, scopes, reproducible references, measured performance and artifact identities | [Release notes](release_051.md), changelog and source register synchronized |
| Maintainer decisions | Merge and publication approval | Authorized 2026-12-02; upload remains conditional on final gates |

Integration evidence: [Test run 46551280105](https://github.com/haoming-luo/agentfem/actions/runs/46551280105)
and [PR acceptance record](https://github.com/haoming-luo/agentfem/pull/204#issuecomment-7298125011).
Final publication state and downloadable artifacts are recorded on the
[0.5.1 release](https://github.com/haoming-luo/agentfem/releases/tag/v0.5.1),
not inferred from the historical development counts below.

The remaining commercial HT-05/06 exact-model comparisons, P92 material-life
qualification and a new general total-energy ledger are separate research
gates. They do not block shipping the already verified bounded capabilities,
and they must not be advertised as completed features. No new full composite
speedup is claimed. Do not repeat the larger timing matrix merely for a
documentation or installation-only integration; rerun affected numerical gates
if executable numerical owners change.

## Next physics gate, without reopening P92 fitting

1. **Creep heat-generation feedback.** Gate A distinguishes physical dissipation
   from backward-Euler energy defects and passes. Gate B now has bounded serial
   implementation and independent numerical passes: same-mesh coupled execution,
   explicit conversion fraction, adiabatic and conducting references, tensile/
   compressive relaxation, coherent rejection and joint restart. The ordinary
   installed example also passes. The final installed gate has 73 passes and
   one MPI-conditional skip; separate two-rank checks pass. The bounded Gate B
   is closed, with independent references, actual cutback and joint restart.
   Its original gate does not admit plastic hardening, regional materials or
   MPI feedback. Nonzero expansion now has a distinct constant-stress-capacity
   gate with independent entropy, nonlinear diffusion and Arrhenius checks;
   installed closure is tracked separately below.
   [Admission protocol](internal/creep_heat_feedback_protocol_20261129.md).
2. **Exact commercial-model compatibility.** HT-05 needs the published unified
   viscoplastic/softening/recovery equations; HT-06 still needs its original
   numerical target file and exact model comparison. Tabulated J2 now has
   independent local, structural and joint-creep checks, with installed
   verification. Delayed activation and this material extension do not
   substitute for the missing reference data.
   [Capability audit](internal/commercial_material_reference_audit_20261130.md).
   Do not approximate either benchmark by retuning a different existing law.
3. **Engineering material qualification.** Obtain matched-condition rupture
   and fatigue evidence with temperature coverage and uncertainty. NIMS data
   acquisition/terms and applicable standard editions remain open; these are
   not hidden prerequisites for using the already verified numerical routes.

The [source register](reference/high_temperature_evidence.md) owns acquisition
status. Raw-source gaps and failed P92 transfers remain visible; no scientific
claim is promoted merely because it appears in this plan.

## Active closure sprint: 2026-11-30

User allocation: approximately 10–13 hours. Start from `9b9cf355`; retain the
no-PR/no-release boundary and the existing daily installation. The objective is
a usable, traceable high-temperature workflow, not another P92 fitting study
or a wholesale solver rewrite. Record completed changes and rejected candidates
here; detailed evidence belongs to the corresponding protocol.

| Priority | Work | Acceptance before admission |
| --- | --- | --- |
| P0 | Audit current capabilities, source records and unresolved combinations | One current status per capability; historical successes do not imply a newer candidate passed |
| P0 | Generic tabulated isotropic plastic hardening and its existing creep composition | Independent scalar roots; consistent tangent away from knots and one-sided checks at knots; scalar/batch parity; monotone state, unloading/reloading, rollback and joint restart; ordinary structural example |
| P0 | Connect solved thermal/creep state to the existing life workflow | Same-point accepted stress/temperature/strain histories, physical units, independent damage integral and recovery equality; no material-life certification from synthetic curves |
| P1 | Audit output and installed human/agent workflow | Ordinary check/run/inspect/verify, readable multi-field output and failed-run recovery; no case-owned writer or solver glue |
| P1 | Profile and reduce repeated work in the numerical architecture | Isolate assembly, factorization, local updates, copying and publication; compare whole accepted paths and failures; use fresh alternating timing confirmation, preserve cold-start cost and source identity |
| P0 | Freeze and verify one candidate | Targeted tests, full source regression, isolated installed examples, relevant two-rank checks, strict docs and capability agreement; report every failure/skip and collect process exit |

Plan allocation: audit/research first, then material and workflow development,
then measured execution changes, with the final block reserved for full
verification. Start long regression only after the numerical candidate freezes.
Do not rerun the entire CI on each edit. A performance hypothesis can be rejected
without blocking correctness fixes; publish no guessed speedup percentage.

Architectural invariants: keep Study/Model/Step/State/Result; reuse DOLFINx/PETSc
and existing material tables, transactions, output and diagnostics. Do not
introduce a second agent-specific execution path. Matrix sparsity reuse and
numeric preconditioner reuse are different decisions ([PETSc matrix guide](https://petsc.org/release/manual/mat/));
changed coefficients require an explicit refresh policy and convergence evidence.

### Current sprint evidence

- Tabulated J2: 90 targeted source tests, 130 shared-platform tests and 131
  isolated-installed tests passed. A normal installed project also completed
  with independent uniaxial reference checking. The installed run exposed
  missing J2 output unit labels; these are now fixed at the shared Step level,
  with unit-aware checkpoint checks. The refreshed isolated wheel passes both
  unit/checkpoint modes and the two heat-feedback-to-life gates; its ordinary
  project passes check/run/verify and multi-field visualization reading. The
  exact identities are in `evidence/creep/2026-11-30-tabulated-j2-candidate.json`.
- Heat-feedback-to-life: independent damage quadrature, 64/128/256-window
  convergence, interrupted recovery and archive round-trip pass in source and
  installed contexts. Finest damage error is 0.002312%, below the frozen 1%
  gate; this is a synthetic workflow reference, not material qualification.
  [Protocol](internal/heat_feedback_life_protocol_20261130.md).
- Full source regression for the frozen material/unit candidate completed:
  8,050 passed, 267 conditionally skipped, zero failures in 1,843.51 seconds.
  The later-collected heat/life and axisymmetric table tests are separate gates,
  not added to that count. Optional native, MPI and rendering skips retain their
  own verification obligations; this is not a release authorization.
- A whole-solve profile rejected matrix/KSP allocation as the first priority
  for the selected material-dominated fixture. The bounded isotropic J2/creep
  scalar reduction now passes the alternating whole-solve timing gate:
  10.327046 to 7.196715 seconds, a 30.31% median reduction, with unchanged
  stress/state/tangent/energy gates. It has 187 targeted and 151 broader impact
  passes; the native installed targeted gate adds 102 passes, including this
  path, tabulated J2, heat-to-life and field labels. Chaboche retains the full tensor
  path. This is not a new composite-contact speed claim. See the
  [execution screen](internal/material_execution_screen_20261130.md).
- Standard serial output now carries explicit arbitrary-history and
  axisymmetric component names into visualization without modifying arrays.
  The shared source gate has 71 passes and its installed selection passes.
  [Component protocol](internal/field_component_contract_20261130.md).
- The frozen native candidate's broad installed run has 8,073 passes, 247
  conditional skips and three checkout-path test failures. The three tests
  assumed the current directory was the repository; they now locate their
  source explicitly, and the complete 64-test module passes outside the
  checkout. The original broad failure report is retained. This candidate
  predates the subsequent dimensionless-history and reversible-heat edits.
- Reversible thermal work passes uniform entropy/ODE, Arrhenius, failure
  recovery and independent spatial/time refinement gates. Finest spatial
  temperature error is 0.00251%, cell-average stress error 0.0711%; both are
  below 1%. An ordinary isolated installed project passes check/run/verify;
  the installed impact gate passes 32 tests plus two example/output checks.
  This scope is covered by the later frozen thermal-batch source and installed
  regressions recorded below. The shared staggered
  iterator now continues until physical residual acceptance, within its
  unchanged iteration budget. Two-rank checks cover coordinated rejection,
  not distributed creep-heat admission.
  [Frozen reversible-heat protocol](internal/thermo_creep_reversible_protocol_20261130.md).
- The frozen reversible source regression completed with 8,151 passes, 267
  conditional skips and one inconsistent load-factor unit declaration.
  Diagnosis found solver histories labelled `1` alongside finite-J2 physical
  histories with missing units. The shared nonlinear and finite-J2 output
  producers are corrected; the actual exported manifest passes in the 151-test
  output/contract gate, with 224 transitive source tests also passing. Both the
  original and initial incomplete-fix failures remain.
- Thermal material batching and live-temperature expression reuse pass the
  independent candidate gates and alternating unprofiled whole-solve timing:
  median 6.387400 to 0.266728 seconds for 64 Hex8 cells/eight coupled windows.
  This 95.8242% reduction is limited to the measured material-dominated fixture;
  no composite-contact acceleration claim. Source promotion and 36 installed
  checks pass, alongside ordinary installed check/run/verify. Frozen commit
  `44c415ef` passes 8,178 source tests (267 conditional skips) and 8,150
  installed tests (247 skips). Two checkout-identity modules are covered by
  the source run rather than the installed run. See the
  [execution evidence](internal/thermal_creep_execution_20261130.md).
- A nonuniform Arrhenius creep/conduction/reversible-work combination has an
  independent finite-difference continuum reference with BDF/Radau agreement.
  Source and isolated installation pass stress/creep spatial gates at
  0.2135%/0.3810%. See the
  [combination protocol](internal/nonuniform_reversible_creep_protocol_20261130.md).
- Accepted-trial Newton reuse and solve-local matrix/KSP preparation are now
  promoted into the work branch after independent path/resource and timing
  checks. Line-search reuse reduces a 64-cell fixture's median solve time by
  19.95%; subsequent linear preparation reuse reduces the 512-cell fixture by
  12.98% and the 64-cell fixture by 9.71%. These separate measurements are not
  added or extrapolated to composite runs. See the
  [Newton protocol](internal/creep_newton_reuse_protocol_20261130.md) and
  [linear preparation protocol](internal/creep_linear_preparation_protocol_20261130.md).
- Generic resource and acceptance fixes cover creep, J2, small-strain user
  materials, finite-strain user materials and viscoelasticity. Combined source
  impact tests pass 358 checks with one MPI-conditional skip; combined
  two-rank event-boundary rollback/recovery passes 32 checks per rank with one
  serial-only skip. These modifications postdate `44c415ef`; final installed
  verification remains separate. No new public lifecycle abstraction is added.
  [Lifecycle review](internal/mechanics_resource_review_20261130.md).
- The `f0f00eda` source lifecycle freeze completed with 8,247 passes, 285
  conditional skips and one failed NAFEMS cylinder test. A failed MUMPS
  factorization survived the cutback in a reused KSP. Commit `8383f430`
  invalidates that failed context; the original cylinder and two injected
  failure modes pass in the 28-test repair gate. The corrected full source
  gate passes 8,250 tests (285 conditional skips); the native installed gate
  passes 8,222 tests (265 skips). Do not describe `f0f00eda` as passed.
  [Failure and repair evidence](internal/creep_factor_recovery_20261130.md).
- Ordinary installed lifecycle projects complete check/run/inspect/verify.
  The separate user-material workflow passes continuous, interrupted and
  resumed execution, sparse output and real VTK field/warp checks. These
  reports retain the pre-repair package identity rather than being relabelled
  as corrected-candidate evidence.
- Rejected performance experiment: existing heat-owner matrix refresh reduced
  a 64-cell/eleven-window whole solve by only 0.25%, below the frozen 3% gate.
  Keep the simpler current lifecycle. [Decision](internal/thermal_preparation_refresh_protocol_20261130.md).
- Independent total-energy derivation and insulated structural checks pass;
  the conducting raw-gradient flux refinement check does not. No new public
  total-energy channel is admitted. [Separate research gate](internal/thermo_energy_ledger_protocol_20261130.md).
- The conducting discrepancy is now explained by the endpoint-basis volume
  storage/source contribution (identity error below 5.4e-13); finer meshes
  reduce the raw-gradient difference. The original coarse-grid failure is
  retained, not converted into a pass.
- Final numerical candidate `2c86c3c4` adds coordinated coupled-participant
  linear acceptance. Source and installed impact gates each pass 120 checks
  with two MPI skips; the installed two-rank selection passes 40 checks per
  rank, with one serial-only skip and one serial creep/heat deselection.
  Four ordinary installed projects pass check/run/inspect/verify. Installed
  viscoelastic/damage history workflows retain identical continuous/resumed
  state, all 16 frames, four-frame sparse output and VTK warp fields.
  Final source closure passes 8,259 tests with 285 conditional skips, zero
  failures and normal process exit (1,210.90 seconds). The two serial impact
  skips also pass their separate two-rank installed boundary checks. Native
  full-installed baseline coverage remains bound to `8383f430`; the final
  installed selection is bound to the `2c86c3c4` wheel. Larger-mesh timing
  has subsequently passed its separate gate below.
- A further accepted-energy batching prototype is not promoted: independent
  confirmation gives only 2.68% whole-solve improvement, below its frozen
  3% target. [Decision and raw evidence](internal/creep_energy_batch_screen_20261130.md).
- Eighteen explicitly located external originals or cached reference pages
  match their recorded SHA-256 values. The reusable standard-library audit
  reports missing and changed files separately, without downloading anything.
  URL-only dataset entries are listed outside that checked scope. Unacquired
  data and redistribution permissions are not inferred from cache integrity.
- Larger-mesh closure passes complete accepted-state and heat/energy paths at
  512 and 8,000 cells, under both default and explicit MUMPS policies. The
  architecture changes reduce median whole-solve time by 19.78%/5.79% with the
  default backend and 16.61%/10.14% with MUMPS. Cross-backend states also meet
  unchanged gates at both sizes; same-code 512-cell alternating backend timing
  gives a separate 27.13% reduction. These percentages are not added and do
  not describe the explicit composite case. See the
  [scale protocol](internal/creep_scale_confirmation_20261130.md).
- Final supporting-tool checks pass 21 tests in both source and installed
  environments; all 58 knowledge cards, strict documentation, and retained
  source-cache checks pass. Four installed projects still verify after moving
  to the durable archive. Compact records are retained under
  `evidence/creep/2026-11-30-final-review.json` and
  `evidence/creep/2026-11-30-relocated-projects.json`.
  This closes the local batch, not remote CI or release authorization.
