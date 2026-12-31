# AgentFEM product roadmap

## 0.6.3 · Cast3M engineering verification

Reproduce the physics, independently check the reported values, and make a
wrong model fail even when the solver converges. **Intake closed at batch
16: 164 decks (78 + 42 + 44).** The frozen `validation/cast3m/ledger.tsv`
counts inputs by filename and SHA-256, not successful runs. Further batches,
new formulations, extra teaching projects and unrelated tuning go to the
next cycle. Only incorrect results, output, claims or broken existing
workflows justify code changes during qualification.

| Gate | Release condition |
| --- | --- |
| Scope and provenance | Pin each deck, physical assumptions, observable, unit, signed component, denominator and tolerance before solving. Separate archive records from fresh same-input runs. |
| Baseline | Repeat all 80 installed runs and all 234 original checks. Audit field histories, integration points, signed reactions and independent missing-load controls. Resolve material discrepancies before promoting a claim. |
| New coverage | Account for each new input and its required paths. Missing physics, unsupported routes or failed checks stay open until fixed or explicitly adjudicated. A substitute mesh or partial path never counts as the original run. |
| Product | Freeze one source revision. Qualify installed macOS and Linux, supported native Windows workloads or early refusal, affected MPI and restart paths. Preserve the PDE and shell contracts. |
| First use | Two new agents independently modify three different installed projects each. Predict a change, run it, reopen the exact result and distinguish a failed check from a failed calculation. |

Test engineering owns the frozen source cards. The platform team
owns shared numerical fixes and independent verification. Integration owns
shell regressions, CI and distribution checks. No case-specific solver or
change to a physical limit is a substitute for a missing capability.

**Exit decision, in order:**

1. Preserve the [combined replay](https://github.com/haoming-luo/agentfem/tree/058711e87d9ebfd36219dd77d0fbc8d957dd1d06/validation/portability)
   for batches 15–16 and the ten cell-centred heat controls. Count the 14
   projects as 13 source inputs. Keep the mixed-boundary miss open. Obtain
   the original meshes and paired solver output or record explicit exclusions;
   a substitute-grid pass is not an original-grid acceptance.
2. Adjudicate the heat-interface, modal and near-incompressibility
   discrepancies. Preserve failed measurements and the original denominator
   even if an alternative approximation passes. Record missing external runs.
3. Replay the full inventory and negative controls on one installed build,
   including the download ZIPs. Recheck supported Windows forms, macOS/Linux
   numerical parity, restart, MPI and the PDE/shell regressions. Repeat the
   independent first-use gate for changed workflows before signing off.

Stop development after this pass. Freeze the candidate when the table
above is green and each exception has a named reason and an explicit
disposition. Unsupported features must fail clearly. A known comparison
miss may be excluded from the advertised scope, never relabelled as a
pass. Unexplained regressions, silent field corruption, missing evidence
for a supported path or an unreviewed exception mean **hold**. Correct the
blocker and repeat affected checks on the fixed revision; do not start a
new case campaign. Release authorization is a separate decision.

## 0.6.2 candidate · verified PDE extensions and optional GPU execution

**Give an agent a new equation, boundary data and a checkable target.**
It should be able to produce a readable, runnable case using installed help
alone. Prefer a physical Study, then existing operators. Supply only the
missing weak terms. Keep the physical assumptions and acceptance criteria
in the case. Keep assembly, differentiation, state transitions, results
and verification in the platform. No per-equation solver or new Step family.

| Gate | Deliverable | Acceptance |
| --- | --- | --- |
| P0 · Find the right level | [Installed guidance](guide/ufl_adoption.md) for the [eleven benchmark families](pdeagent_bench.md#boundaries-of-the-adapter). | Bilingual queries resolve to a physical workflow or operator recipe. Check imports and execute snippets. Distinguish available building blocks from verified solves. |
| P0 · Compose fields | Stationary and time-dependent coupled nonlinear scalars on the same interfaces. | Check both fields against independent solutions, read back every saved frame, reject a reversed flux despite convergence. Force a failed increment, compare restart with continuous execution and reject swapped component order. |
| P0 · Independent first use | A fresh agent receives a new coupled problem and only the installed package. | No repository lookup, custom assembly, time loop or solver. Check field errors and refinement against predeclared tolerances. Repeat with changed data. Publish and reopen the exact run. |
| P0 · Qualify targets | Test the same case on the frozen installation and retain existing Study regressions. | Compare serial and two-rank results. On native Windows run supported forms and reject missing signatures before state advances. No silent JIT, target switch or changed physics. |
| P0 · Extend without desktop compilation | [Preflight all reviewed integrals](guide/ufl_adoption.md#adding-reviewed-weak-forms-on-windows), including tangents and checks. | Compile only missing keys on a matching builder. On another Windows runner verify the independent digest, reject conflicts, install once, reuse in a fresh process and compare all fields with both PETSc targets. |
| P1 · Broaden coverage | Vector–scalar systems, pressure references, second-order transients and split fourth-order problems. | Promote each path only with a reference solution, constraint or balance check and a failing control. Reuse existing flow, dynamics and split operators. |

**Evidence so far.** The [first-use study](guide/ufl_adoption.md#first-use-verification-on-an-installed-package)
tested a linear pair and a separate nonlinear transient on one Mac.
The [combined numerical check](guide/ufl_adoption.md#combined-check-two-nonlinear-transient-fields)
passed on one and two Mac PETSc ranks. A [blind three-field test](guide/ufl_adoption.md#blind-test-three-reacting-fields)
now exercises a new agent on a coupled nonlinear transient, including
a changed coefficient and a wrong equation that still conserves the total.
The [mixed-system checks](guide/ufl_adoption.md#mixed-fields-pressure-references-and-fourth-order-equations)
cover continuous vector–scalar fields, pressure gauges in closed Stokes
flow and a Navier biharmonic split. The [cross-target workload](guide/ufl_adoption.md#adding-reviewed-weak-forms-on-windows)
now checks incremental installation on a second Windows runner and
compares every fine-grid field, not just summary errors. The
[second-order transient gate](guide/ufl_adoption.md#second-order-transients)
adds a blind damped-wave case, independent space and time refinement,
and a wrong damping coefficient that a displacement-only check misses.
The [restart check](guide/ufl_adoption.md#resume-a-second-order-problem)
compares the actual continuation frames, rejects a changed input and
reopens the selected result even after a later failure. Track checkpoint
fidelity separately from errors against the analytic solution.
The Windows, Linux and macOS installed checks for the joint development
snapshot are recorded in `evidence/installed_projects/2026-12-27-062-joint.md`.
These checks do not qualify arbitrary mixed
elements, open flow, clamped plates or user-side compilation on Windows.
Keep the [platform contract](platform_support.md)
and [portable project checks](portable_projects.md) as regression requirements.

### Candidate gates

| Check | Evidence and remaining decision |
| --- | --- |
| Model and verify | [Custom equations](release_062.md) use the shared solver and result paths. Keep field-wise controls and negative tests. Do not certify a new model from solver convergence. |
| Editable projects | Apply the [case review](reference/benchmark_architecture.md#review-a-new-case-or-a-migration) to changed projects. Verify both the default and a changed physical input from an installed package; check run identity, units and independent evidence. |
| Install and recover | [Windows](https://github.com/haoming-luo/agentfem/actions/runs/52061889328), [Unix](https://github.com/haoming-luo/agentfem/actions/runs/52061884937) and [numerical parity](https://github.com/haoming-luo/agentfem/actions/runs/52061871789) passed on 6100dd62. Repeat on the PR head. The [8c31c1c3 package](https://github.com/haoming-luo/agentfem/actions/runs/52066794801) also passed a direct upgrade and rollback against 0.6.1 on macOS ARM64, separate from the 0.6.0 migration. |
| Accelerate | The [installed nonlinear Step](internal/gpu_execution.md#nonlinear-step-on-a-tesla-t4) passed with CPU, CUDA material, cuDSS and both on 8c31c1c3. Retain rejection checks and the slower T4 result on this small control. The [automatic policy](internal/gpu_execution.md#learning-from-ordinary-solves) starts fresh workloads on CPU. Recheck eligible device choices on the integrated build. |
| Freeze | Require API review, documentation and scientific checks, a clean source build, installed serial and MPI suites, and matching candidate artifacts. Keep the development identifier until a separate version freeze. |

**Public API review vs 0.6.1.** The installed candidate at `154a3018`
exposes 1,796 calls across 58 modules, up from 1,782. No module or call
was removed. The strict comparison identified 13 changed signatures.
Existing positional arguments retain their order. Review the new compute
policy, MPI communicator, contact quadrature and friction controls, Maxwell
density, transient Jacobian, checkpoint component names, GPU probe and
upgrade report version. Material probes now accept coordinates as an
alternative to a cell index. A cell without a point index still selects
point zero.

For the 0.6.1 snapshot, resolve the four lazy backend exports before
inspection. The candidate declares them directly. The audit reports opaque
constructors separately. Test old checkpoints independently of call signatures.

## Shell forming · 0.6.2 experimental candidate

Reuse the [section and tool contracts](reference/plastic_shell_development.md#translating-3d-rigid-tools).
Keep geometry, motion, contact laws and checks visible in the project.
Private tool geometry and acceptance data stay outside the library.

The [explicit shell path](reference/plastic_shell_development.md#explicit-shell-dynamics)
targets single-rank, initially flat Q1 blanks with translating tools.
Qualify the integrator, contact equations and restart independently.
An engineering tolerance check on a particular part is a separate gate.
Keep that gate open until a full stroke and all required measurements exist.

| Gate | Pass condition |
| --- | --- |
| P0 · Implicit recovery and discovery | Only typed local return failures permit material cutback. Restore the sheet, layers and tool histories; compare against the same accepted path. Reject invalid data, exhausted retries and unsupported explicit shells with actionable diagnostics. Screen first approach without adding constraints. |
| P1 · Spatial inertia | Reuse the existing Q1 shell and central difference. Check mass, angular momentum, finite multi-axis rigid motion, drilling treatment, converged first bending frequency (within 2% of an independent reference), yielding and unloading. Fixed-axis motion is not this gate. |
| P1 · Common physical faces | Share projection, friction history and offset moments. At identical states compare force, moment, slip and work for analytical and triangulated tools, including reversal, separation and recontact. Reassess stability on contact; vary step size, mass scaling and mesh separately. |
| P1 · Public dynamic Step and restart | Initially one rank, flat blanks and translating tools. Require density, stability evidence, translational and rotational inertia, restart with half-step state and accepted-only tool/blank frames. Verify energy and residuals before static handoff. Run the same public model outside the checkout. |

Freeze comparison stations and error norms before each study. For a
quasi-static control, target at most 1% final displacement and 3% force
curve relative L² changes under time refinement at equal stroke. Check
rate and added mass independently. Do not infer process accuracy, S4R
equivalence or self-contact support from those checks.

The [dynamic press check](reference/plastic_shell_development.md#explicit-shell-dynamics)
covers time refinement and restart in an installed serial JIT build. Peak
plastic strain still changes with mesh refinement. Native Windows support
and full-stroke validation on a production part remain separate gates.

The opt-in [one-point Q4](reference/plastic_shell_development.md#one-point-director-q4-experimental)
uses an independent director and rate-form J2 history. Gate it separately
with skew bend/twist patches, reversed plasticity against a 3-D return,
vibration, stick/slip, separation, rollback, thread-count and restart
checks. Compare actual installation-to-result timings at the same settings.
A complete stroke does not establish manufacturing tolerances.
The in-plane bending patch and paired contact controls are recorded in
`evidence/contact/2026-12-28-q4-membrane.md`. For the subsequent change to
nodal areas, the force comparison and outstanding checks, see
`evidence/contact/2026-12-28-q4-tributary-area.md`. Passing a part-height
check does not validate local strain or a mesh-dependent envelope.

## 0.5.6–0.6.0 baseline: one project from Windows to a workstation

**Write the problem once. Choose where to run it. Open the result on either
machine.** The first user should be able to install on Windows without WSL,
solve a small problem locally, run the unchanged project on Linux, macOS or
WSL2 and bring back the exact result. Keep one AgentFEM, one public workflow
and one result format. No second case language or user-facing edition.

| Milestone | First deliverable | Decision to advance |
| --- | --- | --- |
| 0.5.6 | One native Windows Conda install, including the solver and viewer. Absorbs the computing and installation work planned for 0.5.7–0.5.8. | Both conda-forge and TUNA must work independently for a fresh standard user. Preserve installed template and project parity. No WSL, SDK, separate AgentFEM installer or mixed channels. |
| 0.5.7 | Keep one operator definition across backends. Reduce installed startup cost. | [Architecture and acceptance](#057-cross-platform-maintenance). Preserve numerical controls and prove failure detection before changing the pack. |
| 0.5.9 | Hand the same project to a configured target and return the result. | No case edits. Verify run identity, transferred artifacts, failure recovery and offline viewing. |
| 0.6.0 | Qualify one end-to-end workflow on frozen artifacts. | Independent human and agent first use, platform parity and existing full-route regressions pass. |

These are ordered acceptance milestones, **not required release numbers**.
Start cross-platform file and path tests in 0.5.6. Do not wait until 0.5.9
to discover an incompatible format. The [execution plan and evidence](portable_projects.md)
define the scope, ownership, numerical checks and stop conditions.
The [Windows guide](windows_agent_installation.md) covers native installation and WSL2.

New general multi-body contact and progressive fracture follow the portability
gates. Keep regression fixes for existing physics in scope throughout.

### 0.5.7 cross-platform maintenance

This is an engineering milestone. The 0.5.6 project inventory is the regression
floor. No change to the project language, Step responsibilities or release cadence.

| Order | Deliverable | Evidence required to advance |
| --- | --- | --- |
| P0 · operator discovery | Keep physical definitions in the shared factories. Discover new families and flag unguarded compilation in CI. | Missing factory, missing signature, empty cell and unguarded JIT changes fail with an actionable diagnostic. No new per-platform case code. |
| P0 · installed checks | Read one inventory per inspection. Load only requested kernels during analysis. | Capability inspection imports zero kernels. Full diagnostics check all binaries and exports. A same-size file change after a successful load must be detected. Invalid ABI and unsupported forms keep their distinct errors. |
| P0 · numerical parity | Compare independent analytic controls using installed packages from one commit. | All 66 checks on Windows x64 without JIT and PETSc controls on Linux and macOS pass the [existing tolerances](development_testing.md#native-operator-coverage). Preserve MPI regressions. Prior artifacts are controls only. |
| P1 · pack size and startup | Evaluate grouped compilation against one module per key using identical flags and an empty cache. | Target at least 30% fewer binary bytes and 20% lower median first full inspection time on Windows. Preserve every key, expression point, coefficient order, export mapping and diagnostic. Retain the old reader until compatibility is demonstrated. |
| Release review | Reinstall outside the checkout, then exercise the [portable workflow](reference/portable_workflow_056.md). | 7/7 templates and 26/26 projects with unchanged inputs and tolerances. Include interrupted runs, return to another platform and offline verification. Record separate clean Windows, Unix and MPI evidence. |

Run cheap inventory and negative tests on each affected change. Reuse existing
hosted build jobs for binary and numerical evidence. Run the complete project
suite on the frozen candidate. Report artifact size, build and startup times
separately from solve time. A faster package cannot offset a failed physical check.

**Candidate evidence** · [Windows](https://github.com/haoming-luo/agentfem/actions/runs/50813768634)
and [Unix/MPI](https://github.com/haoming-luo/agentfem/actions/runs/50813838012)
tested runtime `b6738484`. The Windows package retained 529 kernels in 67
libraries. Their combined size fell from 20.57 to 14.36 MB. The median
first full pack inspection fell from 868 to 196 ms in five alternating
fresh-process pairs. These timings exclude interpreter startup and solves.
Both dependency channels passed on Server Core. The candidate passed 66
operator controls on all three platforms, and 7 templates and 26 full
projects on Windows and Mac. A clean Windows 11 desktop remains a separate
acceptance environment.

### Release plan · two public deliveries

Ship **0.5.6** for native Windows installation. Reuse the existing numerical
work. Target **0.6.0** for project handoff and independent first use. Only
introduce an intermediate release for a concrete user need.

- Qualify one Windows package built from the release source distribution.
  Test it with each source independently on a clean account. Keep package
  readiness separate from optional simulations. Check a new Windows 11 x64
  profile without WSL or an SDK, including offline reuse and the viewer.
- Preserve the [numerical controls](reference/portable_workflow_056.md)
  for 7 templates and 26 standard projects, including the shared mesh and
  two adaptive controls. Run existing Unix, MPI and packaging checks. Keep
  the square-cup experimental discrepancy visible.
- Record upstream publication and mirror availability independently.
  Repeat the install with no local candidate or cache before advertising
  each channel. If synchronization is pending, keep working installations.

**0.6.0.** Move declared inputs through an existing trusted execution target,
return one exact run and verify it offline. Test failure recovery, interrupted
transfers and old projects before advertising end-to-end portability.

**Maintenance rule for both milestones.** Define each physical law once.
Extend the existing form factories and derive pack inventory from the build.
The two algebra paths share constitutive updates, convergence decisions and
result semantics. Compare them locally before spending Windows runner time
on binaries or setup. Require a size and startup delta for new form families.
Reject unsupported requests before execution where the required capability
is known. Never rewrite a case or change its solver to improve coverage.

### Ownership and acceptance

[Track A](https://github.com/haoming-luo/agentfem/issues?q=is%3Aissue+label%3Atrack-a)
maintains packaging, project portability and independent installed checks.
[Track B](https://github.com/haoming-luo/agentfem/issues?q=is%3Aissue+label%3Atrack-b)
maintains numerical kernels, native builds and independent mathematical controls.
Use the [milestones](https://github.com/haoming-luo/agentfem/milestones) for
dependencies and attach one commit, run, artifact digest and comparison per batch.

The heat and cantilever tests remain first-use checks. The expanded
[0.5.7 inventory](https://github.com/haoming-luo/agentfem/issues/231) targets
seven templates and 26 complete projects. Checkpoint probes, section checks
and overlapping validation suites do not increase that count. Review the
capability matrix beyond this inventory at the
[0.6.0 decision](https://github.com/haoming-luo/agentfem/issues/242).
Retain the physics, requested solver, numerical stopping criteria and original case.

## Optional GPU execution · development track

[GPU roadmap](internal/gpu_roadmap.md) · [Current evidence and reproduction](internal/gpu_execution.md).
The installed explicit Step now composes Tet4 or Hex8 integration,
elastic, J2 or Maxwell response, and optional contact on one rank.
Three public controls verify restart, reaction and energy. The separate
wave control measures the workflow including file output. CPU remains
the default and MPI retains its existing execution path.
This track does not assign a release number or change platform support.

## Earlier plans and evidence

The versioned sections below preserve past decisions, scope limits and test
records. Follow the sequence above for new work; use the original review
gates below when changing an existing subsystem.

## 0.5.5: model a new problem and judge the result

A researcher should be able to change the mesh, materials or loading in
`case.py`, run the installed package and explain what the answer means.
Keep **Study → Model → model.step → SimulationResult**. The case states
the physics, units, measurements, tolerances and compute budget. AgentFEM
owns assembly, state, rollback and evidence. An agent can suggest choices
and interpret diagnostics; it must not silently change the problem, relax
a tolerance or launch an unrequested solve.

This is a plan, not a list of supported combinations. Track A owns material
history, thermal loading and result checks. Track B owns mesh, shell and
contact dynamics. Both use the same run, restart and viewer contracts.
Review each other's installed examples. Keep 0.5.4 qualification separate.

| Sprint | Priority and effort | What must work |
| --- | --- | --- |
| 1 | P0 · 12–20 h | Assign built-in and user history materials by region. Transfer a nonuniform temperature field into mechanics. Restart without losing state. |
| 2 | P0 · 18–30 h | Take an elastic four-node shell from mesh import to layer results. Check thin and distorted elements against independent references. |
| 3 | P0 · 10–16 h | Let a person or a fresh agent find a modeling error and check a result through the installed CLI and viewer. |
| 3b | P0 · spatial shell contact | Solve a full blank between independently translating 3D tools, verify sliding, release and checkpoint recovery. |
| 4 | P1 · 16–28 h | Explain the stable time step, test explicit dynamics against a baseline, and make local histories easy to compare. |

Original four sprints only: **56–94 engineering hours**, excluding CI queues and open research.
Release the verified P0 scope; unfinished experiments stay separate. Freeze
inputs, references and pass limits before each comparison. Retain the run ID,
package and build identity, machine, commands, errors and timings.

### 0.5.5 P0 ownership and acceptance for spatial contact

The spatial integration branch builds on Track B 868eda05. It owns the
shell-face adapter, trial projection, contact tangent, work, restart and L1–L4
tests. Track B retains elements, sections, explicit dynamics and their
established baselines. Track A retains material dispatch and general result
review. Reuse the same Study, Step, accepted fields and checkpoints. Do
not fork the finite-rotation shell or modify the existing profile solution.

[Local verification](https://github.com/haoming-luo/agentfem/blob/a11c47260b985cc01ae3de86f40cee9b2df51d15/evidence/contact/spatial-shell-055.md) and
[reproduction commands](https://github.com/haoming-luo/agentfem/blob/a11c47260b985cc01ae3de86f40cee9b2df51d15/validation/spatial_shell/README.md) cover the
P0 development branch. [Modeling guide](reference/plastic_shell_development.md#translating-3d-rigid-tools).
Release integration remains a separate decision.

1. Verify geometry, two physical faces and tool resultants. Pass the old
   draw-bend regression and an asymmetric full-width double-contact case.
2. Verify friction reversal, rollback, release, restart and installed
   output. Compare against the hemispherical stretching reference.
   Log external comparisons separately from self-convergence.
3. L5 in 0.5.5 adds joint equilibrium of a translating force-controlled
   holder, a prescribed punch and a fixed die. The NUMISHEET ’93 square
   cup completes 40 mm with checkpoint recovery at 15 mm. Both axial
   draw-in gauges fall within their experimental intervals with evolving
   face offsets. The [Barlat–Lian sheet law](reference/plastic_shell_development.md#barlatlian-sheet-plasticity)
   adds fixed rolling frames, plane-stress return and layer restart.
   The [paired study](release_055.md#square-cup-drawing) passes all
   three intervals on the two finer meshes with normal anisotropy.
   Keep directional draw-in and local thinning open.
   Keep tool rotation and multiple independent force axes
   separate from this single-axis capability.

### 1. Materials and thermal loading

- Reject unassigned or overlapping regions before assembly. Check series
  and parallel bars analytically, then an elastic matrix with a plastic
  inclusion and a damage material bonded to an elastic region. Keep each
  material's committed history independent, including user finite-strain laws.
- Compare a prescribed temperature field with the same field supplied by a
  one-way thermal solve. Check free expansion and bimetal curvature. Keep
  physical time separate from load fraction, including cutbacks.
- Inject a failed trial. Compare continuous and restarted displacement,
  temperature, reaction, heat and every material state at the same points.
  Check serial, two and four ranks before claiming parallel support.

### 2. Elements from input to results

- Evaluate MITC4 and MITC4+ for an elastic quadrilateral shell. Require six
  rigid modes, no extra zero-energy modes, membrane and bending patch tests,
  thin-limit and distorted-mesh convergence. Check the
  [Scordelis–Lo roof](https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.scordelis_lo_roof/scordelis_lo_roof.html)
  and [pinched cylinder](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-pinchcyl.htm).
  This is not an S4R alias. A later plastic shell must independently pass
  the 70 mm NUMISHEET '93 draw, unloading, layer history, force, moment,
  work and restart checks.
- Audit Hex8 locking and distortion first. Then prioritize Tet10, Quad4,
  Quad8/9 and beam section orientation and result labels. For each supported
  family, generate or import the mesh, preserve region and boundary tags,
  apply materials and loads, solve, recover and open labeled fields in the
  viewer. Reading connectivity alone is not solver support.

### 3. A result that can be checked

- Extend `check`, `inspect`, `verify` and `compare` in place. Check units,
  constraints, regions and element Jacobians before solving. Report force,
  moment and energy balance, local and global convergence and recovery.
  Separate file integrity, numerical checks and agreement with physics.
- Match coordinates and units strictly by default. For different meshes or
  time grids, require an explicit common station and sampling rule. Never
  silently interpolate or guess units. Test one deliberately wrong input
  and one valid project on each supported install path without reading source.
- Prioritize node and cell probes, histories, path plots, clipping, hiding
  parts, two-run comparison and CSV export. Open the exact run, field and
  frame named in a report.

### 4. Dynamics and performance

- Identify the cells limiting the explicit step. Compare local
  [mass scaling](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-massscaling.htm)
  with an unscaled reference and a rate study. Compare inertia, reaction
  curves, damage onset, dissipation, penetration and frictional work. The
  [66 min 49 s baseline](release_054.md) is not evidence that added mass
  preserves physics.
- Time complete accepted steps and whole runs at matched precision, output
  and CPU budgets. Separate cold and warm timings; do not add overlapping
  work. Prototype explicit-to-implicit transfer only after checking layer
  state and equilibrium. Keep the validated implicit route available.
- Defer full explicit forming, general self-contact, wedges and pyramids,
  GPU rewrites and further P92 fitting. No new CAD stack, agent language or
  platform installers in this scope.

## 0.5.4 case and API review

This work follows the ordered program below. Keep release packaging and
0.5.3 evidence separate. For new code use the
[case review matrix](reference/benchmark_architecture.md#review-a-new-case-or-a-migration).

| Track | First change | Next acceptance |
| --- | --- | --- |
| Modeling and numerical parity | NUMISHEET and end bending share mesh, selectors, shell kinematics and accepted output. [Full draw and release](reference/benchmark_architecture.md#full-draw-and-release-regression) matched at 70 checkpoints and 141 frames. The wheel reproduced all 71 peak and release frames. Two columns and two Norton projects reuse public field and mesh factories. | Further separate execution controls from editable physics. Retain the continuous comparison for release qualification. Check rejected increments and independent measurement. |
| Interaction and solver configuration | Shared contact properties bind existing rigid pairs and shell tools. Stage reviews resolve declared contacts. NonlinearStaticPlan reuses model.step. See [migration checks](reference/benchmark_architecture.md#interaction-migration-against-579efb4b). | Apply the same review to a second staged benchmark. Keep general search and self-contact separate from this API change. |
| API and benchmark review | Check all editable cases for direct backend imports. Retain independent formulations in their reference modules. | Review LE10, fracture, delamination, contact and thermal histories by owner. Inventory public names, duplicate implementations and temporary tools. Quote each caller, replacement, compatibility test and rollback before removal. |
| Native workflow integration | [Combined wheel evidence](reference/core_audit_054.md#combined-workflow-and-native-build-2026-12-14) covers the full implicit draw, restart and J2 regression. | Verify native delivery on supported platforms and distinguish installed acceleration from fallback. |
| Joint release review | Require a reviewer outside the implementing track. | Reconcile 0.5.3 final changes, run installed workflows, MPI and release checks, compare changed inputs and agree the supported surface before tagging. |

Do not add a parallel stage framework. UniformPath addresses fixed travel
only. Review any further generalization against at least one adaptive or
history-dependent application with a different control variable.

## 0.5.4: one modeling workflow, less work per answer

[PR #212](https://github.com/haoming-luo/agentfem/pull/212) integrates both
branches. The [combined RC](https://github.com/haoming-luo/agentfem/actions/runs/49728426323)
passed seven templates and two-rank MPI on Linux, macOS and WSL2. See the
[0.5.4 measurements](release_054.md) and [0.5.3 baseline](release_053.md).
Recheck each distribution against its own version, commit and package hash.

1. **Model once.** Keep the load path and measurements readable in the case.
   Check that each physical option reaches the calculation or is rejected
   before it starts. Verify both changed inputs and a failed trial.
2. **Solve efficiently.** Compare the same material, controls, precision and
   sampling. Distinguish installed accelerators from calls actually executed.
   Check force, work, accepted state and restart, not just a kernel's time.
3. **Read the right result.** Follow the run identity through summary,
   verification and visualization. Move a project, interrupt a solve and
   try again from a clean install. No source-code reading for a routine task.
4. **Freeze once.** Compare the public surface and installed examples with
   0.5.3. Repeat independent checks and affected MPI jobs on the combined
   build. Record untested platforms separately. See the
   [core audit](reference/core_audit_054.md) and [user path](workflow_usability.md).

Keep four-node shells and explicit forming as separate validation projects;
they do not follow from a faster implicit shell or an explicit solid run.

## Ordered whole-repository program: starting at 0.5.3

These are the original review gates. The M1–M5 evidence and earlier plans below
remain valid historical records, not competing work queues. A time budget is
not an acceptance criterion. Stop opening later architecture work if an earlier
design gate fails; continue independent diagnostics, documentation and tests.

| Order / planning window | Deliverable | Exit evidence |
| --- | --- | --- |
| 1 / weeks 1–2 | Inventory public API, projects, scientific modules, references, CLI/MCP/skills, viewer, distribution jobs and branches. Classify as keep, consolidate, migrate, deprecate or investigate. Freeze representative baselines and recovery points. | Each finding has an affected consumer, check and rollback. The [audit](reference/benchmark_architecture.md) distinguishes inventory of 3,133 tracked paths from detailed review of 21 benchmark modules; the installed-project count is below. |
| 2 / weeks 3–4 | Expose both end bending and forming through common material, shell, region, load and step capabilities. Keep the physical stages in the project. | Remove the project's dependency on the strip-forming recipe, not just its spelling. Change material and move a support without editing the solver. Check force, moment, work, thickness history, failure and restart. |
| 3 / weeks 5–6 | Make heat-to-stress and pressure-to-creep histories readable in both cylinder projects; keep independent solutions separate. | Modified temperatures/hold times actually change the solve; frozen defaults meet analytical gates. Installed workflow and upstream shell gates determine the first release window, **0.5.3**. |
| 4 / weeks 7–8 | Review remaining LE10, fracture, contact, cyclic material and delamination paths; connect admitted elements to standard fields, units, component names and section positions. | Review disposition for every entry; paired results on changed routes. Open composite damage, multicomponent history and shell layers without XML edits. |
| 5 / weeks 9–10 | Profile contact-, constitutive- and output-bound workloads; exercise interrupted writes, restart, close and idle shutdown. | Report cold, warm and accepted-step costs at equal accuracy. Last published frame remains readable; no rejected trial enters a restart. No speed claims from kernel-only timing. |
| 6 / weeks 11–12 | Blind installation/use from the public guide by a person and an agent; align docs, skill, MCP and CLI, retire proven obsolete paths. Freeze and test one set of artifacts. | Record extra commands, files touched, source lookups and recovery actions against baseline. Verify supported Linux/WSL workflows and upgrade behavior. Publish **0.5.4** only if there is distinct user value and release approval. |

Five cross-cutting gates: readable physics, demonstrated reuse, independent
scientific evidence, an upgrade/recovery path, and measured reduction in user
effort. No blanket file splitting, reference-deck retuning, P92 fitting,
disposable treatment of historical results, or default full-plate reruns.
The numerical kernel remains FEniCSx/DOLFINx/PETSc/MPI. Keep a single source
of truth for what a person edits, what an agent inspects and what executes.

At the 0.5.3 baseline, the repository inventory
and branch delta are recorded. The draw-bend project now declares the model
and its four phases directly; early installed restart, five shell layers and
tool-work comparisons have passed. From the frozen 69.875 mm state the
installed public project reproduced the last increment and full unloading;
all 702 edge positions agreed within 3.7e-11 mm. Both cylinder projects
now show their ordinary Steps and pass their frozen analytical limits; the
user-edit checks change actual field/energy histories. See the
[measured results](reference/benchmark_architecture.md#cylinder-teaching-projects-model-inputs-drive-the-solve).

The local installed-package gate now covers all 23 ordinary example projects:
each ran and verified, and the viewer reader opened all 93 saved frames.
The scope, wheel hash and per-project checks are in
`evidence/installed_projects/2026-12-11-macos.json`. This includes a short
forming run; the deep forming/release comparison is separate. Independent
first-use feedback and the latest remote platform checks are separate gates.

Historical 0.5.3 handoff check: copies of all 23 projects from both pointer formats were
inspected and verified locally. Moving the run no longer redirects a reader
to the original project. All 633 HDF5 arrays and reported quantities matched
the baseline in the 23 installed runs. See the [handoff and restart
record](reference/benchmark_architecture.md#project-handoff). These results
do not substitute for a blind first-use trial or native WSL2 acceptance.

The [0.5.4 development comparison](reference/core_audit_054.md#installed-cross-check-2026-12-16-performance-branch-before-integration)
uses a different package pair. It retains six small forming-array differences
and one work difference for review, rather than carrying forward an earlier
exact match.

**[0.5.2 is published](https://github.com/haoming-luo/agentfem/releases/tag/v0.5.2):** contact trial recovery and fixed-plane solid
J2 MPI (M1/M2), together with the installation guide and release checks.
See the [fixed-plane workflow and reproducible check](guide/incremental_numerical_controls.md#fixed-plane-j2-contact-on-mpi).
See [0.5.3](release_053.md) for the beam, shell and forming scope. First use on an unmanaged Windows PC remains separate from hosted WSL2 checks.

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

## Earlier contact and thin-structure priorities

### 0.5.x contact and thin-structure sequence (2026-12-02)

Keep the existing Study/Model/Step/Result vocabulary. P92 fitting stays paused.
The release-efficiency change is PR #207; this sequence does not authorize a
new release or expand standalone platform installers.

| Development milestone (not a separate release) | Scope | Acceptance before admission |
| --- | --- | --- |
| M1 (formerly 0.5.2) | Typed recoverable contact trials, joint rollback, actionable capability reasons; MPI groundwork | Fault injection AND real geometry, exhausted retries, permanent-error rejection, restart, no accepted-trial recomputation |
| M2 (formerly 0.5.3) | Bounded solid J2/rigid-contact MPI, beginning with frictionless analytical planes | Serial/2/4-rank state, residual/tangent, force/work; empty ranks, shared nodes, collective failure and no duplicate acceptance |
| M3 (formerly 0.5.4) | One elastic beam and one anti-locking shell route | Patch/rigid-mode tests, thickness and distorted-grid convergence, independent beam/curved-shell references |
| M4 (formerly 0.5.5) | Finite rotation and plastic shell section | Objective rotation update, directional tangent, through-thickness plastic history, unloading and restart |
| M5 (formerly 0.5.6) | Bounded two-sided shell forming | Consistent thickness/offset, force AND moment/work, two independent forming references |

**Release batching decision, 2026-12-02:** retain all five development
milestones, but consolidate delivery into at most two releases: 0.5.2 for
reviewed recovery/MPI foundations and 0.5.3 for the subsequently verified
thin-structure scope. One combined release is also possible if the evidence
converges together. No standalone 0.5.4–0.5.6 release is required by this plan.
Milestone completion does not trigger publication; this round authorizes
review, push and PR/CI only. Unverified shell/forming combinations stay out
of the admitted capability inventory rather than lowering their gates.

For each publication, freeze one source revision and reuse its passing
impact-selected CI and scientific evidence. Build the distributions once,
perform the installed acceptance against those exact bytes, and publish
those same bytes after authorization. A source/artifact change invalidates
only evidence it affects. Keep no new platform-installer matrix and record
workflow duration, repeated build count and the reason for any rerun.

Targets are scope proposals, not verified capabilities. Start with the recovery
gate, then the plane-contact MPI discriminator. Freeze one shell formulation
only after plate, curved-shell and distorted-grid prototypes. Do not require
distributed tool geometry for an analytical plane or conflate search parallelism
with an assembled, state-consistent MPI solve.

M3 first foundation (2026-12-02): the straight elastic Timoshenko operator
reuses the existing linear Step/Result, with six-channel analytical compliance,
patch, rigid-mode, graded-mesh and locking tests. See
[beam evidence and remaining gates](reference/elastic_beam_foundation.md).
The reviewed M1/M2 batch is PR #208 on #207;
subsequent beam work is isolated so that it does not restart the frozen batch's CI.
The [flat P2/CR plate discriminator](reference/elastic_plate_foundation.md)
also passes thin-limit, exact finite-thickness sinusoidal, distorted-grid and
rigid/curvature tests. It is not yet the curved-shell gate; no membrane or
plastic shell composition is enabled by those flat-plate tests.

The subsequent [elastic curved-shell foundation](reference/elastic_shell_foundation.md)
passes Scordelis–Lo and pinched-cylinder refinement on regular/distorted grids,
six rigid-mode checks, flat thin-limit rotation checks and drilling sensitivity.
Installed beam/plate and source-shell records are in
`evidence/contact/2026-12-02-thin-structures.json`. This advances M3's numerical
foundation. On 2026-12-03, beam/plate/shell named displacement, rotation and
section-resultant output, ordinary Model/Step usage, and shell serial/2/4-rank
full-field/output/rollback checks passed source and isolated installed acceptance.
M4 has a verified local plastic section (including unloading), objective
elastic rotation, a nonlinear end-moment strip, and mixed-space checkpoint
continuation. A private full-finite-strain traction-free material reduction
and thickness integrator now also pass independent Hencky/J2 moment,
objective tangent, offset and local history-replay checks. The flat cylindrical
strip now passes global plastic loading/unloading and joint mixed-field/layer
checkpoint continuation at one/two/four ranks. Layer histories
now use the common quadrature transaction, with collective failure and
four-to-one/two-rank continuation checks; the nonlinear assembly chain rule
also has an independent tangent test. These remain private building blocks,
not an admitted plastic-shell Step. Global mesh/thickness refinement, work
balance and curved-shell applicability remain open before general admission;
M5 contact is separate. See
[nonlinear shell gates](reference/plastic_shell_development.md).

#### Development and acceptance source register

Reviewed online on 2026-12-02. These are theory/implementation references,
not completed AgentFEM tests. Preserve original material, units, kinematics,
integration and boundary conditions when defining each executable reference.

| Source | Use | Difference to retain |
| --- | --- | --- |
| [PETSc domain errors](https://petsc.gitlab.io/petsc/main/manualpages/SNES/SNESSetFunctionDomainError/) | Distinguish trial-domain failure from permanent errors | Not every SNES method retries; our existing Procedure owns recovery |
| [ASiMoV contact](https://github.com/Wells-Group/asimov-contact) | Distributed assembly, communication and friction test references | Experimental Nitsche formulation, not proof of our J2/penalty composition |
| [COMET 3D beams](https://bleyerj.github.io/comet-fenicsx/tours/beams/beams_3D/beams_3D.html) | Beam frames, shear/bending and public implementation example | Verify against analytical cantilever and pure bending/torsion, not only another implementation |
| [COMET finite-rotation beam](https://bleyerj.github.io/comet-fenicsx/tours/beams/finite_rotation_nonlinear_beam/finite_rotation_nonlinear_beam.html) | Rotation parametrization and incremental formulation | Example acknowledges discrete path/objectivity limitations; do not inherit them silently |
| [Ko, Lee, Bathe 2016 MITC4+](https://web.mit.edu/kjb/www/Principal_Publications/The_MITC4_plus_shell_element_and_its_performance.pdf) | Membrane/shear locking, tying, zero-energy and patch tests | Elastic anti-locking evidence is not finite-strain plastic-shell verification |
| [Simo, Fox, Rifai 1990](https://www.sciencedirect.com/science/article/pii/0045782590900943) | Geometrically exact director update and nonlinear linearization | Bibliographic/abstract screening; complete derivation review still required |
| [Simo/Taylor plane-stress report](https://escholarship.org/uc/item/9919000n) | Local return map and consistent tangent | Do not substitute a small-strain return map for finite-strain J2 |
| [Abaqus shell sections](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-usingshellsection.htm) | Section points, thickness and offset conventions | Constitutive section integration is not a complete shell element |
| [Abaqus contact](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEITNRefMap/simaitn-c-contactgeneralstd.htm) | Surface thickness/offset and transfer of forces/moments | Mid-surface contact is not two-sided shell contact |
| [COMSOL Scordelis-Lo](https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.scordelis_lo_roof/scordelis_lo_roof.html) | Curved-shell reference | Freeze diaphragm constraints and theory before comparing deflection |
| [Abaqus pinched cylinder](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-pinchcyl.htm) | Curved-shell mesh convergence | Point-load response depends on the shell theory and sampling convention |
| [Abaqus draw bending](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm) | Geometry, forming/unloading sequence and input-deck links | Original uses Hill anisotropy; a J2 adaptation is NOT the original NUMISHEET experiment |

Each admitted benchmark must retain a source/version, exact input or acquisition
record, independent reference, predeclared tolerances, executable command and
observed exit/result. Source discovery is not a claim that decks were downloaded
or run. Separate mathematical, cross-code and experimental validation. Freeze
observable tolerances before the candidate comparison; do not impose one global
percentage on displacement, plastic history, contact force and work.

Official input acquisition checked on 2026-12-02 (local research copies, not
executed Abaqus results):

| Input | SHA-256 | Reproduction note |
| --- | --- | --- |
| [pinchcyl_s4r_reg55.inp](https://docs.software.vt.edu/abaqusv2026/English/SIMAINPRefResources/pinchcyl_s4r_reg55.inp) | `62a443a6615d8256bc5263a7d7430f927cef17c2dbedad296ee52208beb27792` | Regular 5×5 S4R mesh; reference response is a convergence target, not a requirement that this coarse mesh already matches it |
| [springback_std_both_surf.inp](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/springback_std_both_surf.inp) | `f5ff5a78f339395222a0711ea9feebb3f478757a3d3bb7e7463f8964d5c412ce` | Hill anisotropy, five section points; the supplied punching step is shortened to 0.004 and its comment specifies how to enable the full history |

Do not compare the shortened supplied deck directly against full-stroke
springback data. Keep the downloaded original unchanged and record any
full-stroke or J2 adaptation separately.

#### First recovery acceptance gates

- R1: a full trial outside a declared geometry domain retries a smaller alpha;
  an untyped error, unsupported rim/edge or inconsistent identity never retries.
- R2: a true radial singular projection exercises the geometry-to-Procedure
  path; the safe trial matches its independently evaluated reference.
- R3: second-pair failure preserves both friction histories, material accepted
  state and loading pose; subsequent solve/restart matches a clean reference.
- R4: exhausted backtracking uses the existing fixed/automatic increment policy,
  preserves the last accepted station and records failed alphas and cause.
- R5: invalid initial/accepted geometry fails explicitly; repeated successful
  trials still reuse the accepted residual rather than evaluating it twice.

MPI admission and shell formulas remain separate gates; no serial guard is
removed merely because these recovery tests pass.

**Implementation checkpoint, 2026-12-02:** typed radial-domain rejection now
uses the existing backtracking/increment controls; ordinary unsupported errors
remain errors. Tests cover a real spherical singularity, injected failures,
fixed/automatic exhaustion, continuation on the same accepted load partition,
and a second friction pair failing before checkpoint/restart. Rejected-trial
diagnostics survive physical rollback. Successful accepted residual reuse is
still checked.
Embedded 2D-in-3D J2 requests now identify the missing shell equilibrium,
section integration and offsets at both capability inspection and construction;
they do not silently become a membrane or a solid model.

MPI groundwork now has separate executable discriminators:

- `tests/contact_rows_mpi_driver.py`: shared rows, explicit local/global
  identities, constrained rows, duplicate accumulation, empty contact ranks,
  ghost residual accumulation and collective invalid-input rejection.
- `tests/contact_plane_operator_mpi_driver.py`: real owned DOLFINx face
  integration; unit-area penetration 0.01 and penalty 500 give residual
  resultant 5, potential 0.025 and rigid-translation tangent action 500,
  checked at relative/absolute tolerance `1e-12` on 1/2/4 ranks.
- `tests/test_finite_strain_j2_contact_mpi_boundary.py`: unsupported complete
  MPI compositions remain rejected at capability inspection, including
  multiple rigid pairs. Operator success does not enable the full solver.

An empty-rank differential rejection was found by the four-rank operator
test and corrected to a zero contribution. Next MPI gates are coordinated
trial-domain failures, accepted state/work reductions, and serial/2/4-rank
full-path/restart equivalence. No distributed friction, shell or production
MPI J2/contact capability is claimed at this checkpoint.

**Subsequent installed/recovery and fixed-plane MPI checkpoint, 2026-12-02:**
the 0.5.2 recovery wheel passed 119 tests outside the checkout, with repository
conftest disabled and its import origin verified in the isolated installation.
The wheel digest is retained in
`evidence/contact/2026-12-02-recovery-installed.json`; no user environment was replaced.

The next bounded MPI route now uses the ordinary `model.step` for one fixed,
frictionless analytical plane, scalar penalty, CG1 tetrahedral solids and Gauss
reference-face integration. Shared-node residuals, constrained-row lifting,
global tangent insertion, reaction/energy reductions and collective trial
failure handling belong to the software, not the case.
`tests/finite_j2_fixed_plane_mpi_driver.py` checks serial/2/4-rank displacement,
plastic state, reactions and energy histories; tilted contact; overlapping
prescribed/contact rows; empty contact ranks; temporary/permanent/exhausted
failures; same-partition restart and standard result output. Relative/absolute
comparison tolerances are `1e-8`/`1e-10`; force balance uses `1e-8` absolute.
An independent uniform elastic check uses `P = E log(F)/F` at Poisson ratio
zero and `P + k max(F - 1 - gap, 0) = traction`; the solved extension is
`0.008403229204928472` for E=1000, k=500, gap=0.005 and traction=10.
The installed-wheel serial/2/4-rank evidence, digest and reproduction commands
are recorded in `evidence/contact/2026-12-02-fixed-plane-mpi.json`.

Moving tools, friction, multiple pairs, affine MPC and other element/contact
integration combinations retain their existing MPI rejection. Checkpoints
bind the contact partition; cross-partition contact restart and raw contact
point export remain separate gates. This closes a bounded 0.5.3 implementation
slice of M2, not distributed shell forming or an MPI speedup claim. No release is
published by this work.

Full PR #208 regression then exposed an AL inner-trial/accepted-checkpoint
boundary mismatch and a derived-provider fallback ordering error. Both are
corrected without relaxing checkpoint admission. The expanded local gate covers
260 contact tests plus the 2/4-rank driver; details and the original failed CI
are retained in `evidence/contact/2026-12-02-pr208-ci-recovery.json`.
Replacement full CI remains the merge gate; local numerical evidence does not
substitute for that gate.

The replacement run [46902648411](https://github.com/haoming-luo/agentfem/actions/runs/46902648411)
passed for `21cb8d88`: full FEniCSx/MPI and macOS installed acceptance included.
Elapsed workflow time was 52m33s (FEniCSx 45m40s; macOS 6m33s).
The preceding failed run and one corrective rerun are retained; no intermediate
beam/plate experiments restarted that frozen PR. No merge or release occurred.

**0.5.3 shell handoff (PR #209).** The installed strip example now covers
loading, saving at peak load, unloading after restart and viewing all five
layers. The double-sided strip test checks changing contact area, support
force and moment, tool work, and residual tip displacement in the same
plastic solve. See the [benchmark evidence](https://github.com/haoming-luo/agentfem/blob/dda7f7e3/evidence/contact/2026-12-03-bm3-foundation.md)
for mesh and MPI comparisons. These checks do not yet validate a measured
forming profile. The next forming gate is to match one public experiment's
tool geometry, holder force, material law and unloaded measurement locations
before comparing its shape.

The regional thermoelastic path now also has a fixed-end series-bar check.
At 400 K the two materials expand differently: the free interface moves
−0.000625 length units, while both sides carry the same axial stress
(−3375 in the input stress units). The public material/step workflow
matches the analytical displacement and stress on one, two and four ranks.
This verifies prescribed temperature and elastic force transfer, not a
multi-material plastic shell or a two-way heat solve.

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
