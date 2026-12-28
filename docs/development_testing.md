# Development and verification strategy

When recording a numerical benchmark, link the original source (edition,
case/table or input file), the runnable AgentFEM case at a fixed revision,
and the result with its quantity, units and tolerance. Say whether the
comparison was actually run, independently calculated, or is still planned.
For an external data file used as input, record its source and checksum;
link to the publisher when redistribution is not permitted.

AgentFEM uses layered verification. The goal is fast feedback during an edit
and broad evidence before shared code or a release changes—not blindly running
the most expensive command after every keystroke.

## Validation layers

### Native operator coverage

Start with the existing mathematical operator. A new value of density or
viscosity can use the same live scalar coefficient. The vector mass, damping
and inertial patches illustrate three API calls sharing one kernel. Preserve
coefficient order, integration measure, basis, quadrature and sampling points.

1. For a new combination of existing operators, add a small independent test
   through the public API. For a new integral, yield it from the corresponding
   factory in `validation/portability/build_forms.py`. Use a private name for
   helpers. An expression is paired with its evaluation points.
2. For a new physics family, declare its supported cells and orders once in
   `backends/_compiled_forms.py` under `CATALOG` and provide
   `<physics>_forms(domain, degree)` in the builder. Discovery checks both
   directions. Every declared cell must yield a kernel. Add a geometry
   constructor only if the standard reference mesh is insufficient.
3. In the development environment run
   `python -m pytest -q tests/test_native_operator_contract.py`. The test
   compares independent native requests with the generated keys, checks usage
   of public `agentfem.forms.*_form` functions and verifies PETSc responses.
   Add a physical reference for new observables. A check can only observe
   paths exercised by its controls.
4. The change classifier flags new direct DOLFINx/FFCx calls, changed
   arguments and removed JIT exemptions. It follows imports and simple
   aliases such as `assemble = fem.form`. Exercise dynamic dispatch in the
   installed tests with JIT disabled. Route portable operations through
   the shared binding. A deliberately guarded JIT path requires an inline
   `# jit-only: reason` and a test of the alternative or explicit refusal.

Run `python validation/portability/build_forms.py DEST --cache CACHE`
against the matching installed package. Use a fresh destination and a
trusted local FFCx cache for the same toolchain. Start a fresh cache after
compiler or ABI changes. The build reports unique kernels, per-scope
references, elapsed seconds and total pack bytes. Keep hosted release
builds isolated from developer caches.

On a compiler host, install the candidate wheel and its matching local pack
in a disposable environment. Run
`python -E -s validation/portability/verify_catalog.py --cache JIT_CONTROL_CACHE`
after changing grouping or kernel bindings. The check assembles every unique
operator twice with distinct, deterministic coefficients. It blocks JIT on
the installed path and compares with individual DOLFINx compilations of the
same serial definitions. Two zero responses require a symbolically empty
integral after differentiation. Keep the analytic patches and full project
comparisons as independent physics checks. End users need no compiler.

Measure an installed pack with
`python -I tools/benchmark_form_pack.py doctor`. Use `inventory` for hash-only
inspection and `bind` for an exhaustive lookup sweep. Each invocation runs
one operation twice in a fresh interpreter and records the runtime and
manifest digest. The timer excludes interpreter and dependency imports.
The first pass in a new process may still benefit from OS file caches.
Keep first use of a fresh installation separate. Alternate baseline and
candidate on the same host for at least five pairs, then compare medians.
Use the existing installed CLI timings for the end-to-end check.

The compiler groups up to eight distinct integrals or eight expressions
per module. Use `--batch-size 1` on the builder for a single-export control.
Both layouts use the existing installation directory. The current runtime
reads either layout. Ship the wheel and pack together. An older runtime
cannot read multi-export modules. The builder, installed reader and offline
comparison share the checks in `backends/_form_pack.py`. A checksum covers
both export assignments and physical group membership. Single-export
0.5.6 packs remain readable. Rebuild experimental grouped packs made before
this checksum change. Package provenance comes from the trusted channel.

Use `doctor --compare PATH_TO_TRUSTED_FORMS_V1` on the benchmark tool to
alternate five fresh-process pairs using one installed reader. This executes
the supplied native code. The manual Windows Conda workflow also accepts
a trusted same-repository native channel artifact pinned by ID and SHA256.
The optional full inventory runs once on the conda-forge candidate. Neither
option changes ordinary installation or PR runtime.

For grouped builds, keep the physical key independent of its library. The
[DOLFINx 0.11 adapter](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/_modules/dolfinx/jit.html)
passes one form at a time to [FFCx 0.11](https://github.com/FEniCS/ffcx/blob/v0.11.0/ffcx/codegeneration/jit.py),
which can compile a list. Compare identical form sets with identical options.
Verify each key against its generated symbol and reload in a separate process
before numerical comparison. Reject missing, duplicate and swapped exports.
Evaluate expressions separately because sampling points affect their keys.

The installed Linux and macOS wheels run the same analytical controls as
the native Windows candidate. Windows forbids JIT during the sweep. The
release audit compares the three reports before certification. Check an
individual pair with
`python validation/portability/verify_stiffness.py --compare linux.txt stiffness.json`.
The release check requires all 66 baseline measurements on each platform.
The offline comparison API also reads matching historical 30-item reports.
The acceptance limit is `1e-12 + 1e-11 * abs(reference)`. Custom user UFL
outside the supported catalog still needs a JIT-capable runtime.

### When two builds disagree

Pair mesh nodes and quadrature sites by physical location. The installed
comparison requires a one-to-one match within the coordinate tolerance,
compares the original coordinates and checks connectivity exactly after
renumbering. It rejects missing or ambiguous sites. Sorting two sets of
rounded coordinates independently can swap whole columns of a curved mesh
when one coordinate falls on a rounding boundary. If meshes really differ,
use the [same-mesh control](reference/portable_workflow_056.md#repeat-the-comparison).

Compare the **same accepted state** first. Match inputs, units, mesh, step
schedule and extraction points. Check continuous versus resumed runs in one
installation before comparing installations. Keep the first failing state,
absolute error and original tolerance; a small relative error is diagnostic,
not a new pass criterion.

For a form compiled at run time, record the wheel hash, FEniCSx versions,
actual C compiler and flags, target and whether the cache was reused. A
matching form name or C source hash does not guarantee matching instructions.
Use separate empty caches and change one factor at a time. With
`--local-runtime` the cache belongs to the project, so changing the outer
`XDG_CACHE_HOME` alone is not an independent build. Never require another
user's binary cache to reproduce a benchmark.

For example, in the 70 mm draw test the section tangent exceeded its
absolute comparison limit at the 2 mm checkpoint across two builds. Testing
the two sheet–tool coupling vectors isolated the compiler dependency. Check both
directions: a tool displacement changes sheet forces, and sheet motion
changes tool reaction. With friction one is not necessarily the transpose of
the other. Confirm the diagnosis with a clean build and the original
force, work, thickness history and unloaded profile checks.

### Process exit is part of acceptance

A printed `passed`, completed result manifest or ready message is not proof
that Python exited. MPI/PETSc finalization can still hang and consume a CPU.
Always collect the process return code. Use an external timeout and terminate
only that test's process group on expiry; do not launch another copy while a
previous worker remains. Preserve completed simulation artifacts and classify
the lifecycle failure separately from their numerical evidence.

The installed `agentfem doctor` command runs its numerical inventory in a
bounded child and publishes readiness only after exit. Timeout is a failure,
not permission to disable MPI finalization or call `os._exit(0)`. For long
projects the existing `agentfem run --supervise --timeout SECONDS` provides an
explicit whole-process budget, including finalization; choose the budget for
the workload rather than imposing a short universal simulation timeout.

On the affected macOS MPICH 5.0.1 environment, MPI-only imports reproduced a
finalization hang and process-local `FI_PROVIDER=tcp` resolved it in serial and
two-rank checks. Diagnose before adopting this environment-specific workaround.
Do not force TCP on other machines or overwrite a user's transport selection.
See the [MPICH discussion](https://lists.mpich.org/pipermail/discuss/2021-November/006280.html)
for why finalize hangs may involve either incomplete communication or the
underlying provider; it does not establish the cause on every host.

Runtime evidence collection must not initialize numerical libraries on the
publishing rank alone. In the 2026-11-29 data-only MPI archive check, importing
PETSc during rank-zero provenance capture conflicted with the other rank's
publication broadcast. Provenance now inspects loaded modules; explicit
`doctor` checks still probe readiness. Keep both a fresh-process data-only
test and a two-rank publication test: a serial test process that already
imported PETSc can hide this lifecycle defect. See the
[acceptance report](internal/high_temperature_batch1_20261129.md#data-only-mpi-publication-defect-found-during-closure).

### Two-way thermoelastic prototype (2026-10-08)

The bounded experiment and its zero-field fixes passed 174 related serial
tests, with one rank-divergence test intentionally skipped in serial. The
prototype and prepared-linear modules passed 14 tests per rank with two MPICH
processes. Related coverage includes projection, zero thermal expansion,
prepared boundary reuse, first/second-order lifecycle, architecture and docs;
this is not a full-release regression.

```bash
python -m pytest -q tests/test_thermoelastic_coupling_prototype.py tests/test_prepared_linear_problem.py tests/test_thermoelastic_semantics.py
agentfem mpi-run -n 2 --timeout 120 -- python -m pytest -q tests/test_thermoelastic_coupling_prototype.py tests/test_prepared_linear_problem.py
PYTHONPATH=src python tools/benchmark_thermoelastic_coupling.py --nonuniform --output outputs/coupling-prototype.json
```

The CLI result retains input fingerprints, tolerances, residuals, reference
errors and assembly counts without automatically promoting trust. See
[coupling design](coupling_design.md) for the identities and remaining gates.

### Sequential thermal--mechanical sprint (2026-10-08)

Focused acceptance: 71 serial tests across field transfer, public recovery
example, engineering workflows, State, thermoelastic semantics and documentation.
The field-transfer and example modules additionally pass 20 tests per rank on
two MPICH processes. A separate public-example run saved heat on one rank and
restored on two ranks, reporting zero thermal solves during structural recovery.
These are bounded workflow checks, not a full release acceptance.

```bash
python -m pytest -q tests/test_sequential_field_transfer.py tests/test_sequential_workflow_example.py tests/test_engineering_workflows.py tests/test_state_contract.py tests/test_thermoelastic_semantics.py tests/test_documentation.py
agentfem mpi-run -n 2 --timeout 180 -- python -m pytest -q tests/test_sequential_field_transfer.py tests/test_sequential_workflow_example.py
```

Use a new directory for the first command below, then reuse it only with the
explicit recovery flag:

```bash
python examples/thermal_stress_wall_2d.py --smoke --output outputs/wall-recovery
agentfem mpi-run -n 2 --timeout 180 -- python examples/thermal_stress_wall_2d.py --smoke --resume-heat --output outputs/wall-recovery
```

The layered testing policy remains:

| Moment | Required evidence | Typical command |
| --- | --- | --- |
| Inner development loop | Direct unit/interface tests for the changed owner | `python -m pytest -q tests/test_extensions.py` |
| Before committing | Related workflow tests, critical static analysis, misuse tests, and generated-asset checks | `ruff check . --no-cache`; `python build_knowledge.py --check --check-imports`; `python build_docs.py --check` |
| Before pushing a coherent code change | Related suites; complete serial for cross-cutting numerical changes | `python -m pytest -q` when the change can cross ownership boundaries |
| MPI-sensitive change | Relevant two-rank modules using the verified launcher and a bounded test budget | `agentfem mpi-run -n 2 --timeout 600 -- python -m pytest ...` |
| Test-only or orchestration pull request and `main` | Changed test modules, a built-wheel solve, and serial/two-rank smoke | GitHub Actions `targeted` tier |
| Core numerical pull request and `main` | Wheel installation, owner-selected serial/MPI suites, affected portable-restart drivers, smoke tests, and documentation | GitHub Actions `core` tier |
| Documentation-only pull request and `main` | Strict generated-document and site build; no FEniCSx or PyTorch environment rebuild | GitHub Actions `docs` tier |
| Release candidate/tag | All preceding checks plus distribution inspection and installed-wheel release smoke | `python release_gate.py --dist dist --smoke` |

An extension promotion additionally requires two independently built wheels.
`extension_gate.py` installs them into an isolated prefix, executes a declared
project outside the checkout, verifies the sealed result, and proves that the
installed core tree was unchanged. Simulated entry-point tests do not replace
this evidence.

The 0.4 foundation certificate is an aggregation step, not another expensive
test matrix. On the release tier, `foundation_gate.py` validates the installed
smoke and external-provider artifacts after the serial and representative MPI
stages have passed, then binds those stages to the clean source commit and
candidate wheel digest. Omitting any required stage, changing the wheel, or
mixing extension evidence from another commit fails closed. The resulting
record is consumed with `promotion_gate.py --target 0.4-foundation`.

## Integrating changes from several solver families

Preserve the reviewed merge tree as a numerical control. Check each source
tip with `git merge-base --is-ancestor` and record the tree before changing
metadata or refactoring. Keep user-facing method signatures, provider priority,
checkpoint keys and output order stable during that pass.

| Shared concern | Owner | Invariant to test |
| --- | --- | --- |
| Model descriptions and field targets | `_model_support` | Inspection prefers a summary. Saved records prefer the full payload. |
| Explicit Hex8 selection | `_step_hex_providers` | Discovery and dispatch consume identical option contracts. The response material precedes the general finite-strain route. |
| Displacement amplitude | `mechanics/_prescribed_loading` | A retry scales the original target. Temperature and time updates stay with the procedure. |
| Constitutive sampling | `constitutive/quadrature` | Compiled and one-off strain agree on local and ghost cells. Each material owns its own history law. |
| Second-order state | `_transient_problems` | Preserve displacement, velocity and acceleration on restart. Explicit stepping invalidates the cached residual. |
| Field metadata and viewer sessions | `results/_field_metadata`, `_viewer_state` | Preserve field association and independent mutable controls for every viewer. |

Run `tests/test_shared_solver_contracts.py` serially and on multiple ranks.
Compare installed API snapshots with `tools/audit_public_surface.py`. For
forming, compare all saved coordinates, field names, shapes and values,
then check the unloaded profile and the common interval after restart.
Record the mesh, material assumptions and measurement definition separately
from regression parity. Matching a previous build cannot validate a material law.

## Transient lifecycle maintenance

The post-0.4 maintenance slice uses these focused checks in `fenicsx-env`:

```bash
python -m pytest -q tests/test_operator_lifecycle_ledger.py \
  tests/test_first_order_operator_lifecycle.py tests/test_implicit_dynamics_lifecycle.py \
  tests/test_transient_restart.py tests/test_sprint_transient_rollback.py tests/test_time_inputs.py
agentfem mpi-run -n 2 --timeout 600 -- python -m pytest -q \
  tests/test_operator_lifecycle_ledger.py tests/test_first_order_operator_lifecycle.py \
  tests/test_implicit_dynamics_lifecycle.py -k 'collective or live_transferred'
PYTHONPATH=src python tools/benchmark_operator_identity.py
```

The measurement compares the former Python-int tuple snapshot with an exact
array-byte snapshot, including equality comparison. It does not measure a
complete solve or promise an end-to-end speedup. On the development macOS ARM64
host (Python 3.11.15, NumPy 2.4.6), seven repeats of 100 checks at 100,000
boundary indices measured approximately 3.79 ms versus 0.012 ms per check;
single-snapshot peak Python allocation was 4.12 MB versus 0.40 MB. Reproduce
locally rather than enforcing wall-clock thresholds in CI. Both paths remain
linear in the number of boundary indices; this is not a constant-time cache.

The original 0.4.0 code was independently replayed for a four-increment heat
and dynamics run, releasing the prepared system after increment two. It
reported one matrix and two solves instead of the actual two matrices and
four solves. The shared ledger retains totals across prepared generations.
Checkpoint restoration starts a new execution-cost ledger, not fabricated
timings from the previous process. Integration equations and accepted-state
history remain owned by their existing Procedures.

Live-input tests additionally compare both RHS-only updates and operator
updates with the independent implicit-Euler recurrence for a spatially uniform
linear first-order problem. They check the computed field and assembly counts
in serial and MPI, not only the declared capability metadata. This protects a
coupling prerequisite; it is not a validation of a complete coupled solver.

## Source and installed-wheel evidence are separate

The repository uses the standard `src/agentfem/` package layout. Pytest is
configured with `pythonpath = ["src"]`, so `python -m pytest` exercises the
current checkout rather than an older `agentfem` already present in the
environment. The release gate follows the opposite rule: it installs
the candidate wheel into an isolated target, rejects a source-checkout import,
compares every packaged runtime file with the candidate source, and then runs
the flagship workflows and installed project templates. A release therefore
needs both source evidence and installed-artifact evidence.

Repository identity/promotion tests can intentionally reject an installed
wheel because their subject is the current checkout. Do not remove those
guards to make an installed run green. Record the installed invocation's
actual outcome, identify the context-bound tests, and run them separately in
the source context they require. Conversely, a source-only pass cannot replace
an installed package's import, native-extension and first-solve evidence.

Build a release candidate from a clean packaging workspace. Setuptools may
reuse files under an old local `build/` directory even after those files have
left the source tree. CI starts from a fresh checkout; a local maintainer should
remove or archive stale `build/` and `dist/` directories before `python -m
build`. The release gate's source-to-wheel digest comparison is the final guard:
an extra or stale runtime file is a release failure, even when the version
number is correct.

Targeted tests answer “did this edit break its owner?” Full tests answer “did
this apparently local edit violate another public contract?” Both are needed.

For an explicit source-tree check, keep the repository root as the working
directory and prepend its `src` directory:

```bash
PYTHONPATH="$(pwd)/src" python -c \
  'import agentfem; print(agentfem.__file__)'
PYTHONPATH="$(pwd)/src" python -m pytest -q
```

The printed path must point to the current checkout. Release CI instead builds
and force-installs the candidate wheel before testing, intentionally verifying
the artifact users receive.

Source evidence records two deliberately different hashes. The
`package_tree_sha256` binds every packaged byte and remains the exact audit
identity. The `scientific_runtime_sha256` excludes only
`knowledge/benchmarks/**`, whose records describe promotion state rather than
execute a numerical model. Promotion comparisons use the scientific runtime
identity while retaining every exact package identity. Consequently, changing
a solver, material, operator, knowledge card, schema, or any other packaged
resource invalidates the evidence; changing an archived benchmark declaration
from experimental to accepted does not create a circular demand to rerun the
calculation that justified that declaration.

`promotion_gate.py` is a source-checkout audit and therefore inserts the local
`src/` directory itself. It also rejects an AgentFEM import from outside that
checkout. This prevents an installed older wheel from being paired with the
current Git commit in a promotion report. Installed-wheel acceptance remains a
separate G5 record rather than being inferred by the source audit.

Direct MPI driver scripts do not pass through pytest's `pythonpath` setting.
When they are used against an uninstalled checkout, prefix both serial and MPI
commands with the checkout parent explicitly, for example:

```bash
PYTHONPATH="$(pwd)/src" agentfem mpi-run -n 2 --timeout 600 -- \
  python tests/portable_inelastic_step_driver.py write /tmp/agentfem-step
```

The timeout is a test-lifecycle guard, not a solver convergence parameter.  If
an MPI rank diverges before a collective while another rank waits inside it,
the launcher and every child rank are terminated as one process group and the
CLI reports `AFM-MPI-TIMEOUT`.  Do not remove the guard merely to make a stuck
test appear busy; first identify the mismatched rank path.  Long production
simulations remain unlimited unless the caller explicitly supplies a timeout.

Release CI deliberately omits this prefix after force-installing the candidate
wheel; those same drivers then provide installed-artifact evidence.

## Change-aware CI tiers

Cross-module coupling is high—changes to `Model`, providers, output, mesh
identity, or checkpointing can affect many workflows. Known core owners select
their serial suites, two-rank suites, and any executable cross-rank restart
drivers explicitly. An unmapped core owner escalates to the complete release
gate instead of inventing a partial test set. Test corrections and product
orchestration changes run the affected test files against a freshly built
wheel, followed by serial and two-rank solver smoke tests. Documentation
changes build the strict site without creating a FEniCSx environment. PyTorch
is installed only for learning changes or a release gate.

The always-running classifier reports one explicit tier:

| Tier | Automatic scope | Evidence |
| --- | --- | --- |
| `docs` | Documentation and generated site inputs only | Generated entrypoints and strict site build |
| `targeted` | Tests, examples, integrations, CI, CLI, campaign, dataset, or surrogate orchestration | Built wheel, affected tests, serial and two-rank smoke |
| `core` | Mapped FEM formulation, operator, constitutive, state, result, solver, or MPI owners | Owner-selected serial/MPI suites, portable drivers, and installed-wheel smoke |
| `release` | Release identity/runtime inputs or explicit dispatch | Core gate plus release smoke, promotion audit, and retained artifacts |

Unknown repository paths fail safe to `core`; unknown `src/agentfem` owners
escalate to `release`. A manual dispatch selects the requested minimum tier and
defaults to `release`. New commits cancel superseded development runs;
immutable tag and release evidence is never replaced this way.

Developers should still begin with the smallest relevant tests. Re-running the
entire environment and MPI matrix after every one-line edit wastes time and
delays diagnosis. Related edits should be collected into one reviewable commit
and pushed after local evidence is green; a remote quota or infrastructure
failure is recorded once rather than retried until green.

## CI resource policy

The unit of remote validation is a reviewable change, not a parameter trial.
Keep hypothesis sweeps, intermediate fixes and their targeted tests local.
Push after the batch is ready for review; do not create one PR per failed fit.
After a push, inspect the existing run rather than dispatching a duplicate.
Main-branch integration checks remain useful because the merged tree can differ
from the tested PR tree; do not suppress them by assuming equal version labels.

Known scalar P92 control tools select their bounded control/model tests and
transitive consumers through `ci_validation_scope.py`. Adding a new owner must
include its test mapping; unknown tools retain the broader default. Core FEM,
state transactions, restart and MPI changes are not scalar research changes.
No change to CI scope changes the experimental error limits, data split,
parameter freeze or independent-validation requirements.

Use the latest commit and applicable job conclusions for merging. Do not use
`[skip ci]` as a cost-control shortcut: GitHub documents that skipped workflows
can leave required checks pending. See
[GitHub's skip-workflow guidance](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs).
Record selected tier, affected tests and exceptional full-run reason in the PR;
measure job duration before claiming compute savings.

Validation depth follows the evidence claim, not the number of edited files:

1. use targeted local tests while developing;
2. push coherent changes rather than each intermediate edit;
3. choose the remote tier from scientific impact, with unknown changes failing
   safe to the core gate;
4. reserve hosted platform matrices, installers, and expensive scientific
   benchmarks for tags, explicit dispatch, or scheduled evidence;
5. let a newer development commit cancel an obsolete run;
6. reuse evidence only when it remains bound to the exact code and artifact
   digest that produced it.

[Standard hosted runners are free for public repositories and metered for
private repositories](https://docs.github.com/en/billing/concepts/product-billing/github-actions),
but queue time, compute, storage, and reviewer attention are still finite
engineering resources. Cost control must not weaken a release claim; equally,
repeated computation that proves no new claim is not verification.

## Release efficiency: validate once, promote the verified bytes

### Small release, necessary acceptance

A **candidate** is simply the version being checked before publication. It is
not an additional installer for users. Keep ordinary releases to the versioned
source, release notes and Python distributions used by the existing installation
routes. Users keep their normal install/upgrade commands; Windows keeps the WSL
route.

Cross-platform acceptance does not require a catalogue of public installers.
The macOS wheel built in CI is an installed-use test artifact, not a requirement
to attach another installer to every GitHub Release. Keep existing runtime
installer previews manual and separate; do not add Windows EXE/MSI, macOS PKG/DMG
or bundled Linux environments to the ordinary release workflow. Scientific
evidence stays archived and linked, rather than becoming another user download.

The 0.5.1 closure exposed three inexpensive faults late in expensive runs:
missing result-reader dependencies, a post-tag checkout retaining the release
version, and recovery evidence identifying the dispatch branch instead of
the checked-out release tag. Treat these as pipeline defects, not a reason
to relax numerical acceptance.

### Implemented first slice

- Run packaging/version and CI-contract tests before numerical regression.
  Publication also imports the required reader/UI modules before solving.
- Enforce identical reader dependency ranges in main CI and publication with
  an executable contract. They remain optional application dependencies.
- Start Linux and macOS verification from the same immutable source build in
  parallel. Aggregate their candidate-bound reports in a separate audit job.
  Attestation and upload require that audit plus the learning and Chaboche gates.
- Retain macOS acceptance independently of the audit. A failed audit can be
  retried without rebuilding both platforms when its implementation is unchanged.

This shortens the dependency chain; it does not reduce the test obligations or
claim a measured end-to-end speedup before a hosted candidate rehearsal.
The additional audit environment has a cost: measure runner minutes as well
as elapsed time, including queue and environment setup time.

### Parallel validation after 0.5.4

The [0.5.4 main run](https://github.com/haoming-luo/agentfem/actions/runs/49804252951)
spent 86 minutes on Linux before macOS could start. The serial groups took
45m15s and 27m05s. The [first split](https://github.com/haoming-luo/agentfem/actions/runs/49953736719)
finished in 47m43s. The two Linux jobs still differed by almost 19 minutes.

For the **Test** release tier, one candidate job schedules whole files on
five Linux runners. Assign the longest estimated file to the least loaded
runner and repeat. Reserve 510 seconds on the solver runner for its other
checks, including MPI and restart. Each process retains pytest collection
order. All five use the same Linux wheel. macOS can start immediately
after the candidate checks.

The initial estimates in `tools/ci_serial_seconds.json` are median file
times of at least three seconds, derived from pytest progress timestamps in
runs 49728433021, 49784237951, 49804252951 and 49953736719. Unlisted files
start at 0.5 seconds. After an accepted non-PR audit, the timing cache stores
the mean of each previous estimate and the latest setup, call and teardown
total. No executable or pass result is cached. An empty or malformed timing
file falls back to the reviewed seed. To inspect a run, download the
`serial-coverage-*` artifacts into one directory and the tested distributions
into `dist/` at the same revision. Run `python -m tools.ci_serial audit DIR`.

- `tools/ci_serial.py` records default discovery, terminal outcomes and skips.
  The audit requires disjoint groups covering the complete node list, the same
  source commit, source archive and Linux wheel. Only then may it record
  `complete_serial`. The protected `fenicsx` status waits for this audit.
- Focused core changes keep one numerical environment. Documentation and
  targeted changes do not request the full candidate build.
- Only **Publish to PyPI** handles version tags. Build one source archive.
  Exercise both the portable Linux wheel and a separate GMP-enabled Linux
  build. One macOS ARM job verifies GMP/Q1, installed workflows and MPI.
  The platform-specific builds never enter the PyPI upload. Recovery uses
  the original build's tagged revision and distribution checksums.

The [0.6.2 release](https://github.com/haoming-luo/agentfem/actions/runs/52218806790)
collected 10,984 serial outcomes. Replaying the original scheduling estimates
and summing recorded file times for each new group gives about 16 minutes
for the slowest group, down from 28 minutes with three groups. This estimate
includes a 510-second solver allowance. It excludes queueing, setup, the
separate refinement job and platform checks. The extra workers trade two
more Linux environments for shorter elapsed time.

### Release validation after 0.5.6

The [0.5.6 publication](https://github.com/haoming-luo/agentfem/actions/runs/50720520616)
took 65m36s. Sequential pytest took 48m08s and the additional Test 5H
refinement took 9m38s. The [main run](https://github.com/haoming-luo/agentfem/actions/runs/50717043882)
already verified three concurrent groups. Publication now shares that scheduler.

- The build job records the schedule once. The four general workers and the
  solver/MPI worker run disjoint file sets. The first worker independently
  collects the default suite. Test 5H also runs its opt-in three-level sweep
  on a separate worker. A skip in the default suite cannot replace this run.
- The publication audit checks all five manifests against discovery before
  recording complete serial coverage. A failed worker or missing evidence
  blocks the audit, attestation and upload. Retry failed jobs against the
  same candidate. Never mix manifests from separate runs.
- The Windows workflow downloads the release source archive and checks its
  digest before building one native package. Four independent installations
  share the package across both sources and ordinary and clean hosts.
  The release gate checks this candidate. Public index propagation and
  interactive Windows 11 desktop testing are separate checks.
- Measure elapsed time and total runner minutes separately. Include queue
  delays, environment setup and retries. The 35-minute target applies to
  elapsed time. A rehearsal excludes signing and publishing.

#### First hosted rehearsal

The [read-only run](https://github.com/haoming-luo/agentfem/actions/runs/50730781223)
exercised the validation jobs from `246f5dbb` with a branch checkout and
a development candidate. The rehearsal trigger exists only on the test
branch. It did not sign, publish, or create a tag.

| Comparable scope | 0.5.6 | Rehearsal |
| --- | ---: | ---: |
| First build start through final audit | 64m20s | 29m07s |
| Serial pytest passes | 9,079 | 9,081 |
| Skips including collection | 594 | 594 |
| Summed job time excluding Windows | 74m32s | 100m40s |
| Windows build and four installation jobs | 30m21s (separate PR) | 31m20s (integrated) |

The [coverage audit](https://github.com/haoming-luo/agentfem/actions/runs/50730781223/job/156554557506)
matched 9,673 distinct test IDs, including 592 runtime skips. Two additional
collection skips were checked separately. The new checks cover the release
dependency graph and the Windows source handoff. The opt-in Test 5H run
passed all three selected tests.

Wall time fell 54.7% in this comparison. Summed job time increased from
104m53s including the [separate Windows check](https://github.com/haoming-luo/agentfem/actions/runs/50712056613)
to 132m00s. These are raw runner times, without billing multipliers. Runner
speed varies. Keep tracking both values on tagged runs before adding workers.

### Recovery rules

When both distribution workflows run, the Unix Conda checks use one hosted
ARM64 machine for packaging and both installation channels. The wheel gate
keeps its own machine. This cuts ARM64 allocations from four to two. The
Conda job downloads the uploaded channel again. Each verification process
uses a separate temporary home, package cache, manager root and prefixes.
The mirror still runs after a conda-forge test failure. Each channel retains
its own evidence and either failure blocks the numerical comparison.

For an open PR in this repository, wait for the Test or Native Unix Conda workflow to finish.
Inspect the run against the full PR head, then use `--apply` for an
authorized retry of the unassigned Mac and the blocked audit and status jobs.

```bash
python tools/retry_release_runner.py RUN_ID EXPECTED_FULL_COMMIT --pr PR_NUMBER
```

This mode requires all four serial workers, the native Linux distribution and
the solver/MPI job to have passed. A skipped platform audit and a failed
`fenicsx` status guard are expected when the Mac never starts. An executed
audit, moved head, manual cancellation or test failure prevents a retry.
For Native Unix Conda, require the Linux package job to pass and parity to
remain skipped. PR mode has no release or publication step.

For tagged releases, inspect a completed run from the maintainer checkout:

```bash
python tools/retry_release_runner.py RUN_ID EXPECTED_FULL_COMMIT
```

The default is read-only. Add `--apply` only to resume an authorized release.
It retries a single unassigned macOS job and its dependants, including upload
if all gates pass. The helper requires a hosted-capacity annotation, zero
executed steps, no other failed jobs, the same tag and commit, and at most
two retries. A user cancellation, test failure or failed upload is ineligible.
See [GitHub job reruns](https://docs.github.com/en/rest/actions/workflow-runs#re-run-a-job-from-a-workflow-run).

For a diagnosed transient runner/network failure with unchanged code, environment
policy and tests, rerun the failed job and its dependants, not the entire run:

```bash
gh run rerun RUN_ID --failed
```

GitHub retains the original event's SHA/ref on rerun and preserves outputs of
unaffected jobs. Therefore this command **does not load a workflow fix from a
new commit**. A changed test, dependency policy, workflow or scientific tolerance
requires new evidence for affected gates. Never retry a numerical discrepancy
until it happens to pass, and never change an immutable tag to repair CI.

### Later improvement: reuse acceptance, not more packaging

Keep the existing build/verify/attest/publish boundary. A future non-publishing
validation mode can let an approved version proceed to upload without rebuilding
or repeating qualification. This is not implemented by the parallelism change.
Before enabling it, bind reports to the exact distribution hashes, source commit,
validation policy, environment and trusted workflow. Reject missing, stale or
mismatched evidence and rehearse interrupted uploads without production PyPI.
Neither a matching version string nor a green run alone is sufficient.

Use dependency caches to reduce setup, never as evidence that tests passed.
Keep minimum permissions: tests do not receive publishing authority; the
publication job alone receives the PyPI OIDC capability.

Targets, not current performance claims: inexpensive faults detected within five
minutes after dependencies are ready; an already accepted candidate published
within ten minutes excluding external queue/outage time; one complete numerical
qualification per unchanged candidate. Report median and tail latency and
runner minutes over multiple releases before promising a publication SLA.

### Sources and their application

- [Continuous Delivery: deployment production line](https://continuousdelivery.com/wp-content/uploads/2011/04/deployment_production_line.pdf):
  build once and promote the same binaries through stages; not a benchmark for
  the duration of a finite-element validation suite.
- [PyPA publication guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/):
  separate building from publishing, carry distributions as artifacts and keep
  trusted-publishing permission in the publication job.
- [GitHub rerun semantics](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs):
  failed-job/dependant recovery, original SHA/ref and preserved successful outputs.
- [SLSA artifact verification](https://slsa.dev/spec/v1.2/verifying-artifacts):
  verify digest, trusted builder, signature and expected provenance parameters.
  Provenance authenticates origin; our independent scientific gates still decide
  whether a simulation capability is verified.

## When the suite grows

Introduce registered pytest markers only when runtime measurements justify
them, for example `unit`, `fem`, `mpi`, `external`, and `release`. Markers must
describe evidence or runtime requirements, not vague importance. The fast gate
must never become a permanently weaker alternative to the complete gate.

A mature schedule is:

1. targeted tests on every edit;
2. fast deterministic gate on every commit;
3. full serial and affected MPI tests for core numerical pull requests;
4. complete platform/MPI/optional-dependency evidence for releases and
   scheduled audits;
5. external-code and large-mesh benchmarks on a scheduled or release gate.

If a check is required by branch protection, prefer a workflow that always
reports a conclusion. GitHub documents that an entire workflow skipped by path
filters can leave a required check pending. Job-level conditions or a small
always-running decision job are safer when selective CI is eventually needed.

## Failure policy

- A failed targeted test blocks the edit immediately.
- A failed full test is not dismissed because unrelated targeted tests pass.
- Flaky numerical tests should be diagnosed, not retried until green.
- Golden regression, external-code comparison, mesh/time convergence, and
  experimental validation remain different evidence classes.
- Optional integrations are tested in isolated jobs so a core developer does
  not need every dependency locally.

This strategy keeps the development loop efficient without weakening the
scientific claims attached to a release.

## Static-analysis adoption

The first Ruff gate deliberately checks correctness-sensitive rules: syntax,
undefined names, invalid control flow, loop-variable capture, and mutable
function-call defaults. It does not reformat the historical repository or
rewrite third-party reference scripts. Broader style rules may be adopted
module by module only when their review cost is justified.

## Object-collective GC reentry

Native stacks from the Linux MPI acceptance identified a self-deadlock in
mpi4py 4.1.2: `PyMPI_Lock` holds its global lock while an allocation triggers
cyclic GC; freeing an old DOLFINx communicator reenters `commlock_free_fn`
and waits on the same non-reentrant lock. The peer waits in `Allgather`.
The upstream locking implementation is in
[commimpl.pxi](https://github.com/mpi4py/mpi4py/blob/4.1.2/src/mpi4py/MPI.src/commimpl.pxi).

Result-performance aggregation uses the private `object_allgather` seam to
defer automatic GC during that call only. It preserves the caller's GC state,
including exceptions, nesting and overlapping calls, and changes neither the
payload nor its reduction. It does not change collection thresholds, explicitly
collect, or disable GC for the simulation session. Keep the real repeated-case
MPI regression and the state-restoration tests when revisiting this workaround;
do not replace it with a longer timeout or a global GC setting.

The same stack was observed on macOS in a single-process mixed shell
and Quad8 run. A fresh mesh communicator can require a lock even with
one rank. The mapped mesh input check and point sampling contract
checks use the same guard. Reproduce the lifetime pattern by running
`test_plastic_shell_assembly.py` and `test_quadratic_quad_bending.py`
in one pytest process. A single successful run does not exclude a race.

The regression coverage includes caught nested failures, overlapping calls
where one fails, unchanged GC thresholds, and collection of deferred cycles
after the call. A real two-rank test starts with different GC policies on each
rank, checks the gathered stage payload and reductions, and verifies that each
rank recovers its own policy. Explicit external `gc.collect()` calls and
concurrent changes to the application's GC policy are outside this guard.

## Temporary PETSc / libyaml environment constraint

The post-merge [main run 45167838529](https://github.com/haoming-luo/agentfem/actions/runs/45167838529)
passed Linux numerical/distributed acceptance but failed while importing DOLFINx
on macOS ARM64: PETSc 3.25.6 requested `libyaml-0.2.dylib`. The newly selected
conda-forge `yaml-0.2.6-h602ebc4_0` archive contains `libyaml-0.1.dylib` instead;
the preceding successful run used yaml 0.2.5. The development/CI environment
temporarily requests `yaml<0.2.6` to retain the compatible dynamic library.
This is not a numerical code change or a reason to skip native execution.
Remove the bound once an upstream package combination restores the expected ABI,
then verify actual DOLFINx/PETSc imports and the installed macOS acceptance gate.
