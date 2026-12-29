# One project across platforms · 0.6.0 plan

**Planning decision · 2026-12-20 · baseline 0.5.5 (`b082215c`).**
Follow the [product roadmap](product_roadmap.md) for order and the
[platform guide](platform_support.md) for today's installation choices.
The Windows work below is not a support claim.

A researcher opens a project on a Windows laptop, changes a support, checks a
small solve and sends the **same files** to a workstation. Back at the laptop,
the researcher opens the returned run, not whichever file was written last.
An agent uses the same commands and evidence. No edition selection, alternate
Python API or always-on service.

## What stays identical

- **Problem:** `case.py`, project metadata, declared input files, units, geometry,
  physical steps, measurements and requested output. No operating-system
  branches, backend imports or mandatory MPI plumbing in standard cases.
  Keep older explicit communicator calls working.
- **Execution:** the chosen machine owns its environment lock, numerical
  libraries, process count and cache. Keep target profiles and credentials
  outside the physics and outside shared projects. Record the actual solver,
  precision, options, versions and ranks in the existing run evidence.
  An explicitly requested algorithm must be honored or rejected.
- **Comparison:** same mesh, order, quadrature, boundary sets, load history
  and sampling for parity. A deliberately finer workstation run is a new
  discretization with a new identity, not proof of backend equivalence.
  Never change physics or precision to make a job fit.
- **Portability:** inputs and results travel. Keep binary caches and environments local.
  Transfer checkpoint payloads only for explicitly verified compatible
  layouts. Retain existing same-route restart guarantees.
  A project outside local solve capabilities can still be inspected, sent
  to a capable target with permission, and viewed locally.

After [setting up a trusted target](reference/project_handoff.md#run-a-project-remotely),
use `agentfem remote run lab beam-01` in the project directory. Keep the same
ID after a disconnect: `agentfem remote status lab beam-01`, then
`agentfem remote fetch lab beam-01`. The same commands select a configured
SSH host or an existing WSL2 distribution. Local checks stay local.

[Joint installed evidence](reference/portable_workflow_056.md) supersedes
the earlier surveys below. The numerical and desktop milestones feed a
single 0.5.6 release decision. The transport and independent-use milestones
feed 0.6.0.

## 0.5.6 · Remove the largest risk first

**Branch evidence:** [Windows and Mac parity](reference/windows_native_feasibility.md)
now covers 30 installed projects and 50 frames per host. The same
[creep](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/creep.py) and
[Maxwell](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/maxwell.py) inputs exercise temperature
transfer, time-dependent material response, heat feedback and failure
recovery, alongside elasticity, heat, nonlinear diffusion and J2. Hosted CI passed;
the clean Windows desktop gate remains open. Treat projects as tests, not a
list of supported filenames. Extend the shared operators and field recovery
by verified combinations of elements, materials, loads and constraints.
On this branch, `doctor --json` lists the installed groups under
`required.precompiled_forms.scopes`. Read `spaces` for study, cell family
and field degree, and `geometry_degree` for the mesh map. The original
singular `scope` remains for compatibility. See [which parts need PETSc](reference/portable_solver_boundaries.md).
A group is not a guarantee for an arbitrary
weak form. A missing combination must keep the project intact, explain
the limitation and allow the same input on a capable target.

Try **Windows 11 x64, standard CPython, one process, real float64**. Start
with a Q1 quadrilateral conducting wall. Its nonzero prescribed temperature
and convective edge expose errors a zero-clamp beam would miss. Reuse
DOLFINx, UFL, Basix and FFCx. Use existing SciPy sparse direct algebra for
small systems. Keep PETSc on established routes. No new assembly kernel.

The [Mac probe](reference/windows_native_feasibility.md) builds **and**
consumes on one machine. The Windows gate must separate those stages: build
on the compiler host and deliver only the matching package to the clean host.
Running the probe unchanged on a developer machine cannot close this gate.

1. Compare two Windows hosts: a developer installation with a compiler as
   control, and a clean standard-user machine or VM without WSL, Visual Studio,
   SDK, build tools, old form cache or pre-existing Python. Build elsewhere.
   On the second host, load packaged forms, vary mesh and conductivity, verify
   every temperature and boundary heat rate. Repeat offline after install.
   Capture imports, compiler invocations, exit status and timings.
2. Bind numbers as runtime constants and rebuild regions on the actual mesh.
   Identify forms by element, geometry, argument and coefficient layout,
   integrals, quadrature, scalar type and compatible binary stack; never by
   case name. Cover output expressions as well as assembly. An unsupported
   form or mismatched binary must not invoke an unexpected compiler.
3. Exercise nested relative XDMF/H5 references on Windows and Linux now.
   Check an existing project with spaces and Chinese characters. Confirm
   a read-only operation does not import a solver or execute the case.
4. Test missing PETSc, missing compiler, an absent form and a mismatched
   binary separately. `doctor`, `capabilities`, runtime-aware `check` and
   `run` must agree about the same request. Identify the missing capability
   in JSON and give one practical next action. Never equate import with solve.

**Decision:** if supported forms load and the analytical check passes, extend
this route. If only the developer host passes, isolate packaging, DLL and JIT
failures separately. Evaluate a supported build-time FFCx binding against the
same test before considering a second assembly library. If that also fails,
record the blocker and review the cost of a narrow alternative such as
[scikit-fem](https://scikit-fem.readthedocs.io/en/latest/). Keep WSL2 available
by choice. Do not ship a second kernel or hide a compiler installation.

## 0.5.7 · From first-use controls to full project checks

Work through the [existing ownership boundaries](ownership_contract.md).
The serial path must also run on a development host with PETSc present so
that comparisons do not conflate OS, compiler and solver changes.
Limit native admission to the proven study, cell, field, boundary and output
combinations. Track each combination
through the [installed inventory](reference/portable_workflow_056.md#integrated-candidate-checks).
Keep unqualified combinations on their established routes. Never substitute
another solver when a project explicitly selects one.

| Owner | First change in the 0.5.5 tree | Regression to prevent |
| --- | --- | --- |
| Capabilities and CLI | Reconcile `backends/fenicsx.py`, `platforms.py` and provider `StepOptionContract` records. Probe actual imports, available packaged forms and JIT separately. | DOLFINx imports, so PETSc is advertised; or JIT is absent, so even packaged forms are rejected. |
| Model and Procedure | Keep the shared `_step_builders_thermal.linear_static` path. Reuse the prepared solve lifecycle in `problems.py` and `solvers.py`. Select the form route **before** a direct `fem.form` call. | Switching only the final sparse solve still triggers JIT. No OS dispatch in Model or Step. |
| Backend | Isolate mandatory PETSc imports in `assembly.py`, `operators/core.py`, `constraints/boundary.py`, problems and solvers. Preserve block ordering, nonzero Dirichlet lifting and singular-system diagnostics. | No dense matrix conversion, dropped constraints, default PETSc dependency or silent retry on another backend. |
| Results | Use the original unconstrained operator and loads or equivalent actions for reactions and work. Check `results/quantities.py` and field recovery. | No second PETSc-only RHS assembly, missing checks disguised as success, or JIT during stress export. |
| Project | Infer the actual domain communicator for managed runs. Preserve explicit root-only and subcommunicator semantics in `RunContext.publish`. | Two ranks publish once; failures reach all participants. Don't just remove the `comm` argument. |

### Numerical admission tests

Freeze input digests, reference revision and these **proposed limits before
the first installed candidate**. Retain stricter existing checks. Compare
float64 arrays at matching physical locations, not raw DOF order. Reject
missing, nonfinite, duplicated or mismatched samples. Compare units, field
association, component order and step coordinates separately.

| Standard project | Independent check | Required comparison |
| --- | --- | --- |
| `steady-heat` | Unit-depth wall, length 1 m, area 0.2 m², left 400 K, ambient 300 K, conductivity 45 W/(m K), film 25 W/(m² K). Right edge 364.285714… K; heat rate 321.428571… W. | Maximum nodal error < 1e-8 K; integrated hot and cooled fluxes each within 1e-7 W of the analytical rate with opposite outward signs. Repeat at conductivity 15 and 17 × 6 cells. |
| `static-solid` | Plane strain, 20 × 4 cells, unit depth. For the right-edge downward traction, the clamp supplies +200,000 N vertically and +200,000 N m about the origin. | Force, moment and linear work balance each within 1e-8 of the applied force, moment or energy scale. Compare displacement, unsmoothed stress/strain and energy with PETSc. Double traction: twice displacement and reactions, four times energy. |
| Uniaxial tension | E = 80 GPa, ν = 0.25, 1.6 MPa traction. Compare axial strain 2e-5 and transverse strain −5e-6 on linear and quadratic fields, first-order geometry. | Check all components, Mises, support force and moment, energy and work on triangles, quadrilaterals, tetrahedra and hexahedra. |
| Transient heat | Insulated unit body heating at 15 K/s or decay of a separable sine mode. Five backward Euler steps of 0.01 s. | All six fields, center histories and content match independent discrete predictions and PETSc within 1e-8 in SI. One fixed matrix, five solves. |
| Negative and changed inputs | Impose a nonzero displacement and check support work. Remove the restraint; request an unsupported MPC or solver; change the element order. | No false success on a singular system. Reject unsupported requests before stepping. No weakened constraints, unrequested remote job, or completed run on failure. |

For each paired field or scalar require maximum absolute difference
≤ absolute floor + 1e-8 × maximum absolute reference value, per component.
Floors: 1e-12 m, 1e-12 strain, 1e-3 Pa, 1e-8 J, 1e-8 K, 1e-7 W,
1e-5 N and 1e-5 N m. The analytical limits above also apply.
Require normalized free residual ≤ 1e-9 against the lifted load for these
nonzero-load tests. Keep `static_equilibrium` and `static_work` available.
Backend agreement is not a mesh convergence study.

## Native installation · moved into 0.5.6

- Build a single `win-64` Conda package from the same source as the Unix
  package. Use only conda-forge or only its TUNA mirror. Include the forms
  and viewer. Keep the package manager private when bootstrapping. Respect
  existing environments. No independent desktop installer is required.
- Qualify the candidate first, then repeat with just the public channel and
  no local packages. Record the version, origin of each package and readiness.
  A public mirror must be checked independently after synchronization.

- Test an ordinary account, offline launch, another Python/MPI already on PATH,
  PowerShell 5.1 and 7, and a new agent session with WSL disabled. Repeat
  installation, repair, upgrade and uninstall without touching user projects.
  Test a short runtime path separately from Unicode project and user paths.
- **Install ends at readiness.** Ask before running an example. In a separate
  acceptance task, use only installed commands outside the checkout:
  `init` → `check` → `run` → `inspect` → `verify` → viewer. Require no
  manual package repair, shell activation, source lookup or case edits.
  Open the named run, inspect a field, close the last tab and verify worker
  exit. An import or a CI runner with a preinstalled compiler is not this test.

## 0.5.9 · Move a project, not an environment

Start with a relocatable directory or archive and an existing trusted target
profile. Use the installed CLI over a local, WSL or existing SSH transport.
No scheduler service, new project format or account system. One explicit
run action should stage, execute and return the selected result after setup.
The [remote CLI](reference/project_handoff.md#run-a-project-remotely) covers
single jobs. The broader requirements below are not all public commands.

1. **Check without executing.** Extend the current check and capability records.
   Distinguish local from selected target: supported, unsupported with one
   next action, or unknown (dynamic Python, missing or stale target information).
   Keep syntax-only checks honest. Validate actual model options before assembly.
   Do not contact a server, stage inputs or submit during a local inspection.
2. **Stage declared inputs only.** Include relative files and hashes,
   case, project metadata, required extensions and target runtime identity.
   Exclude credentials, caches, environments, unrelated outputs and absolute
   machine paths. Reject traversal, escaping links, path collisions, missing
   inputs and stale locks. Use target-local scratch, including the
   [Linux filesystem for WSL computation](https://learn.microsoft.com/en-us/windows/wsl/filesystems).
3. **Run and return by ID.** Bind the input digest, target and execution ID.
   A dropped connection should reattach or fetch, never blindly launch twice.
   On cancellation, surface the actual target status. Import results only
   after checking the manifest and artifacts; do not overwrite local runs.
4. **Reopen offline.** Normalize relative artifact and XDMF/H5 paths before
   sealing. Audit `results/core.py`, `results/xdmf_layout.py`,
   `results/series_view.py` and `provenance.py`. Move a nested project both
   ways with Chinese names and spaces. Verify and view a named older run
   alongside a newer one. Corrupt an artifact and require verification failure.
   Never rewrite a sealed record to make it pass.

## 0.6.0 · Release decision

- **Runtime owner:** prove the two projects through the installed public API
  on native Windows, Linux, macOS and WSL2. Keep PETSc/MPI regression gates
  on existing routes, including multi-rank collective publication and failure.
  An existing WSL installation remains usable without changing the default
  behind the user's back.
- **Workflow owner:** run Windows → Linux, Windows → Mac and Windows → WSL2
  round trips. Verify source hashes, target provenance, returned fields,
  interrupted transfer recovery and a negative capability case. No manual
  translation of paths, project files or solver settings.
- **Independent reviewer:** repeat with a first-time user and a fresh agent.
  Require zero source lookups and zero unrequested jobs. Measure download,
  install, first and warm solves, transfer, peak memory, user interventions
  and agent commands. Compare performance only at identical physics and output.
  Retain the exact artifact hashes, versions, machine, inputs, logs, errors and
  process exit codes under the [testing policy](development_testing.md).
- Keep cheap import, path, contract and numerical regressions in change-scoped
  CI. Run the clean-host and round-trip matrix on a frozen candidate and
  repeat affected gates after changes. Only then align installation defaults,
  machine manifest, Skills, MCP and documentation with verified support.

## After portability · multi-body contact and progressive fracture

Reuse existing deformable
contact, cohesive interfaces and transactional state. First test a small-slip
two-sided pair and a bonded block in shear, separation and reclosure; then a
clearance support under load reversal. Verify equal/opposite force, work,
dissipation, irreversible damage, contact after failure without double traction,
rollback, restart and independent readback of failed area. Compare with
analytical or direct solutions, not a particular assembly's cycle count.
Defer finite sliding and condensation until these checks and profiling justify
them. No customer-specific element, law or benchmark wrapper.

## Technical basis

See the [feasibility record and reproduction instructions](reference/windows_native_feasibility.md).
A dependency solve, a numerical experiment and a clean Windows installation
are three different levels of evidence.
