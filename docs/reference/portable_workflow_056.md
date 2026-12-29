# Windows setup and returned results · 0.5.6 development

**Current delivery gate.** Use the [native Conda route](../windows_agent_installation.md#native-windows-conda).
The kit and EXE sections below are historical development evidence only.
They establish solver and desktop behavior on the named artifacts. They
cannot establish availability or readiness of the new Conda distribution.

## Native Conda candidate · 2026-12-21

[Windows run 50651743435](https://github.com/haoming-luo/agentfem/actions/runs/50651743435)
built `0.5.6.dev0` from source at `bc5b62b9`. Each worker started without a
configured manager. Only AgentFEM came from the local candidate channel.
The manager, bootstrap runtime and all 250 dependencies came from the
selected source. All four jobs passed. See the [digests and numerical
checks](windows_native_056/conda_install.json).

| Host and user | Source | PowerShell | Environment creation | Templates verified |
| --- | --- | --- | ---: | ---: |
| Server 2025 runner | conda-forge | 5.1 | 65 s | 7/7 |
| Server 2025 runner | TUNA | 7.6 | 81 s | 7/7 |
| Server Core 2025, standard ContainerUser | conda-forge | 5.1 | 101 s | 7/7 |

The timer covers the Conda transaction. Bootstrap, readiness and the
separate numerical tests are outside it. Server Core started without
Python, Conda, Visual Studio, SDK or a registered WSL distribution.
The 8.4 MiB package contains the CLI, viewer launchers, two native extensions
and 529 verified form binaries. The complete transaction was about 565 MB.

Calling the installed launchers directly avoids Visual Studio activation
messages that previously corrupted JSON. Each worker checked readiness
with a competing Python module on PYTHONPATH, verified the viewer entry
point and imports, then ran the seven installed templates under a path
with spaces and Chinese characters. All three hosts reported the same
six oscillator residuals and Neo-Hookean reaction difference.

Keep the public-source and Windows 11 desktop checks open. Use the
workflow's `public_version` input after publication to remove the local
candidate. The hosted tests do not cover an interactive Windows 11 session.

## Earlier development evidence

This is a test route for the [portable project plan](../portable_projects.md).
Follow [platform support](../platform_support.md) for released software.
The development wheel in the pinned build still carries the 0.5.5 version.
Identify it by the source run and artifact digest, never by that version alone.
The [joint installed audit](#joint-installed-candidate-b4e9752f) covers
seven templates and all 26 standard projects. One comparison uses shared
meshes, and two use matching adaptive histories on the serial backend.

## Desktop installer ffffa2bc

[Run 50638739937](https://github.com/haoming-luo/agentfem/actions/runs/50638739937)
qualified one x64 kit on Windows Server 2025. See [archive digests, timings
and Mac checks](windows_native_056/desktop_setup.json). The 82 MiB ZIP
contains setup, the viewer wheels and 529 precompiled forms. It downloads
the remaining locked packages on first install. Keep the separate review
tool out of user installations.

| Source and shell | Fresh install | Recheck | First heat run and verify | First solid run and verify |
| --- | ---: | ---: | ---: | ---: |
| conda-forge, PowerShell 5.1 | 37.9 s | 2.5 s | 1.3 s | 1.3 s |
| TUNA, PowerShell 7 | 61.9 s | 3.5 s | 1.9 s | 1.9 s |

These are single observations on different hosted runners. Both routes
rejected concurrent installation and damaged files, repaired offline and
preserved the prior launcher. Edge opened Temperature and MISES from the
first run after the second finished. Closing the last tab stopped each
worker. The screenshots match across routes. VTK logged OpenGL warnings
on the headless hosts. Browser display passed. These jobs do not certify
local offscreen export.

The conda-forge job ran all 7 templates and 26 full projects. The returned
26 seals verified on Mac. The [same Mac controls](#joint-installed-candidate-b4e9752f)
matched 160 template records and 6,369 project records, including the shared
mesh replay and both adaptive controls. Solver and example sources were
unchanged from the earlier joint run. On the installed Mac wheel, the
two-rank J2 cylinder passed with a final residual norm of 5.35e-12.
Single- and two-phase periodic J2 checkpoints resumed across one and two
ranks in both directions. These are targeted MPI regressions.

A separate standard-user Server Core 2025 container installed a **complete**
offline kit with networking disabled and ran both examples. The
[Windows 11 desktop review](#clean-windows-11-review) and independent agent
trial are still required before release.

## Joint installed candidate b4e9752f

[Windows 2025 run 50620399842](https://github.com/haoming-luo/agentfem/actions/runs/50620399842)
used B through `410f35e7` and the authenticated 529-module
[build 50612390828](https://github.com/haoming-luo/agentfem/actions/runs/50612390828).
[Measurements and digests](windows_native_056/joint_workflow_parity.json)
refer to this candidate only. Both installation channels passed. The full
inventory ran on the conda-forge job. A separate Server Core 2025 job
covered disconnected installation without a preinstalled SDK. Clean
Windows 11 desktop acceptance remains open.

Both installed CLIs verified all 7 templates and 26 full projects.
All 26 Windows results verified again after transfer to Mac, including
72 shell checkpoints with 360 nested files. The comparisons cover 6,529
array and scalar records. Of the 26 projects, 23 use direct Mac PETSc
controls, one replays the Windows mesh, and two have an additional Mac
serial control to match every adaptive load step. See
[comparison commands](#repeat-the-comparison).

| Project | Windows wall time | Numerical checks |
| --- | ---: | --- |
| NAFEMS creep cylinder | 15.5 s | Benchmark accepted. Compared 207 accepted steps and 392 integration sites with Mac PETSc. |
| Spatial press | 27.9 s | 96 matching serial frames, maximum displacement difference 7.11e-14 mm. Mac PETSc shares 41 frames, released profile difference 2.33e-5 mm. |
| NUMISHEET draw-bend | 320.0 s | 70 mm and release, 111 matching serial frames. Mac PETSc shares 85 frames including all 71 forming outputs. Released profile difference 5.08e-11 mm or less across 702 points. |
| NUMISHEET square cup | 807.1 s | 40 mm, all 240 frames against Mac PETSc. Maximum displacement difference 5.07e-13 mm. Quarter holder load error below 5.83e-7 N at a 0.01 N limit. |

Single-run times include supervised execution. The earlier 150 s survey
budget could not cover the cup. The joint candidate uses a full-run budget
and the [same physical increments and solver settings](#full-forming-and-serial-lu-qualification).
GitHub runners vary. The change from 1,219.5 s in the previous run to
807.1 s here is an observation, not a controlled speedup measurement.
Dx and Dy remain in the measured bands. **Dd is 17.588 mm, 1.278 mm above
the experimental upper limit.** See the [experimental comparison](https://github.com/haoming-luo/agentfem/blob/bc3c6d37988748fd8304f1bae904c1bac1586dd1/evidence/contact/square-cup-055.md).

The Mac serial control loaded the installed wheel without PETSc or JIT.
[Actual factor calls](https://github.com/haoming-luo/agentfem/blob/1146be2a581653ad3462b89a767cd5ddce573d2c/tools/verify_direct_projects.py) confirmed
MUMPS on the cylinder, press and draw-bend, including the coupled tool
columns. The cup used the default direct solver. Blocking MUMPS rejected
all three explicit requests. Same-backend continuations reproduced 140
cup and 42 draw-bend frames exactly.

### Compare cross-host continuations

Keep the original result under `incoming/projects`. Use fresh local copies
of the reviewed inputs in `continued` and resume the cup from 15 mm and
the draw-bend from 69 mm. The first required output is defined by the
project schedule. It can be after the checkpoint. Do not infer it from
the first file that arrived.

```sh
v=validation/portability
cup=numisheet93_square_cup
bend=numisheet93_draw_bend
python "$v/compare_stations.py" "incoming/projects/$cup" "continued/$cup" --first-returned 16.08 --require 41 --check-fields
python "$v/compare_stations.py" "incoming/projects/$bend" "continued/$bend" --first-returned 569 --require 577 578 --check-fields
```

All 140 cup frames after restart matched the Windows suffix within
the field tolerances. The three final gauges differed by at most
3.49e-13 mm. The draw-bend unload selected different adaptive steps.
All 16 common frames passed the field checks. The final profile differed
by at most 5.07e-11 mm. The report preserves both frame counts and flags
a partial overlap. Without `--first-returned`, both endpoints must agree.
Without `--check-fields`, field differences are descriptive.

## Two separate actions

1. **Install.** Extract a verified `native-install-candidate` artifact on Windows
   x64. Double-click `Install-AgentFEM.exe`, or use the PowerShell command below.
   The standard kit downloads a locked runtime on first use. Expect a path and a ready scope.
   Stop there for an installation request. No project is created or solved.
2. **Use an existing project or choose an example.** Invoke the printed
   `agentfem.cmd` path directly. Keep the same `case.py`, CLI options and result
   files on every host. The serial float64 pack includes selected heat, elasticity, material
   history, implicit dynamics and three-dimensional Neo-Hookean operators. Read the groups in
   `doctor --json` under `required.precompiled_forms.scopes`. The legacy
   singular field describes only the original heat group. Keep unsupported studies on a capable host.

For the tested branch build, match the ZIP to the `native-install-candidate`
SHA-256 in the [qualification record](windows_native_056/desktop_setup.json).
Use the source revision of that record. If the artifact has expired, report
that limitation. A different workflow build needs its own verification.
Do not install the review tool for an ordinary installation request.

From PowerShell in the verified, fully extracted kit:

```powershell
$raw = .\Install-AgentFEM.exe -Json
if ($LASTEXITCODE -ne 0) { throw ($raw -join " ") }
$setup = $raw | ConvertFrom-Json
if ($setup.status -ne 'ready' -or $setup.project_executed -ne $false) { throw 'Invalid receipt' }
$af = $setup.launcher
$viewer = $setup.viewer
```

The setup process runs doctor before switching launchers. For a mirror
request, add `-Channel tuna` to that one invocation. Retain the returned
absolute paths. Later, `& $af doctor --json` checks the selected generation.
Use `& $viewer $result` for a specific saved result. Keep the launcher and
the viewer in their original folder. No shell activation is necessary.

Check explicit prerequisites before starting a project. For example, for an
input which requests MUMPS, run the following from the project directory.

```powershell
& $af check --require-runtime mumps --json
```

Add `--require-runtime petsc` only when PETSc itself is required. The new
serial candidate includes python-mumps and MUMPS-seq for the explicit
float64 LU request. Missing MUMPS fails preflight. The default direct solver
remains SciPy. Each flag adds one requirement and implies `--runtime`. Other checks include
`jit`, `dolfinx_mpc` and `forms:GROUP` using the exact group reported by
`doctor`. An unknown or unsupported requirement fails the check (exit 2).
The check never executes the case, changes the solver or certifies model
compatibility. A form group can be present without a specific signature.

A double-click leaves the setup window open until you press Enter. The CMD and PowerShell shims use the same executable.
For unattended use, set `$root = "D:\check\af"` and pass it explicitly
with `.\Install-AgentFEM.exe -Json -Root $root`. Use a short, writable directory
reserved for this candidate. The launcher scopes Python, DLL and MPI paths to
the child. It does not need activation, a global PATH edit or an existing Python.
Use `-Channel tuna` only on request. It changes the conda-forge URL prefix for
that install and uses a separate cache. It does not enable a second source.

### Recovery

| Observation | Next action |
| --- | --- |
| Shell policy blocks a script | Use the approved deployment path for that machine. Keep the policy in place. |
| `AFM-INSTALL-PAYLOAD` | Verify the outer ZIP against the trusted Actions digest and extract it again. |
| `AFM-INSTALL-DESTINATION` | Check write access, another installer, or an unmanaged launcher. Use a fresh private root if needed. |
| Environment creation fails | Check space and access to the selected channel. Retry with the same root and channel. An offline first install needs a populated cache. |
| Existing installation fails its readiness check | Use the same kit, root and channel with `-Repair`. Add `-Offline` to rebuild from that channel's warm cache. |

Repair creates a new prefix. The installer checks the candidate interpreter,
accelerators, forms and viewer imports before replacing the active launcher. It keeps older generations and the cache
on disk. Move **projects and result files**, never copy the environment to
another machine. A local checksum manifest detects damage. Only a trusted
external ZIP digest authenticates the expected package bytes.

### Clean Windows 11 review

Keep `separate-desktop-review` out of the customer kit. On an authorized
fresh Windows 11 x64 VM or PC, verify both archive digests from the same
successful workflow. Extract both into a private directory. As a standard
user, run `Review-Windows11.exe`. Repeat with `--channel tuna` on a fresh
snapshot. This explicit test installs and runs examples. Confirm the image
and network state, inspect Temperature and MISES in the earlier saved runs,
then close each last tab. Save the printed folder's `review.json`. It includes
the build number, payload identity, timings, field samples and seals.
The operator attests to the clean snapshot, disconnection and display.
Registry and PATH probes alone cannot establish those facts.

An independent first-use agent trial must use the customer kit alone.
Record prompts, interventions, environment changes and the exact kit digest.
Do not relax security settings to force a successful launch. Keep a block by
device policy or application trust as a failed first-use observation.

## Read one returned run

Keep `case.py` and all declared project inputs for reproducibility. Copy the
complete named output directory, including its manifest, XDMF and HDF5 files.
Preserve relative paths. In a receiving installation with viewer dependencies,
select the exact run recorded by the sender, even if a later run also exists.

```sh
agentfem verify "wall 中文/outputs/001-first/result.json" --json
agentfem inspect "wall 中文/outputs/001-first/result.json" --field Temperature --node 0 --json
agentfem-view "wall 中文/outputs/001-first/result.json"
```

The desktop kit includes the viewer. On other hosts use an installation with the viewer extra.
Opening a run leaves it unchanged. Explicit exports require a writable location.
A successful seal check establishes file integrity. Compare physical values
against an independent solution separately.

## Repeat the independent acceptance

The [A workflow](https://github.com/haoming-luo/agentfem/blob/a41c5ab9c2762e16ab9333a89e80d25828099e3e/.github/workflows/windows-portable-acceptance.yml)
consumes one successful, same-repository native-forms build. The current operator pack comes from
[run 50612390828](https://github.com/haoming-luo/agentfem/actions/runs/50612390828)
(artifact `17359744769`). The workflow builds the Python wheel from the A checkout.
CI artifacts expire. For a later build supply a fresh trusted
`windows-q1-inputs` artifact ID on dispatch where the workflow is available,
or refresh the branch pin. A missing or expired input stops preparation.

Windows PowerShell 5.1 and PowerShell 7 each install with inherited Python,
MPI and mamba interference, check repeat installation, then explicitly run
the unchanged steady-heat and static-solid templates. Each job damages a copy of the package,
checks that the working launcher survives concurrent installation and damage,
removes an installed form to test
rejection, restores it, and rebuilds offline. The previous launcher must match the initial hash and
still pass the full runtime check. A second run must leave the
original run verifiable. The returned artifacts contain only the evidence
needed for readback, not the full editable project.

On a separate machine use a Python 3.11+ environment with the A wheel and
viewer dependencies installed. Extract a trusted `returned-runs-*` artifact
outside the repository and pass its directory to the checker:

```sh
python -I -X utf8 /path/to/validation/portability/check_returned_run.py ./returned-runs-pwsh
```

The checker moves both runs to a fresh path with Chinese text and spaces,
adds a misleading later run, checks case hashes and sender seals, probes a
node or cell for each scalar and compares an unsmoothed viewer range against the stored field. It
rejects case execution and solver imports during reading. It compares
directory snapshots, then corrupts only the temporary HDF5 copy and requires
both verification and the viewer to reject that copy. The named-run check reads a selected frame. Use the full numerical comparison below for histories. It also accepts a named `result.json` with `--case-sha256`,
`--seal` and an optional `--field`.

For a browser check on a receiving host, use Playwright and an installed Chrome
or Edge browser. Run the following on a scratch copy of the two-project artifact.
Logs and screenshots are written beside `checks.json`.

```sh
python -I tests/windows/desktop_review.py --server-control ./returned-runs-pwsh \
  --viewer /path/to/env/bin/agentfem-view --browser-channel chrome
```

The test opens the earlier run in two tabs, keeps the second open beyond the
idle timeout, then closes it and requires a clean exit and unchanged project
files. Windows CI defaults to the staged launcher and Edge. This browser check
is separate from first use on a clean Windows 11 desktop.

## Earlier heat-only evidence

[First acceptance](https://github.com/haoming-luo/agentfem/actions/runs/50570353794)
and [repeat with dedicated receivers](https://github.com/haoming-luo/agentfem/actions/runs/50571246961)
used identical payload manifests. On the hosted Windows Server 2025 workers
the installation step took 39.1–45.3 seconds across the four jobs, excluding
artifact transport and example execution. Timing depends on the network.

The receiving jobs on Windows Server 2025 and Ubuntu each passed 23
file and packaging checks. Both read all four runs from the second round,
including the field range and the negative integrity check for each run.

A separate macOS arm64 installation used the A wheel in a virtual environment
with the existing FEniCSx/PETSc stack. It read all eight Windows results
outside the repository. The case digest matched the macOS input. For each
job, matching by physical location gave zero difference in the 217 temperature
values before and after repair. Across all jobs the maximum difference from
the Mac PETSc field was 3.24e-11 K or less. Separately, both original native
build examples (217 and 126 nodes) opened in a browser on the Mac.

## One acceptance path for an expanding solver

Keep a single application, project format, runtime lock and installer. Package
the native forms found in the validated build manifest. The launcher has no
list of study names. A missing numerical feature belongs in the shared
numerical backend. Do not add Windows branches to templates, rewrite user
physics, drop constraints or silently send a job elsewhere. Keep a full-stack
control for every additional native route.

Run the survey explicitly outside the install step. Give it the absolute
path to the trusted CLI of the candidate being evaluated.

```powershell
python -I -X utf8 validation/portability/audit_installed.py $af inventory.json
```

The test driver uses the host Python standard library. The selected CLI
runs every installed template in a clean temporary folder. The inventory
separates registered providers from projects verified through the actual
launcher. A failure records its stage and error. A successful inventory run
means that the survey finished. Use `--require-all` to fail on any unverified
template. This is a necessary check for full coverage, not a numerical
certificate for every provider. Pair new physical regimes with existing
benchmark and independent control evidence. Keep MPI and distributed
solver requirements explicit.

## Mirror and offline inputs

```powershell
.\Install-AgentFEM.exe -Json -Channel tuna
.\Install-AgentFEM.exe -Json -Channel tuna -Offline -Repair
```

For the second command use the same installation and populated cache.
Packaging accepts a `--seed` directory of original locked archives. A
packager must authenticate them before inclusion. The workflow pins SHA-256
for locked archives absent on TUNA at freeze time. The packager checks
membership and the lock checksum, then adds each payload SHA-256. The
installer places them in the selected channel's local cache. The remaining
downloads use that channel alone. No second solve of the dependency graph,
package downgrade or automatic upstream fallback is allowed. A complete
set of locked archives can also be supplied for an offline kit.

The A kit pins its environment creator separately from the numerical runtime.
The 2.10 cache expanded channel names into paths. On a clean Server Core
host this blocked Qt file extraction even with a temporary drive alias.
The 2.5.0 bootstrap uses flat caches. Supply
`--bootstrap micromamba-2.5.0-1.tar.bz2` to the kit builder. It checks the
pinned SHA-256 before staging the file. On hosts without long paths enabled,
use a writable installation root of at most 32 characters. A fresh default
on these hosts is `%USERPROFILE%\AgentFEM`. The installer leaves the registry
alone. Existing projects retain their own locations. Use the launcher path
printed by setup. Keep separate local caches for conda-forge and TUNA.

The packaging host also supplies the matching Visual C++ runtime and license
for the bootstrap executable. It includes selected original archives from
the lock in the kit. The number of remaining downloads depends on the lock
and the local cache.
Use a complete kit on a disconnected machine. On the packaging host, copy a
verified candidate to a new staging folder and populate it **before transfer**.

```powershell
python -I packaging/runtime/windows_native/offline.py D:\staging\kit D:\cache\pkgs
```

This accepts nested caches, verifies each archive against the lock and records
SHA-256 for the payload. By default a missing archive fails the build.
Only the packaging host can opt into `--fetch-missing` for the original locked
conda-forge URLs. Distribute the final ZIP with a trusted SHA-256 digest.
Extract the complete ZIP and run the following command on the offline host.

```powershell
.\Install-AgentFEM.exe -Offline -Json
```

## Native Windows qualification · 2026-12-20

The [A workflow](https://github.com/haoming-luo/agentfem/actions/runs/50577297655)
consumed the [B pack](https://github.com/haoming-luo/agentfem/actions/runs/50573136626).
All 116 form signatures in seven groups matched a second local build on Mac
arm64. The binary files differ by platform. Timings below cover installation
on hosted runners, excluding transfer of the kit and example execution.

| Windows Server 2025 | First install | Separate tests |
| --- | ---: | --- |
| PowerShell 5.1, conda-forge | 40.5 s | Steady heat and cantilever, before and after offline repair |
| PowerShell 7, TUNA | 71.0 s | Same inputs and checks |

A separate [clean job](https://github.com/haoming-luo/agentfem/actions/runs/50577297655/job/156062504561)
started Windows Server Core 2025 as ContainerUser with networking disabled.
It found no Python, compiler, SDK, MPI launcher, registered WSL distribution or
running WSL service before installation. It received 221 original archives,
installed in 95.8 s with 0 B downloaded, ran both examples, checked rejection
of damaged inputs and repaired offline, then ran and verified both again.
The image and archives were staged on a connected host. A fresh Windows 11
desktop with a graphical viewer and a new AI session remains a separate test.
The shared B wheel predates the A mechanics import change. Retest the next
combined Windows build before shipping.

Both Windows and Ubuntu passed the separate receiving checks.
All eight online-job results were reopened on macOS. Each channel reproduced its
own heat, displacement, stress, strain, reaction, moment and energy values
after repair with zero measured difference. Cross-host errors are assessed
separately. The [numerical comparison](https://github.com/haoming-luo/agentfem/blob/33a6cd6c/tools/verify_portable_results.py)
checked input hashes, topology, units, physical positions, histories and
verification seals against a separately installed macOS PETSc control.

| Paired projects | Frames per host | Largest absolute component differences |
| --- | ---: | --- |
| 2 steady and 4 transient heat | 26 | Temperature 3.10e-11 K |
| 12 elastic solids and plane models | 12 | Displacement 9.44e-16 m, stress 5.58e-5 Pa |
| Reactions and work on the mechanical controls | Same 12 | Force 7.63e-7 N, moment 6.77e-7 N m, energy 1.89e-10 J |

### Full functionality is the target

Identical inputs, physical decisions, output meanings and accuracy are required
on every supported platform. Different sparse solvers, memory limits and MPI
scaling are separate execution characteristics. Explicit backend or MPI
requests must be honored or rejected. A remote or WSL solution does not count
as a native pass.

### Earlier 116-signature survey

The same 31 providers across nine analysis categories were registered in the
two installations. Installed CLI results on the seven matching template hashes:

| Template | Mac PETSc | Windows native |
| --- | --- | --- |
| steady-heat, heat-campaign, static-solid, static-results | Verified | Verified |
| dynamic-results, structural-dynamics | Verified | Missing compiled form during execution |
| nonlinear-results | Verified | Missing petsc4py during execution |

This was the starting point for the subsequent dynamics and nonlinear work.

A second diagnostic ran copies of all 26 project directories with
`agentfem.toml` under the frozen examples tree. It used Mac arm64 with the
B builder, the same 116 signatures and the `verify_installed.py --guard emulate`
entry. This blocks PETSc and JIT in the CLI process. It measures the first
failure, **not Windows coverage**. The reference extension was installed in
the temporary prefix. Draw-bend used the existing 0.125 mm smoke limit.

Before separating imports, 16 projects stopped at the same import in
`mechanics/creep.py`, including buckling and geometric elasticity. The
package now resolves the 55 existing names on demand, keeping their order
and original objects. This permits independent shell geometry calculations
with NumPy alone. It does not supply any missing numerical algorithm.

| First outcome after isolating imports | Projects | Follow-up for shared runtime |
| --- | ---: | --- |
| PETSc path or required solver option | 18 | Separate true vector, assembly and solver dependencies from module imports. Include buckling, nonlinear history and explicit mass. |
| Compiled form unavailable | 3 | Check elliptic plate, shell edge moment and thermal cylinder operators. |
| Quadrature expression requests JIT | 3 | Address shared integration-point evaluation for draw-bend, square cup and spatial press. |
| Missing exact periodic constraint extension | 1 | Preserve exact MPC semantics for the periodic cell. |
| External material project verified | 1 | Keep testing extension loading separately from built-in materials. |

Fixing the first blocker may expose another. Test the unchanged projects
on native Windows before expanding support. Prefer shared runtime components
over separate implementations of each material, contact law or element.


The Mac control with the import changes also re-ran the 23 projects in the
[installed-project baseline](https://github.com/haoming-luo/agentfem/blob/490c77ebe2e24d5496237554f0533d7023804e65/evidence/installed_projects/2026-12-11-macos.json)
using the existing project checks individually. All 23 passed run identity,
verification, archive location, cell and frame counts, and finite values
across 93 frames and 468 arrays. Draw-bend stops at 0.125 mm. The three
additional shell projects belong to the separate 26-project diagnostic.
Neither the 23-project baseline nor the B Windows wheel was rewritten.

## Installed template and example coverage

[Windows acceptance](https://github.com/haoming-luo/agentfem/actions/runs/50582525950)
used the A wheel at `05baae98` and the B pack of 248 modules. The Windows
Server Core 2025 test installed and repaired offline as a standard user with
no preinstalled compiler, SDK, Python or MPI. The mirror and upstream jobs
both verified heat and static elasticity after recovery. The full inventory
ran separately on the connected conda-forge job after installation. No
template runs during ordinary setup.

The installed Windows CLI verified **7/7 templates**, up from 4/7. The
[structural checks](https://github.com/haoming-luo/agentfem/blob/3daec25005aaff7ee2cc7f030ddbde294a8f9d63/validation/portability/structural_checks.py)
exercise the underlying operators without saved numerical answers.

| Control | Windows maximum absolute difference |
| --- | ---: |
| Dynamic tip displacement history against installed Mac PETSc | 8.47e-22 m |
| Dynamic balance against a consistent-mass one-mode system | 1.33e-15 N |
| Loaded-end force against installed Mac PETSc | 1.44e-9 N |
| Loaded-end force against a traction-free lateral stretch solution | 1.78e-9 N |

- Newmark and generalized-alpha share the time integrator. The serial path
  combines mass, damping and stiffness before imposing constraints. A unit
  square with zero Poisson ratio gives mass `rho/3` and stiffness `E`.
  Mass damping, stiffness damping and both together give 30 checked increments.
  Reusing the factored matrix is checked separately from the balance.
- For a unit cube at five axial stretches from 1 to 1.1, solve the zero
  lateral traction equation independently. Check the loaded face, every
  displacement and all Cauchy stress components. This covers compressible
  Neo-Hookean solids with the installed forms.
- Discovery checks ABI, group coverage and file hashes. The full health
  check loads every module. Binding still checks the actual requested kernel.

The [machine-readable comparison](windows_native_056/installed_parity.json)
records the source, artifact digest, case hashes, first blockers and
selected differences. The 17 paired runs contain 23 frames, 120 nodal or
cell field arrays and 40 integration-point field arrays. Both channels
returned four runs each. Mac readback verified all eight and rejected
all eight damaged copies.

### Earlier standard project baseline (248 modules)

Ten full runs passed both project verification and numerical comparison:
`creep_heat_feedback`, `extensions/reference_material/project`,
`norton_constant_load`, `norton_relaxation`, `reversible_creep_heat`,
`small_strain_relaxation`, `tabulated_j2`, `thermal_creep_hold`,
`thermal_creep_life` and `thermal_cyclic_creep`. The external material
is installed only in the acceptance environment.

| First blocker on native Windows | Projects | Shared work to investigate |
| --- | --- | --- |
| Missing expression kernel | numisheet93_draw_bend, numisheet93_square_cup, spatial_shell_press | Shell section quadrature evaluation |
| Missing variational form | geometric_elastic_cantilever, geometric_elastic_column | Geometric residual and tangent |
| Missing variational form | elliptic_plate, thermal_cylinder | Second-order geometry in the signature catalogue |
| Missing variational form | shell_edge_bending | Shell assembly and boundary moments |
| PETSc dependency | composite_tet_dynamics, explicit_nodal_pulse | Explicit force buffers, mass accumulation and ghost exchange |
| PETSc dependency | imperfect_column, linear_buckling_column | Constrained eigenproblem, mode recovery and residuals |
| PETSc dependency | history_material, shallow_arch_arc_length | Finite-strain material import and continuation algebra |
| Requested MUMPS backend | nafems_creep_cylinder | Preserve solver choice and degree-six axisymmetric fields |
| Exact periodic constraint | reentrant_honeycomb | Preserve the MPC relation and its verification |

The Mac guard disabled PETSc and JIT, then recorded the first rejected
operator for each of the eight missing-form cases. The square cup and spatial
press share one 12-component expression on the four-point quadrilateral
rule. Draw-bend needs a three-point triangular rule. Both geometric models
first request a cell residual on Q2 displacement over Q1 geometry. The
elliptic plate and thermal cylinder request vector and scalar cell matrices
respectively on Q2 hexahedral geometry. Shell edge bending first requests a
mixed cell matrix. These traces identify the first gap only.

The draw-bend and square-cup probes stop at 0.125 mm and 15 mm respectively. Neither
can count as a full run. Resolving a first blocker can expose further
requirements. Native acceptance never substitutes WSL or changes a project.

### Structural project handoff

[Windows installed run](https://github.com/haoming-luo/agentfem/actions/runs/50588713910)
at `ccc7d202` passed **7/7 templates and 20/26 full standard projects**.
The full set ran on Windows Server 2025 x64 using the conda-forge route.
Both PowerShell 5.1 (upstream) and PowerShell 7 (TUNA) returned four heat
and elasticity results each. Mac readback preserved all eight originals
and rejected all eight intentionally corrupted copies. Windows Server 2025 and
Ubuntu also passed readback. A separate Windows Server Core container
passed offline installation, recovery and reruns as a standard user with
no network, compiler or SDK. Desktop Windows 11 remains a separate check.

The [comparison record](windows_native_056/structural_parity.json) ties
each completed project to its input hash, the Windows artifact and a
separately installed Mac arm64 PETSc control. All 26 source entry points
matched. The 27 completed pairs cover 87 frames, 397 nodal or cell field
arrays and 40 integration-point arrays. The same 27 pairs passed locally
with PETSc and JIT blocked on the serial side.

| Independent control | Observed result |
| --- | ---: |
| First cantilever critical load vs Euler | 0.175% relative error |
| Three critical factors vs PETSc/SLEPc | 4.23e-10 maximum absolute difference |
| Shallow arch, including the descending branch | 80 increments, peak equilibrium residual 8.53e-9 |
| Pulse energy defect / peak work | 3.25e-6 or less over 1,222 increments |
| Elastica transverse tip position at each adaptive station | Within 0.1% at 20 Windows and 54 Mac increments |

#### Batch ownership

The runtime owner supplies one tested build, including the numerical kernels.
Use the commit, successful consumer run, artifact ID and SHA-256 to identify
the batch. The workflow owner builds the application wheel and runs the
installed projects against that artifact. Keep the two branches independent.
Coordinate at operator changes, shared interface conflicts and acceptance
handoffs. Routine progress belongs in the test logs.

The [runtime build](https://github.com/haoming-luo/agentfem/actions/runs/50587956931)
at `5a86978e` provides 349 kernels. The A branch adds serial buckling,
explicit structural dynamics and arc-length continuation. Each uses the
same model and time or load controls as the full-stack project. Run
`doctor` after installing a fresh pack. On macOS, loading all modules for
the first time during `check --runtime` exceeded the 150 s harness limit
once. A timeout fails the required template and records its stage.

The 20-project gate adds the following controls to the previous ten.

| Group | Checks |
| --- | --- |
| Elliptic plate, thermal cylinder, shell edge bending | Compare fields, reactions, work and balance. Distinguish self-equilibrated tractions from absent loads. |
| Geometric elastic column and cantilever | Check end states. At every adaptive cantilever load, compare the transverse tip response with the independent elastica boundary value solution. |
| Linear buckling and imperfect column | Check critical loads against the two effective lengths, eigenpair residuals in the original equation, and the full compression path. |
| Shallow arch | Check 80 accepted increments, increasing crown displacement, a descending load branch, equilibrium and arc constraint errors. |
| Explicit nodal pulse and composite tetrahedra | Check the applied half sine, duration, transient work and energy, displacement histories and saved fields. |

#### Earlier kernel handoff

The [finite history generator](https://github.com/haoming-luo/agentfem/blob/1a24f2d311d50f90a0b4d0bb6cd33b73a56b3f8e/validation/portability/finite_history_forms.py)
is ready for the next shared pack. Register `finite_history_forms(domain, degree)`
once per plane cell at degree 1. It uses a vector P1/Q1 displacement field,
a three-dimensional deformation gradient at degree-two quadrature points,
live first Piola stress and a fourth-order material tangent. Reference
thickness, load amplitude and traction or body force are runtime constants.
Verify the same signatures on triangles and quadrilaterals with
`tests/test_portable_structural_backend.py`. The generator supplies 14
signatures across both cells. It is independent of the material state schema.

A separate Mac development pack passed the default history law and a
plane-stress damage law with temperature cycling. A half-path checkpoint
reproduced all eight and eleven numeric final arrays respectively, exactly.
These tests do not count towards the Windows inventory. Promote the project
only after a shared build, an installed run and a full comparison. A
checkpoint is for compatible runtime layouts. Cross-host viewing only needs
the results and their referenced heavy data.

The other five pending projects at that point needed three capabilities. The three forming
projects require global plastic shell equilibrium with tool contact beyond
the section evaluations. The creep cylinder requests a specific MUMPS
solver and degree-six axisymmetric fields. The honeycomb needs exact
periodic constraints. Preserve the requested model and solver choices.

### Repeat the comparison

Extract a trusted `installed-inventory` artifact to `incoming`. Use a
separately installed PETSc control from the same sources with the reference
material extension. Run from the matching checkout with new output directories.
The receiving machine runs its own reviewed projects only.
A repeated Windows checkout exposed CRLF drift with `core.autocrlf`.
Repository attributes pin reviewed Python inputs, CSV tables and project
configuration to LF at checkout. The audit hashes project inputs before
staging and after execution. Matched runs verify the local input map before
execution. Comparison rechecks both folders against those hashes, without
normalizing the files. Older records without an input map only prove entry
point identity. Generated data, caches and documentation are excluded.

```sh
v=validation/portability
python "$v/audit_installed.py" "$AF_CLI" templates.json --retain controls --require-all
python "$v/audit_installed.py" "$AF_CLI" projects.json --examples --retain reference --match incoming/projects.json --run-timeout 3600
python "$v/compare_installed.py" controls incoming/templates > templates-parity.json
```

Gmsh can triangulate the same geometry differently across hosts. A direct
comparison must reject different grids. Keep the direct runs. For an
authenticated full inventory, split out that control and the two adaptive
histories. Use a second serial control (`serial-reference`) produced with
the same reviewed inputs and form pack, with PETSc and JIT disabled. Run
the replay with the installed PETSc reference interpreter.

```sh
python - <<'PYTHON'
import json
from pathlib import Path
rows = json.loads(Path("incoming/projects.json").read_text(encoding="utf-8"))["projects"]
adaptive = {"spatial_shell_press", "numisheet93_draw_bend"}
assert len(rows) == 26 and all(r["scope"] == "full" and r["verified"] for r in rows)
for name, count in (("direct", 23), ("serial", 2)):
    selected = [r for r in rows if r["project"] != "reentrant_honeycomb"
                and (r["project"] in adaptive) == (name == "serial")]
    assert len(selected) == count
    Path(name + ".json").write_text(json.dumps({"projects": selected}), encoding="utf-8")
PYTHON
python "$v/compare_installed.py" reference incoming/projects --projects direct.json > direct-parity.json
python "$v/compare_installed.py" serial-reference incoming/projects --projects serial.json > serial-parity.json
"$AF_PYTHON" -I "$v/mesh_control.py" reentrant_honeycomb incoming replay --replay
```

The sender repeats the reviewed case once to save binary MSH 4.1 files at
the Gmsh import boundary. It must reproduce the ordinary run before emitting
the control manifest. The receiver uses its own reviewed source, verifies
input and mesh hashes, checks import order, dimensions and physical groups,
and compares each result with the original sender run. The additional
comparisons are in `replay/differences.json`. This serial validation harness
does not change normal project execution. Never use an untrusted archive.

The Windows qualification gate requires all seven templates and 26 full
projects. A partial probe cannot satisfy this gate. The comparator pairs nodal, cell and integration-point values by
physical location and rejects ambiguous matches. It checks field units,
frame times, histories, quantities and campaign arrays. Newton iteration
counts and residuals must be finite but need not follow the same path.

The default array infinity norm tolerance is `1e-11 + 1e-8 * max(abs(reference))`.
Static force and energy balances are also checked separately on both hosts
with a `1e-10` fraction of the reference load or work plus `1e-11` in the
declared units. Dimensionless force and thermal balance checks use `1e-8`.
Incremental mechanical work can exclude thermal transfer. Compare its
residual history with an extra allowance of 128 machine epsilons times the
energy scale for cancellation. Agreement between hosts alone cannot establish
physical validity.

For displacement and force histories on incremental nonlinear paths the
relative allowance is `1e-7`. Adaptive cantilever stations can differ.
Check each path against the elastica solution to `1e-3` relative error and
compare the common endpoints. For eigenpair and continuation residuals
enforce an independent `1e-8` bound. The explicit pulse must stay within
`1e-5` of peak work in energy defect. The cross-host difference of that
defect also allows `1e-10` times peak work or mechanical energy. Pure
bending uses a `1e-10` absolute floor for zero transverse shear. No
verification tolerance changes the solver's stopping criteria.

### Integrated candidate checks

[Windows acceptance 50592945656](https://github.com/haoming-luo/agentfem/actions/runs/50592945656)
at `9ae725fb` passed all six jobs. Both installation channels loaded the
hex and Hill accelerators from the new environment. The installed Windows
and Mac wheels each passed the six native sheet tests, including a
no-fallback check. The offline standard-user test ran on Server Core 2025.
A clean Windows 11 desktop and first-time agent installation remain open.

[Integrated comparison](windows_native_056/integrated_parity.json) uses the
same input hashes and per-project counts as the [preceding inventory](windows_native_056/structural_parity.json).
Mac PETSc and Windows serial results passed 1,372 comparisons across seven
templates and 20 complete projects, including 87 frames, 397 field arrays
and 40 integration-point arrays. Eight returned results also passed Mac
readback and tamper checks. Times in the record are single CI observations.

Six projects remained unqualified at this stage. Finite-strain history needs the new
operator group. The creep cylinder pins a solver and the honeycomb requires
exact periodic constraints. Three forming projects need global equilibrium
and contact. The two NUMISHEET probes stop early and cannot certify forming
or springback. See [A02](https://github.com/haoming-luo/agentfem/issues/231).

The workflow consumes the [accepted B build](https://github.com/haoming-luo/agentfem/actions/runs/50588958358).
The builder verifies the archive digest and matches the compiled C/C++ inputs
and ABI against the application candidate. It uses the checked-out Python files,
the two accepted Windows extensions and platform wheel metadata, regenerating
the wheel file list and hashes. This requires the Python wheel tool on the
builder only. Installation ends after readiness. A separate installed test
checks extension paths and runs the Hill48 reference comparisons.

The template inventory keeps provider, material and mesh declarations separate
from available compiled spaces and accelerator status. A missing section is
unknown. A successful seal identifies the stored run. Independent comparisons
are recorded separately.

For a survey with the normal short forming probes, use the installed audit
without the full-length switch. To attempt the whole reviewed inventory with
a larger per-solve process budget, run the following outside the checkout
with the installed reference-material fixture and new output directories.

```sh
python "$v/audit_installed.py" "$AF_CLI" projects.json --examples --full-length --run-timeout 7200 --retain runs
```

For a qualification run replace `--full-length` with `--require-all`. Any
missing or failed project fails qualification. A matched reference run with
`--match projects.json` always replays the complete verified subset without
shortening the path. Set its timeout separately. Solver tolerances, load steps
and case files are unchanged. The installed audit uses `run --supervise --timeout` to apply the budget
to the numerical child, including its finalizers. A second deadline allows
30 s for supervisor startup and return. A result must have a successful
exit observation for the same file and a verified seal. The comparison
accepts a single numbered or supervised run in each fresh directory.
The coverage report separates full and partial sealed runs from unverified attempts. A survey alone cannot qualify a release.


### History and installation checks

[All six A jobs](https://github.com/haoming-luo/agentfem/actions/runs/50596944915)
passed for `c93bb04b` with [B runtime f230c628](https://github.com/haoming-luo/agentfem/actions/runs/50594725370).
The [paired evidence](windows_native_056/history_workflow_parity.json) includes
source and archive identities, installation checks and differences from the
installed Mac PETSc control. The Windows serial installation passed 7/7
templates and 21/26 complete reviewed projects. Across 103 frames the
comparison covered 493 field arrays and 40 integration-point arrays, with
1,522 checks in total. Every full project matched its source input map.

The default finite-strain material cycle was checked at all 16 stations.
The loaded edge followed the prescribed displacement through hold, reversal
and unload. Accepted material time matched physical time in all cells and
the internal variable remained nonzero after unloading. Maximum absolute
cross-host differences were 2.16e-16 in displacement and 1.67e-13 in S
(rounded up, example units). This is a numerical control on a synthetic law.

PowerShell 5.1 with conda-forge and PowerShell 7 with TUNA each installed
221 locked packages. Both rejected a second installer and an incomplete
runtime, repaired offline, and retained a working previous launcher.
The clean offline test used Windows Server Core 2025 as a standard user.
Windows 11 desktop acceptance remains separate. Windows and Ubuntu receivers
and the Mac control rechecked named runs and rejected damaged copies.

The creep cylinder, draw-bend and spatial press explicitly request MUMPS.
The honeycomb needs matching periodic constraints. The square-cup probe
exceeded the 150 s solve budget. Neither forming probe certifies the full
load path. No model inputs, solver choices or physical tolerances changed.


### Periodic and supervised acceptance

[A installation run 50602423546](https://github.com/haoming-luo/agentfem/actions/runs/50602423546)
passed at `8fa6a805` using [B build f13513b9](https://github.com/haoming-luo/agentfem/actions/runs/50598038482).
The [comparison record](windows_native_056/periodic_workflow_parity.json)
identifies the artifacts, input hashes, process exits and control meshes.
The Windows serial installation completed 7/7 templates and 22/26 full
standard projects. The installed Mac PETSc control matched seven templates
and 21 projects directly. One additional project required the two shared
meshes described [above](#repeat-the-comparison). Together these checks
cover 104 frames, 498 field arrays and 40 integration-point arrays across
1,551 comparisons.

Independent Gmsh runs produced 3,466 triangles on Mac and 3,484 on Windows
for the finite honeycomb. The periodic cell also had different effective
properties. The maximum absolute stiffness difference was 7.61e-4 with
independent meshing and 5.93e-12 with the Windows meshes on both hosts.
On shared meshes, the maximum absolute differences in displacement and
stress were 1.13e-13 and 1.22e-11 in example units (rounded up).
The Windows periodic cell gave nu_xy = -1.432507 and a maximum Hill–Mandel
relative error of 3.81e-12. The finite 3 × 3 specimen gave an apparent
ratio of -1.302599. These are different measurements. This test establishes
agreement for a fixed discretization, without asserting mesh convergence.

Every completed run had a verified seal and observed exit. The Mac direct
and supervised runs agreed exactly on all 1,551 comparisons. Separate Mac
MPI tests covered a two-rank cylinder and one- and two-phase periodic
restart in both rank directions (1 to 2 and 2 to 1).

Both PowerShell routes installed 221 locked packages, repaired offline and
preserved the previous launcher. With a two-second limit, a 90-second test
task exited in 2.27 s on PowerShell 5.1 and 2.33 s on PowerShell 7.
On the connected staging host, a terminated curl process now gets one
fresh transfer for the affected file. Only a verified download enters the
cache. The offline target remains disconnected. The clean test covers
Server Core 2025. Clean Windows 11 desktop acceptance is still open.

Three projects explicitly request MUMPS (creep cylinder, draw-bend and
spatial press). The earlier serial backend rejected those requests. The 15 mm
square-cup probe reached its 150 s budget. No shortened forming run counts
toward full coverage.

## Full forming and serial LU qualification

The early candidate `3dd1cda0` supplemented the B numerical build with
two serial LU packages. The joint build sources both from the same explicit
Windows runtime lock as every other dependency. The precompiled route
uses the same CLI, solver requests, project source and material data,
without PETSc, distributed solves or JIT on Windows.

The former 150 s per-run survey could expire during drawing. Qualification
runs each unshortened project under a supervised 3,600 s ceiling. The
installed Mac PETSc controls took 271 s for 40 mm cup drawing and 207 s
for 70 mm draw-bending including release. These are process times on the
test host, not projections of Windows performance.

For the spatial joint Newton solve we reuse the cell sparsity structure
when all bound terms share the same mixed space and CSR graph. Every
correction zeros the matrix and reassembles live values. The default spatial SuperLU
ordering uses the graph of A + Aᵀ, while the actual factored tangent retains all unsymmetric
terms. A Mac no-JIT control alternated the two implementations on the same
41 early corrections through the first plastic state. Total assembly fell
from 2.807 s to 2.098 s, and factorization plus two fixed-seed right-hand
sides from 1.914 s to 0.977 s. The largest max-entry matrix difference
relative to the largest entry in its reference matrix was 6.85e-16 or less.
These isolated timings exclude material updates, contact search, output
and the rest of the stroke.

Both runtimes now use the same UFL definitions of the planar profile,
pressure and friction, including their derivatives. A separate test checks
the local tangent on the faces, fillet and backstop, with sticking, sliding
and separation. Tool work, travel and committed shear survive restart.

When comparing adaptive runs, keep both full histories. Report direct
differences at shared physical stations separately from strict all-frame
comparisons. For example, from the source checkout:

```sh
python tools/verify_installed_archive.py incoming
python validation/portability/compare_stations.py reference/spatial_shell_press incoming/projects/spatial_shell_press --require 1 2
python validation/portability/compare_stations.py reference/numisheet93_draw_bend incoming/projects/numisheet93_draw_bend --require 577 578
```

The station report requires identical inputs, field definitions, fixed
reference mesh, both endpoints and requested landmarks. It does not
interpolate, certify unmatched frames or override a failed strict check.
The draw-bend path uses a dimensionless path coordinate. Clamping ends
at 17, forming ends at 577 and unloading ends at 578.


### Installed candidate 76172a8a

[Windows run 50613912825](https://github.com/haoming-luo/agentfem/actions/runs/50613912825)
and the [machine-readable comparison](windows_native_056/full_workflow_parity.json)
cover a fresh Mac wheel and the Windows A candidate. Both completed seven
templates and 26 unchanged full projects. All 26 transferred results verified
again on Mac. Use `verify_shell_checkpoints.py` on each pair of project
directories to check the 72 shell descriptors and their 360 nested payloads.

| Original project | Windows supervised elapsed | Independent check |
| --- | ---: | --- |
| NAFEMS R0027 test 7 | 31 s | 1,000 h. Largest relative stress L2 error 0.018% or less. |
| Spatial press | 46 s | Released profiles at 183 points differ by at most 2.33e-5 mm. |
| Draw-bend | 806 s | 560 steps to 70 mm, release, 702 points within 7.05e-11 mm. |
| Square cup | 1,220 s | All 240 frames to 40 mm. Peak displacement difference 5.07e-13 mm. |

23 Windows projects compare directly with Mac PETSc. The honeycomb uses
its Windows mesh on Mac. Draw-bend and press match all serial Mac fields
and histories with JIT and PETSc blocked. The independent PETSc runs take
different adaptive steps, so their comparisons cover 85 and 41 shared
frames respectively. Across the three routes and the templates 6,529
result keys were compared. This counts arrays and scalars, not independent
experiments. Square-cup Dx/Dy/Dd were 29.136771, 29.215978 and 17.587821 mm.
The [experimental gate](https://github.com/haoming-luo/agentfem/blob/bc3c6d37988748fd8304f1bae904c1bac1586dd1/evidence/contact/square-cup-055.md) is unchanged.

A first cross-host restart failed even though the outputs matched. The old
tool fingerprint included physical quadrature weights, whose computed
Jacobians differed by up to 6.76e-14 in a press control. Substituting the
transferred weights reproduced all three sender identities. The new identity
keeps exact input coordinates, connectivity, tool definitions and material,
and binds the ordered reference rule rather than derived Jacobian bytes.
Legacy digests still require an exact match. The Windows 15 mm cup
checkpoint resumed on Mac to 40 mm within 3.49e-13 mm on each gauge.
The Windows 69 mm draw-bend checkpoint resumed through unloading on Mac
within 4.53e-11 mm at the released profile.
