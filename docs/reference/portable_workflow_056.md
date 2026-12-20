# Windows setup and returned results · 0.5.6 development

This is a test route for the [portable project plan](../portable_projects.md).
Follow [platform support](../platform_support.md) for released software.
The development wheel in the pinned build still carries the 0.5.5 version.
Identify it by the source run and artifact digest, never by that version alone.

## Two separate actions

1. **Install.** Extract a verified `native-install-candidate` artifact on Windows
   x64. Double-click `Install-AgentFEM.cmd`, or use the PowerShell command below.
   The standard kit downloads a locked runtime on first use. Expect a path and a ready scope.
   Stop there for an installation request. No project is created or solved.
2. **Use an existing project or choose an example.** Invoke the printed
   `agentfem.cmd` path directly. Keep the same `case.py`, CLI options and result
   files on every host. The current serial float64 pack covers selected steady and
   transient heat operators and first- and second-order plane and solid elasticity. Read the groups in
   `doctor --json` under `required.precompiled_forms.scopes`. The legacy
   singular field describes only the original heat group. Keep unsupported studies on a capable host.

From PowerShell in the extracted kit, the default setup and an explicit health
check are:

```powershell
$root = Join-Path $env:USERPROFILE 'AF056'
.\Install-AgentFEM.cmd -Root $root
if ($LASTEXITCODE -ne 0) { throw 'Installation did not complete' }
$af = Join-Path $root 'agentfem.cmd'
& $af doctor --json
```

Double-click and the no-argument CMD entry pause to keep diagnostics visible.
For unattended use, set `$root = "D:\check\af"` and pass it explicitly
with `.\Install-AgentFEM.cmd -Root $root`. Use a short, writable directory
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

Repair creates a new prefix. The installer checks the new launcher and forms
before replacing the active launcher. It keeps older generations and the cache
on disk. Move **projects and result files**, never copy the environment to
another machine. A local checksum manifest detects damage. Only a trusted
external ZIP digest authenticates the expected package bytes.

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

The sender's installation kit does not bundle the optional interactive viewer.
Opening a run leaves it unchanged. Explicit exports require a writable location.
A successful seal check establishes file integrity. Compare physical values
against an independent solution separately.

## Repeat the independent acceptance

The [A workflow](../../.github/workflows/windows-portable-acceptance.yml)
consumes one successful, same-repository native-forms build. The current heat and elasticity source
is [run 50573136626](https://github.com/haoming-luo/agentfem/actions/runs/50573136626) at `fc67175d`.
CI artifacts expire. For a later build supply a fresh trusted
`windows-q1-inputs` artifact ID on dispatch where the workflow is available,
or refresh the branch pin. A missing or expired input stops preparation.

Windows PowerShell 5.1 and PowerShell 7 each install with inherited Python,
MPI and mamba interference, check repeat installation, then explicitly run
the unchanged steady-heat and static-solid templates. Each job damages a copy of the package,
checks that the working launcher survives, removes an installed form to test
rejection, restores it, and rebuilds offline. A second run must leave the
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
verification to fail. The named-run check reads a selected frame. Use the full numerical comparison below for histories. It also accepts a named `result.json` with `--case-sha256`,
`--seal` and an optional `--field`.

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
.\Install-AgentFEM.cmd -Root $root -Channel tuna
.\Install-AgentFEM.cmd -Root $root -Channel tuna -Offline -Repair
```

For the second command use the same installation and populated cache.
Packaging accepts a `--seed` directory of original locked archives. A
packager must authenticate them before inclusion. The workflow pins SHA-256
for the two archives absent on TUNA at freeze time. The packager checks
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
on these hosts is `%USERPROFILE%\AF056`. The installer leaves the registry
alone. Existing projects retain their own locations. Use the launcher path
printed by setup. Keep separate local caches for conda-forge and TUNA.

The packaging host also supplies the matching Visual C++ runtime and license
for the bootstrap executable. The test kit carries three original archives.
For the current 221-package lock that leaves 218 downloads on a new machine.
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
.\Install-AgentFEM.cmd -Root "$env:USERPROFILE\AF056" -Offline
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

The same 31 providers across nine analysis categories were registered in the
two installations. Installed CLI results on the seven matching template hashes:

| Template | Mac PETSc | Windows native |
| --- | --- | --- |
| steady-heat, heat-campaign, static-solid, static-results | Verified | Verified |
| dynamic-results, structural-dynamics | Verified | Missing compiled form during execution |
| nonlinear-results | Verified | Missing petsc4py during execution |

`--require` protects the four verified templates against regression or removal.
Keep `--require-all` as the full-template gate. The two dynamic examples share
a failure code. Diagnose the required operators before adding a kernel.
Consult the [B dependency review](https://github.com/haoming-luo/agentfem/blob/33a6cd6c/docs/reference/portable_solver_boundaries.md)
for the shared numerical work. Promote each analysis family with an independent
benchmark and numerical comparison, including its critical outputs, failure and
restart behavior. Template counts alone cannot certify contact, material history,
buckling, modal response or explicitly requested solver features.

### First blockers beyond the templates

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
[installed-project baseline](../../evidence/installed_projects/2026-12-11-macos.json)
using the existing project checks individually. All 23 passed run identity,
verification, archive location, cell and frame counts, and finite values
across 93 frames and 468 arrays. Draw-bend stops at 0.125 mm. The three
additional shell projects belong to the separate 26-project diagnostic.
Neither the 23-project baseline nor the B Windows wheel was rewritten.
