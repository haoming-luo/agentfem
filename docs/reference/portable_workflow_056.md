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
   files on every host. The current forms include Q1 steady heat with convection and P1/Q1
   plane elasticity, in serial float64. Read the groups in
   `doctor --json` under `required.precompiled_forms.scopes`. The legacy
   singular field describes only the original heat group. Keep unsupported studies on a capable host.

From PowerShell in the extracted kit, the default setup and an explicit health
check are:

```powershell
.\Install-AgentFEM.cmd
if ($LASTEXITCODE -ne 0) { throw 'Installation did not complete' }
$af = Join-Path $env:LOCALAPPDATA 'AgentFEM-Q1\agentfem.cmd'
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
is [run 50570817287](https://github.com/haoming-luo/agentfem/actions/runs/50570817287).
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
verification to fail. This check targets a single-frame result with scalar point or cell data and one HDF5
companion. It also accepts a named `result.json` with `--case-sha256`,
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

The [A acceptance run](https://github.com/haoming-luo/agentfem/actions/runs/50572266356)
used the same B artifact for both channels. On Windows Server 2025, first
setup took 37.5 seconds on conda-forge and 60.2 seconds on TUNA. Timings
exclude the kit transfer and the examples. The mirror supplied 219 packages
and the candidate carried the original krb5 and libjpeg-turbo builds.
Both jobs reverified the first run after offline repair. The eight returned
heat and beam runs were read on macOS. Matched heat, displacement, stress,
strain, reaction, moment and energy values had zero difference across repair.
The largest differences from the corresponding PETSc controls were
3.24e-11 K in temperature, 4.59e-16 m in displacement components and
2.75e-5 Pa in stress components.

The independent installed macOS control also ran the four mechanics and
two thermal inputs from the [B verification set](https://github.com/haoming-luo/agentfem/blob/2372e4761dfe28c8f19d9196ee23c701dcdd45f1/validation/portability/solid_verification.py).
It used a temporary combined source tree without changing either development
branch. Compare the physical coordinates, topology, units and field locations
before applying the [shared numerical limits](../portable_projects.md#numerical-admission-tests).
