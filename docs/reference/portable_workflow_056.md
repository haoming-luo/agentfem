# Windows setup and returned results · 0.5.6 development

This is a test route for the [portable project plan](../portable_projects.md).
Follow [platform support](../platform_support.md) for released software.
The development wheel in the pinned build still carries the 0.5.5 version.
Identify it by the source run and artifact digest, never by that version alone.

## Two separate actions

1. **Install.** Extract a verified `native-install-candidate` artifact on Windows
   x64. Double-click `Install-AgentFEM.cmd`, or use the PowerShell command below.
   The first install downloads a locked runtime. Expect a path and a ready scope.
   Stop there for an installation request. No project is created or solved.
2. **Use an existing project or choose an example.** Invoke the printed
   `agentfem.cmd` path directly. Keep the same `case.py`, CLI options and result
   files on every host. This candidate admits serial float64 steady heat with
   the packaged Q1 convection forms. Keep unsupported studies on a capable host.

From PowerShell in the extracted kit, the default setup and an explicit health
check are:

```powershell
.\Install-AgentFEM.cmd
if ($LASTEXITCODE -ne 0) { throw 'Installation did not complete' }
$af = Join-Path $env:LOCALAPPDATA 'AgentFEM-Q1\agentfem.cmd'
& $af doctor --json
```

Double-click and the no-argument CMD entry pause to keep diagnostics visible.
For unattended use, pass an explicit destination, for example
`.\Install-AgentFEM.cmd -Root D:\check\af`. Use a short, writable directory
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
consumes one successful, same-repository native-forms build. The pinned source
is [run 50568306943](https://github.com/haoming-luo/agentfem/actions/runs/50568306943).
CI artifacts expire. For a later build supply a fresh trusted
`windows-q1-inputs` artifact ID on dispatch where the workflow is available,
or refresh the branch pin. A missing or expired input stops preparation.

Windows PowerShell 5.1 and PowerShell 7 each install with inherited Python,
MPI and mamba interference, check repeat installation, then explicitly run
the unchanged steady-heat template. Each job damages a copy of the package,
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
node and compares the viewer range against the stored scalar field. It
rejects case execution and solver imports during reading. It compares
directory snapshots, then corrupts only the temporary HDF5 copy and requires
verification to fail. The current check targets one nodal scalar and one HDF5
companion. It also accepts a named `result.json` with `--case-sha256`,
`--seal` and an optional `--field`.

## Observations from the Q1 candidate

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

Still required before any change to platform support: an ordinary Windows 11
account without SDK, toolchain, WSL or prior Python, including the default
user directory and local script policy. Repeat a solve with networking
physically disabled. The offline repair check uses package manager offline
mode and a warm cache. The TUNA route has not been tested on a live mirror.
