---
title: "AgentFEM platform and dependency support"
description: "Check Linux, macOS and Windows support, the recommended WSL route and optional dependency boundaries before choosing an installation."
---

# Platform and Optional-Dependency Support

## First-release support policy

AgentFEM reports platforms by executable evidence, not by whether Python can
theoretically import one package.

| Route | Support level | Evidence and boundary |
| --- | --- | --- |
| Native Linux | CI verified | Full tests, two-rank MPI, wheel and release Demo gates run on Ubuntu. |
| Native macOS | Developer verified | Maintainer development and release verification run on Apple Silicon; AgentFEM verifies the MPI launcher against `mpi4py`. |
| Windows through WSL2 | Recommended Windows route | Uses the Linux FEniCSx/PETSc/MPI stack exercised by CI. Host GUI and filesystem integration remain local setup concerns. |
| Native Windows | Experimental | [Branch qualification](reference/portable_workflow_056.md) covers seven installed templates and 26 projects on x64, including serial MUMPS and shell forming. The clean Windows 11 desktop gate is open. Use a compatible target for explicit PETSc or distributed solves. |

The current machine can produce a compact issue-report record:

```python
from agentfem import platforms

print(platforms.runtime_report().format())
```

This reports the operating-system route, Python and core-package versions,
the exact interpreter and imported AgentFEM directory, any installed-package
shadowing or stale installed-version metadata, the environment-matched MPI
launcher, and the availability of meshio, Gmsh, PyVista, PyTorch, and
`dolfinx_mpc`.

If `doctor` reports `AFM-MPI-LAUNCHER-RECOVERED`, the incompatible `PATH`
launcher has already been bypassed. Use `agentfem run --mpi N` for a project or
`agentfem mpi-run -n N -- ...` for another program. A PATH launcher from a
different MPI implementation can start ordinary processes but cannot safely
initialize the active `mpi4py` runtime. `MISMATCH` and `MISSING` are fail-closed
environment errors rather than numerical failures.

## Installed-wheel acceptance

Platform support can be recorded with the same release workflow on every
machine. From a clean checkout and a compatible FEniCSx environment:

```bash
python -m build
python -m pip install --no-deps --force-reinstall dist/*.whl
python release_gate.py --dist dist --smoke \
  --report agent-acceptance.json \
  --platform-report platform-acceptance.json
```

The platform report records the route, exact wheel hash, Python/FEniCSx/PETSc/
MPI identity, clean source commit and verified installed templates. GitHub's
manually dispatched Platform acceptance workflow produces Linux and macOS artifacts, including a
two-rank installed-wheel smoke, and aggregates them into a promotion snapshot.
These are the required 0.3 platform gates. A first clean-host WSL2 installation
and finite-element solve is recorded in
[Discussion #3](https://github.com/haoming-luo/agentfem/discussions/3). Formal
WSL2 release acceptance still requires the command below, its machine-readable
record, and two-rank MPI evidence; it is never inferred from native Linux or an
ordinary Windows runner.

Promotion evidence is candidate-specific. The audit rejects a passed record
whose AgentFEM version or source commit differs from the checkout being
promoted, and platform evidence additionally rejects a dirty source tree.
Historical acceptance records remain useful release history but cannot be
reused to promote a later candidate.

### Real WSL2 acceptance

For a hosted trial, dispatch **Platform acceptance** with the WSL2 option.
It starts Ubuntu on a Windows runner as soon as Linux passes, even if macOS
is still queued. It tests the exact Linux wheel from
the same workflow. The runner checks the kernel, both archive digests and
the checkout revision before accepting an installed two-rank solve.
This is separate from the PowerShell installer contract tests.

For a local build, follow the steps below.

From Windows PowerShell, first prove that the selected distribution is WSL2:

```powershell
wsl --list --verbose
```

Then enter that distribution, keep the checkout in its Linux filesystem,
activate the FEniCSx environment and check `agentfem workspace --json`.
If the workspace is unprotected, follow the [Windows installation
guide](windows_agent_installation.md) to protect it before acceptance.
The hosted job uses a fresh home and a separate mounted Windows directory.

```bash
bash tools/run_wsl2_acceptance.sh wsl2-acceptance
```

The script checks for a `microsoft-standard-WSL2` kernel, builds one immutable
wheel/sdist pair, runs the installed release workflows, and performs a
two-rank MPI smoke. Internally it uses the fail-closed command:

```bash
python release_gate.py --dist DIST --smoke --mpi-ranks 2 \
  --require-platform wsl2 \
  --report agent-acceptance.json \
  --platform-report platform-acceptance-wsl2.json
```

Running that command on native Linux or WSL1 is an error, so its JSON cannot
be produced by relabelling ordinary Ubuntu evidence. The resulting platform
record contains the exact wheel hash, kernel route, distribution name when
available, MPI launcher and rank count, package versions, templates and
result-provenance checks.

Downloaded platform, extension and agent-trial artifacts can be audited
together without hand-maintaining a long argument list:

```bash
python promotion_gate.py \
  --evidence-directory promotion-evidence \
  --report promotion.json --require-complete
```

## Windows recommendation

For the 0.5.6 native Conda candidate see [installation](windows_agent_installation.md#native-windows-conda).
The following instructions cover 0.5.5 on Windows.

Install WSL2 with Ubuntu, install Miniforge inside WSL, and follow
`INSTALL.md`. Then establish the same durable workspace used by the Complete
Runtime:

```bash
agentfem workspace --protect
```

The familiar `~/AgentFEMProjects` path then resolves to Windows
`Documents\AgentFEMProjects`, so project inputs, results, and checkpoints are
not owned by the replaceable WSL distribution. ParaView on Windows can open
those outputs directly. For very I/O-intensive work, advanced users may keep
recomputable scratch data in the Linux filesystem, but should publish accepted
results back to the protected workspace before upgrading or unregistering the
distribution.

The native Windows x64 gate uses serial algebra and precompiled forms.
Check solver and viewer readiness with each channel on a fresh profile
without a compiler. Exercise installed projects separately. For explicit
PETSc or distributed MPI requirements, keep a compatible Linux, WSL2
or macOS environment. Never change a requested solver during installation.

## Gmsh is an optional adapter

AgentFEM has three independent mesh routes:

1. DOLFINx structured meshes such as `mesh.rectangle(...)` require no Gmsh.
2. XDMF meshes and meshio-based Abaqus/NASTRAN conversion require no Gmsh.
3. `mesh.read_gmsh_mesh(...)` and in-memory Gmsh models require the optional
   Gmsh Python API.

Install only the route required by the model:

```bash
python -m pip install 'agentfem[mesh-formats]'
python -m pip install 'agentfem[gmsh]'
```

The Gmsh project distributes its software under GPL-2.0-or-later with a
published exception. AgentFEM does not vendor or bundle Gmsh, does not list it
as a core dependency, and loads it only at the direct-Gmsh capability
boundary. Distributors assembling a combined product remain responsible for
reviewing the licenses of every component they distribute.

Primary references:

- [FEniCSx download and installation](https://fenicsproject.org/download/)
- [DOLFINx installation dependencies](https://docs.fenicsproject.org/dolfinx/main/python/installation.html)
- [Gmsh licensing](https://gmsh.info/#Licensing)
- [Gmsh license text](https://gmsh.info/LICENSE.txt)
