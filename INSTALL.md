# Install AgentFEM

| Where you run | Installation |
| --- | --- |
| Windows x64 | [Native Conda](#native-windows-conda) · one package, serial solver and viewer |
| Linux or macOS | [Conda with PETSc and MPI](#recommended-environment) |
| WSL2 | [Ubuntu](#windows) · use this route for a Linux runtime on Windows |

Already have a compatible environment? Run `agentfem doctor --json` there.
Report the version, environment and readiness. Run an [example](#smoke-test)
only on request. Keep the selected channel for the entire installation.
If a download fails, check the failing package and source before retrying.

## Native Windows Conda

**Windows x64, starting with 0.5.6.** [Open the PowerShell instructions](docs/windows_agent_installation.md#native-windows-conda)
for a new PC or an existing manager. Choose conda-forge or its TUNA mirror.
Conda selects Python 3.13, the solver and the viewer. No separate AgentFEM
installer, compiler, WSL or GitHub checkout is needed.

[Agent installation prompt](docs/get_started/index.md#let-your-agent-install-it) · [中文快速入门](docs/get_started/zh.md)

Use `agentfem.cmd` from the installed environment. Keep any existing
installation if the selected channel has not yet synced the Windows build.
The remaining environment commands are for Linux, macOS and WSL2.

## Linux, macOS and WSL2

Reuse a working FEniCSx environment or install the complete stack from
one source. See [getting started](https://haoming-luo.github.io/agentfem/get_started/)
and the [agent manifest](https://haoming-luo.github.io/agentfem/agentfem.json).
Optional [offline bundles](docs/runtime_installers.md) require a matching release.

### Cloud workspaces and environment storage

Keep Miniforge, the numerical environment, package cache and JIT cache on a
writable filesystem that supports symbolic links. A cloud workspace backed by
object storage (for example ossfs2) may allow normal files yet reject links with
`Operation not supported`; do not place the environment there. Inspect the actual
mount and test its capabilities rather than rejecting every FUSE/network mount.
Keep exported project data in the workspace as needed. Use a persistent local
directory if the cloud service provides one; `/tmp` may be temporary or cleared.
The source setup helper checks the target filesystem before a new package
transaction; a plan-only invocation does not write a probe.

On bare Ubuntu, `externally-managed-environment` or missing `ensurepip` is a
reason to take the recommended isolated conda route, not to force a user/system
pip install with `--break-system-packages`. If an earlier attempt changed a
shared environment, record the actual changes and inspect its dependency state;
uninstalling a conflicting NumPy version does not prove that the original
applications have been restored. Do not bulk-uninstall scientific packages
without establishing which installation owns them.

## Recommended Environment

Use an existing conda/mamba environment manager, or install
[Miniforge](https://github.com/conda-forge/miniforge#download) first.

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

This installs AgentFEM, the compatible FEniCSx/PETSc/MPI foundation, SciPy,
Matplotlib and Gmsh in one environment. No extra request for plotting or
meshing tools is needed. Conda's `matplotlib-base` provides Matplotlib without
requiring a desktop GUI toolkit; batch plots work on headless Linux/WSL.
Gmsh remains optional to use: solving an existing mesh does not import it.

Once the environment check passes, installation is complete. On WSL, also
prepare the persistent workspace described below. An agent should report
the version, environment location and readiness, then ask whether you want
to try a first example. No simulation is required to finish installation.

The explicit Python and DOLFINx versions are the current release-tested
runtime contract. They also prevent an older solver stack from being selected
from a stale package index.

<a id="mirror-channel--镜像通道"></a>

## Mirror Channel

When the user asks to "use the mirror channel", or the default source is
unreachable and mirrors have not been ruled out, use one mirror for the compiled
numerical stack. Do not infer the route from an IP address or VPN. This one-shot
command uses TUNA and leaves the user's global conda configuration unchanged:

```bash
env -u CONDARC -u MAMBARC -u MAMBA_JSON mamba create -n agentfem-env --no-rc --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

The commands with `--no-rc` target Mamba 2.x and Micromamba. Mamba 1.x uses
Conda's older CLI; the source helper detects its version and omits native-only
options. For a direct legacy/no-Mamba route, use the Conda equivalent below
without upgrading the base. Recent Conda uses its libmamba solver; older classic
solvers can be slower. See the [official CLI changes](https://mamba.readthedocs.io/en/latest/developer_zone/changes-2.0.html).

Conda does not accept Mamba's `--no-rc` option:

```bash
conda create -n agentfem-env --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
```

For WSL2, run the Unix commands inside Ubuntu.

With an existing `micromamba`, use the same package/channel arguments, preferably
with an explicit environment path. Its root prefix is separate from the target
environment. `--no-rc` conflicts with explicitly supplied `CONDARC`/`MAMBARC` on
some versions; `MAMBA_JSON` can add manager output after the child JSON.
Remove these for this command only, keeping proxy/TLS settings:

```bash
env -u CONDARC -u MAMBARC -u MAMBA_JSON micromamba create -p "$HOME/agentfem-env" --no-rc --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
env -u CONDARC -u MAMBARC -u MAMBA_JSON micromamba --no-rc --json=false run -p "$HOME/agentfem-env" agentfem doctor --json
```

Use the installed manager's absolute path when it is not on PATH. `run --prefix`
does not need shell activation and works across separate agent tool calls.
The manager-level `--json=false` leaves the child's `--json` intact and prevents
Mamba 2.x from appending its own log record to the health-check result.
For an old Conda classic solver, prefer a working fast manager or the official
Miniforge bootstrap rather than adding a second solver into the user's base.
Linux cloud accounts may already be root; install only into a separate prefix.
WSL should use its ordinary Linux account. Capture the package command's real
exit status, not a later `echo`, before reporting completion.

Before installing, the synchronized package can be checked without creating
an environment:

```bash
conda search --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  agentfem
```

For a reproducible run, pin the reviewed AgentFEM version with
`agentfem=VERSION`, and retain the resulting environment specification with the
simulation evidence. When a newly published version is not yet visible, run
`conda clean -i` and query again after the mirror has synchronized. Do not mix
several conda mirrors or combine `defaults` and `conda-forge` packages in this
environment; PETSc, MPI, HDF5, and DOLFINx should be resolved as one stack.

Distinguish the conda-forge publication from mirror synchronization by checking
the selected channel, not a truncated PyPI index page. If the user requested a
specific version that is unavailable, report the actual versions. Wait/recheck
or use the existing-runtime PyPI route below with that choice made explicit;
do not silently install an older version or add `pkgs/main` to fill the gap.

The TUNA PyPI mirror is appropriate only when a compatible FEniCSx/PETSc
environment already exists:

```bash
python -m pip install --no-deps \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  agentfem
agentfem doctor
```

PyPI does not provision DOLFINx or PETSc for AgentFEM. A bare pip install is
therefore not the recommended first installation on any platform.
For this route first satisfy the package's declared runtime dependencies with
the selected conda-forge channel. `--no-deps` then installs AgentFEM itself
without replacing NumPy, MPI or HDF5 binaries. If pip says it is already installed
but imports come from a shared directory, inspect `PYTHONPATH`, user-site,
`.pth` and `sitecustomize` first; do not make `--ignore-installed` a default.
Use the environment's Python and confirm both its executable and the imported
AgentFEM directory. Source-development installs can intentionally be external;
they are distinct from accepting a new independent environment.
For an explicitly requested newer release, replace `agentfem` in that pip
command with `agentfem==VERSION` using the published version, or use `--upgrade`
when latest was requested. A plain pip install can retain an existing release;
check the actual imported version afterward.

### Persistent project storage on WSL

When this environment is inside WSL, establish a durable project workspace:

```bash
agentfem workspace --protect
```

This keeps the familiar `~/AgentFEMProjects` path while storing its project
inputs, results, and checkpoints in Windows `Documents\AgentFEMProjects`.
Mamba upgrades then replace packages without owning project data, and removing
the WSL distribution cannot silently remove the protected workspace.

## PyPI and Source Development

PyPI remains available when AgentFEM needs to be installed into an existing
compatible FEniCSx environment:

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 mpich mpi4py petsc4py h5py \
  c-compiler cxx-compiler scipy matplotlib-base gmsh python-gmsh
mamba activate agentfem-env
```

```bash
python -m pip install --no-deps agentfem
```

For source development, install from the repository root:

```bash
python -m pip install -e .
```

Starting with 0.6.1, Unix Conda builds include native kernels for the
matching Python and processor. The same install command selects them.
The earlier Unix `noarch` package uses reference implementations.
Keep the MPI launcher and libraries in the same environment.

## Windows

The steps below apply **only to WSL2**. For native Windows use
[Native Windows Conda](#native-windows-conda).

**WSL → Ubuntu → AgentFEM. No GitHub clone or AgentFEM installer is required.**
Already have working Ubuntu/WSL2? Skip straight to the
[mirror environment command](#mirror-channel) and readiness check.

For a new machine using the domestic mirror route:

1. **Prepare WSL.** Let your agent inspect and do the authorised work.
   If it cannot obtain administrator permission, open Terminal (Administrator)
   and run the command below. Restart only if Windows asks.
2. **Add Ubuntu from TUNA.** Use the
   [checked, copy-safe image import](docs/windows_agent_installation.md#2-add-ubuntu-from-the-mirror-only-if-absent).
   This avoids the GitHub-hosted distribution-list download. The agent can
   prepare a normal account automatically; no shared password or daily root use.
3. **Install and verify.** Reuse/install Linux Miniforge from its verified
   [TUNA mirror](https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/),
   use the single-channel command above, then `agentfem doctor` and
   `agentfem workspace --protect`. Report readiness: installation is complete.

```powershell
wsl --install --no-distribution --web-download
```

For the Ubuntu import and mirror setup, follow the
[WSL2 guide](docs/windows_agent_installation.md#wsl2-installation).

`--web-download` is a non-Store option, not a domestic mirror or a speed
guarantee. If its download fails, the Store platform route is
`wsl --install --no-distribution`. A denied permission or restart request is
not a reason to try another launcher. Standard `wsl --install` normally
installs Ubuntu; `--no-distribution` intentionally leaves that to the mirror.
Do not repeatedly retry `wsl --install -d Ubuntu` after metadata timeouts.
An installed Store App alone does not prove a registered, working WSL2 distro.

Existing environments are reused, not overwritten. A Store/bundle account
prompt stays private; imported Ubuntu can use automated non-root preparation.
Do not remove a distribution to repair an installation. Check
`agentfem workspace --json` before any planned removal; its
`protected_from_distribution_removal` must be true, and other Linux-only data
must also be backed up.

### Optional tools, not prerequisites

Already have a compatible published Complete Runtime ZIP? Extract it fully and
open `Install-AgentFEM.cmd`; it supplies its own Linux image, so do not also
download Ubuntu. Already have a trusted source checkout? Its
`packaging/runtime/setup_environment.py --channel tuna` can plan the Linux
environment and `--apply --json` can install/verify it with logs.
Neither a source checkout nor an offline bundle is required for ordinary users.
See the [optional installer reference](docs/windows_installer_reference.md)
for status, interrupted installs and explicit recovery.

The [Windows field reports](https://github.com/haoming-luo/agentfem/discussions/3)
record successful mirror installs. Package versions and mirror synchronization
change; query the selected channel rather than assuming an old report's
version is current. A successful basic solve on an older version does not
establish compatibility with a project requiring newer APIs.

Use WSL2 for explicit PETSc requests or distributed MPI. Native Windows runs serially.

## Smoke Test

**Optional: try your first model.** Installation ends after the environment
readiness check; agents should ask before creating or running an example.
If the user already requested an example, continue without asking again.
No repository clone or downloaded example is required. From a Linux/WSL
terminal (or an activated macOS environment):

```bash
agentfem init --template static-solid ~/AgentFEMProjects/install-check
agentfem check --project ~/AgentFEMProjects/install-check --json
agentfem run --project ~/AgentFEMProjects/install-check --name first-solve
agentfem verify --project ~/AgentFEMProjects/install-check --json
```

Use a new directory, or inspect and reuse your own existing check project;
do not delete a user's project to repeat the check. For non-interactive agent
tools, prefix each command with `mamba run -n agentfem-env` using the installed
Mamba executable. Shell activation in one tool call is not guaranteed to carry
over to the next. A successful `doctor` alone is not a successful finite-element
solve: report the run and verification results separately.

### Developer checks (optional)

For developers working from a repository checkout, the equivalent example is:

From the `agentfem` repository directory:

```bash
python examples/static_elasticity_2d.py
```

From the parent development directory:

```bash
python agentfem/examples/static_elasticity_2d.py
```

Expected output:

```text
Model: cantilever_model
...
Static elasticity result: .../examples_output/static_elasticity_2d.xdmf
```

For a two-rank smoke test:

```bash
agentfem mpi-run -n 2 --timeout 600 -- python examples/static_elasticity_2d.py
```

The C3D10H mixed macro-control reference currently runs in serial:

```bash
python examples/abaqus_c3d10h_periodic_cell/case.py \
  --displacement 0.20
```

Distributed, fully prescribed displacement-periodic formulations use the
separate `dolfinx_mpc` backend.

The launcher and `mpi4py` must come from the same MPI implementation. On macOS,
Homebrew Open MPI can appear before a conda MPICH launcher on `PATH`; check
`which mpiexec` and use the environment's `bin/mpiexec` when they differ.

## Upgrading an existing environment

On native Windows, reuse the recorded manager and channel. Check the
proposed changes with `micromamba update -n agentfem-env --no-rc --override-channels -c conda-forge agentfem --dry-run`.
For TUNA, substitute the original mirror URL. Apply the plan only for a
requested upgrade, then check `agentfem.cmd doctor --json` from the same prefix.

On Linux, macOS or WSL2, keep the original source. For a conda-forge
environment, preview with `mamba update -n agentfem-env --override-channels -c conda-forge agentfem --dry-run`.
For TUNA use the [mirror settings](#mirror-channel) instead. Record the
previous version and review dependency changes before applying the plan.

Run `agentfem doctor --json` in that environment. Check the actual
`execution.runtime_version`, `solver_ready` and `execution.accelerators`.
Starting with 0.6.1 on Unix Conda, expect four verified modules. If an
upgrade is unavailable, keep the working installation. If a module fails
verification, close existing workers and check the reported paths. Restore
the previous version with the same manager and source, or test a clean
environment alongside it. Keep projects outside the environment. Avoid
copying shared libraries or overlaying a wheel on the Conda package.

SciPy is required by the solver. Matplotlib and Gmsh are standard
installation defaults, not prerequisites for every individual solve. If an
older installation lacks them, add `scipy matplotlib-base gmsh python-gmsh`
with that environment's conda/mamba/micromamba manager and recorded channel.
Do not recreate a working environment or replace its MPI/PETSc stack blindly.

Published 0.4.4 omitted SciPy from its required Python metadata. Environments
without SciPy could therefore pass the old `doctor` and fail on the first
solve after a pip upgrade. The corrected metadata applies to subsequent
packages, not to existing 0.4.4 artifacts. Confirm environment readiness after
upgrading. To accept an upgrade for an existing simulation, offer a small known
project regression: `check --runtime → run → verify`, comparing quantities
with the previous run. Keep previous outputs and run this only when requested.

## Additional Tools

Keep the user's chosen mirror for later optional installs. Record the choice
in a local project/agent note, not global conda/pip configuration. On the TUNA
route, for example (inspect the plan before confirming package changes):

```bash
mamba install -n agentfem-env --no-rc --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge jupyterlab
mamba run -n agentfem-env python -m pip install 'agentfem[mesh-formats]' \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

Respect the project's AgentFEM version pin when selecting extras. Pip extras
are for an existing compatible solver environment, not a substitute for it.

- `meshio`: `python -m pip install 'agentfem[mesh-formats]'` for external CAE
  mesh conversion, including Abaqus `.inp` and NASTRAN `.bdf/.nas` formats.
- `gmsh`: installed by default for meshing and `.msh` import; the legacy
  `agentfem[gmsh]` extra remains accepted. Gmsh is separately licensed under
  GPL-2.0-or-later with its published exception, not relicensed as Apache-2.0.
  The explicitly selected offline **Core** profile still omits Gmsh; the
  default **Complete** profile includes it and its redistribution notices.
- `dolfinx_mpc`: `python -m pip install 'agentfem[parallel-mpc]'` for
  distributed multi-point constraints. Its minor version must match DOLFINx.
- `mkdocs`, `mkdocs-material`, `pymdown-extensions`: documentation site.
- `jupyterlab`, `ipykernel`: notebook workflows.

`requirements.txt` records the tested MVP stack, but direct pip installation of
DOLFINx/PETSc/MPI packages may be fragile across platforms.

Inspect the actual runtime before reporting an installation issue. The report
includes the exact Python executable and imported AgentFEM directory, which
reveals when a source checkout shadows another installed release:

```python
from agentfem import platforms
print(platforms.runtime_report().format())
```
