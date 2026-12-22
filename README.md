<p align="center"><img src="logo/AgentFEM_logo.png" alt="AgentFEM logo" width="280"></p>

<h3 align="center">The First Generation of Open-Source AI-Native FEM</h3>

# AgentFEM

[![Test](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml/badge.svg)](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/agentfem.svg)](https://pypi.org/project/agentfem/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/agentfem.svg)](https://anaconda.org/conda-forge/agentfem)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows%20x64%20%7C%20WSL2-informational.svg)](INSTALL.md)

[![AgentFEM Technical Report (PDF)](https://img.shields.io/badge/PDF-AgentFEM_Technical_Report-245B8F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://haoming-luo.github.io/agentfem/assets/papers/agentfem_platform.pdf)

AgentFEM is an open-source finite element platform for engineers and AI agents.
One Python file, `case.py`, describes the model, loads, analysis steps and
checks. Each run saves its results and verification records in a separate folder.

**[New in 0.5.6](https://haoming-luo.github.io/agentfem/release_056/)** ·
AgentFEM runs natively on Windows x64 without WSL. The same project runs
on Linux and macOS.

[Install](#install) · [First model](#run-your-first-model) · [Examples](#release-examples) · [Documentation](https://haoming-luo.github.io/agentfem/) · [中文快速入门](docs/get_started/zh.md)

## Install with an AI agent

Copy this prompt into an agent that can run commands on your computer.

```text
Install AgentFEM using https://haoming-luo.github.io/agentfem/agentfem.json
Reuse a compatible environment if available. For a new Windows x64 install,
use native Conda. Run the health check and report the version, environment
path and solver readiness. Stop before creating a project.
```

To use the Tsinghua University (TUNA) mirror, add **“Use the mirror channel.”**
To use conda-forge directly, add **“No mirror.”**

## Why AgentFEM

- **Readable models.** Review the geometry, materials and boundary conditions
  in the same Python code your agent runs.
- **Traceable results.** Inspect convergence, saved fields and verification
  checks alongside the model that produced them.
- **Reusable studies.** Run a single case, sweep parameters or build a
  dataset for surrogate modeling with the same model definition.
- **Extensible physics.** Add a constitutive law or work directly with UFL,
  DOLFINx and PETSc when you need more control.

[AI in finite element analysis](https://lab.haoming-luo.com/ai-finite-element/):
compare an agent running a solver, a neural operator predicting displacement,
and a material model learning from loading history.

[Browser demos, datasets and models](https://lab.haoming-luo.com/open-science/) ·
[Six classroom exercises](https://lab.haoming-luo.com/learn/en.html)
([Chinese](https://lab.haoming-luo.com/learn/) · [French](https://lab.haoming-luo.com/learn/fr.html))

## Install

### Windows x64

One Conda package installs Python 3.13, the serial solver, precompiled
forms and the viewer. No compiler or WSL is required.

**New to Conda?** Follow the [Windows setup guide](docs/windows_agent_installation.md#native-windows-conda).
For distributed MPI or PETSc on Windows, use [WSL2](INSTALL.md#windows).

With Micromamba installed, run this in PowerShell if `agentfem-env` is unused.

```powershell
micromamba create -n agentfem-env --no-rc --override-channels -c conda-forge agentfem
```

For TUNA, replace `conda-forge` with
`https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge`.
If your channel has no native build yet, keep your existing environment.

<details>
<summary><strong>Check the Windows installation without activating it</strong></summary>

Run this in PowerShell after installation. Keep the window open for the
[first model](#run-your-first-model).

```powershell
$envs = (micromamba --no-rc env list --json | ConvertFrom-Json).envs
$paths = @($envs | Where-Object { (Split-Path $_ -Leaf) -eq 'agentfem-env' })
if ($LASTEXITCODE -ne 0 -or $paths.Count -ne 1) { throw "Check the environment path" }
$prefix = $paths[0]
& (Join-Path $prefix 'agentfem.cmd') doctor --json
if ($LASTEXITCODE -ne 0) { throw "Readiness check failed" }
```

Look for `solver_ready: true` and `native Windows` in the report.

</details>

### Linux, macOS and WSL2

In a [Miniforge](https://github.com/conda-forge/miniforge#download) terminal,
install AgentFEM and its numerical tools together:

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

For an existing environment, follow the [upgrade notes](INSTALL.md#upgrading-an-existing-environment).

On WSL2 only, protect your projects and results once:

```bash
agentfem workspace --protect
```

<details>
<summary><strong>TUNA mirror · Linux / macOS / WSL2</strong></summary>

Use one source for the whole installation. This command leaves your global
Conda configuration unchanged.

```bash
mamba create -n agentfem-env --no-rc --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

The mirror carries byte-identical conda artifacts for synchronized releases
but may briefly lag a new release. See the [installation notes](INSTALL.md)
for verification, fallback, and cache-refresh commands.

</details>

### Existing FEniCSx environment: PyPI

Use pip only if this environment already has compatible DOLFINx, PETSc and
the [runtime dependencies](INSTALL.md). Otherwise use the conda command above.

```bash
python -m pip install --no-deps agentfem
agentfem doctor
```

In mainland China, the same Python package is also available from the TUNA
PyPI mirror; use that route only inside an already compatible FEniCSx/PETSc
environment.

See [`INSTALL.md`](INSTALL.md) for platform and MPI details, or the
[runtime guide](docs/runtime_installers.md) for Preview installation and
integrity checks. Offline bundles are an alternative only when the chosen
release lists a matching artifact; the online route above is always the
starting point for this guide.

<details>
<summary><strong>Optional integrations</strong></summary>

Additional capabilities stay separate from the standard installation:

```bash
python -m pip install 'agentfem[mesh-formats]'   # Abaqus/NASTRAN meshes
python -m pip install 'agentfem[visualization]'  # ParaView-ready helpers
python -m pip install 'agentfem[ml]'             # PyTorch adapters
```

</details>

Gmsh is installed by default but remains optional to use and separately GPL
licensed. Its code is not contained in the Apache-2.0 Python package; the
recommended offline Complete runtime may
aggregate it with its license and corresponding source for a one-click
CAD-to-mesh workflow.

Optional anonymous reliability telemetry is **off by default**. AgentFEM does
not collect, queue, or upload CLI usage unless the user explicitly enables it
with `agentfem telemetry basic`; `agentfem telemetry off` revokes consent and
deletes unsent events. See the
[feedback and privacy contract](docs/feedback_and_privacy.md).

## Run Your First Model

Start in a writable project directory. Choose the commands for your platform.

**Windows PowerShell** · Use `$prefix` from the Windows health check above,
or set it to the installed environment directory. For subsequent examples,
replace `agentfem` with `& $afm` in this PowerShell session.

```powershell
$afm = Join-Path $prefix 'agentfem.cmd'
& $afm init beam --template static-solid
if ($LASTEXITCODE -ne 0) { throw "Could not create the beam project" }
Set-Location -LiteralPath .\beam
& $afm run --name baseline
```

**Linux, macOS and WSL2** · Use the activated environment. On WSL2, start
in `~/AgentFEMProjects`.

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

The model is a 2D plane-strain cantilever. The left edge is fixed and the
right edge carries a downward traction of 1 MPa. The summary reports
`displacement_max_abs`, the largest absolute displacement component in metres.

**Check the physics.** In `case.py`, change the vertical traction in
`model.traction` from `-1.0e6` to `-5.0e5` Pa. Run the [same model again](docs/get_started/index.md#view-and-change-the-result).
The displacement should halve.

<details>
<summary><strong>View the cantilever model in Python</strong></summary>

```python
from agentfem import constitutive, fields, mesh, models, project, studies, units

run = project.current_run()
study = studies.static_solid(dimension=2, assumption="plane_strain")
domain = mesh.rectangle((0.0, 0.0), (1.0, 0.2), (20, 4))
model = models.create(study=study, mesh=domain, name="cantilever", units=units.si())
u = model.field(fields.displacement(domain, degree=1))
model.material(constitutive.isotropic_elastic(young=210e9, poisson=0.30, density=7800.0))

left = mesh.face(domain, axis="x", value=0.0, name="left", tag=1)
right = mesh.face(domain, axis="x", value=1.0, name="right", tag=2)
model.clamp(u, on=left)
model.traction((0.0, -1.0e6), on=right)
model.check()

step = model.step(target=u, name="static_load", output=run.artifact("fields.xdmf"))
result = step.solve_result()
result.add_dof_statistics(u, prefix="displacement", unit="m")
run.publish(result, comm=domain.comm)
```

</details>

Each run gets a new result folder. Use `agentfem check`
to check edits without solving, `agentfem runs` to find earlier runs and
`agentfem show latest` to reopen the latest summary. `agentfem verify` checks
saved file integrity, not physical accuracy. See the [project guide](docs/getting_started.md)
for MPI, machine-readable results and running `case.py` directly.

## What Works Today

| Area | Available workflow |
| --- | --- |
| Solid mechanics | Linear and thermoelastic statics; Neo-Hookean and Mooney--Rivlin finite strain; stateful 3D J2 plasticity |
| Heat transfer | Steady conduction and implicit transient heat transfer |
| Dynamics and vibration | Newmark and generalized-alpha dynamics; central-difference explicit dynamics; engineering linear modal and direct harmonic procedures |
| Time-dependent materials | Global power-law creep and generalized-Maxwell relaxation plus material-point Arrhenius, Kachanov--Rabotnov, Sinh, and fatigue assessment tools; generalized-Maxwell harmonic coupling remains experimental |
| Fracture interfaces | Fixed-path cohesive interfaces, cyclic cohesive fatigue, mixed-mode driving, cycle jump, rollback, and restart; advanced routes remain experimental |
| Meshes and constraints | Structured/XDMF meshes, Gmsh, optional meshio, reviewed Abaqus project migration, direct C3D10H import, equation constraints, and distributed periodic workflows |
| Results and automation | Unified fields and histories, progress, checkpoints, Golden benchmarks, campaigns, scientific datasets, surrogate validation, and FEM fallback |
| External PDE breadth | One public, case-independent adapter executes all 645 cases across all 11 PDEAgent-Bench families; every family exceeds 60% and the local fixed-solver snapshot passes 558 official accuracy/time gates ([method and evidence](docs/pdeagent_bench.md)) |

AgentFEM records capability maturity explicitly. A working material-point law,
an integrated global solver, and an externally verified analysis are different
levels of evidence; the software does not silently treat them as equivalent.
See the [capability and verification guide](docs/scientific_verification.md)
for the detailed scope.

## Release Examples

- [Static elasticity](examples/static_elasticity_2d.py) — the readable beginner
  workflow.
- [NAFEMS LE10 3D elasticity](examples/nafems_le10_3d.py) — a public curved-
  solid pressure benchmark with stress, displacement, force, energy, and MPI
  evidence.
- [Transient heat transfer](examples/transient_heat_2d.py) — implicit time
  integration, progress, and field output.
- [Modal cantilever](examples/modal_cantilever_2d.py) — linear natural
  frequencies, mass-normalized mode fields, residuals, orthogonality, and MPI
  evidence.
- [NAFEMS R0016 Test 5H direct harmonic response](docs/release_0.3.3.md#nafems-r0016-test-5h-evidence)
  — a public forced-vibration comparison for the provider-neutral
  `K/M/C/K_loss/F` procedure.
- [Wave propagation with an inclusion](examples/wave_packet_inclusion_2d.py) —
  dynamic fields, source amplitude, and boundary models.
- [Abaqus C3D10H periodic cell](examples/abaqus_c3d10h_periodic_cell/) — direct
  mesh/equation import, quasi-incompressible hyperelasticity, and homogenized
  response.
- [J2 plasticity](examples/j2_plasticity_3d.py) and
  [global creep](examples/implicit_creep_relaxation_3d.py) — stateful nonlinear
  material workflows with cutback and restart.
- [Simulation-to-surrogate campaign](examples/static_elasticity_surrogate_campaign.py)
  — accepted FEM data, surrogate validation, applicability guard, and FEM
  fallback.

Find more runnable models in [`examples/`](examples/) and on
the [documentation site](https://haoming-luo.github.io/agentfem/).

## Open and Extensible

AgentFEM has three visible layers:

```text
Engineering workflow
    -> FEM operators, constitutive laws, constraints and outputs
        -> DOLFINx with native serial solvers or PETSc and MPI
```

The same model API serves both backends. Use the native Windows solver for
serial analysis and the PETSc environment for distributed MPI or custom forms
that require runtime compilation.

Connect a custom learning model through the `model.step(target=spec, executor=...)`
boundary. The optional
[AgentFEM-Learning](https://github.com/haoming-luo/agentfem-learning)
companion provides maintained providers, examples, and benchmark evidence for
selected scientific-learning methods; it is not required to use a user's own
model.

## Documentation

- [Getting started](docs/getting_started.md)
- [Standard modeling workflow](WORKFLOW.md)
- [Engineering concepts](CONCEPTS.md)
- [Scientific functions and theory](docs/reference/scientific_function_reference.md)
- [Results, campaigns, and learning](docs/results_and_campaigns.md)
- [AI-native learning contracts](docs/ai_native_learning.md)
- [AI-agent guide](AGENT_GUIDE.md)
- [MCP connection for compatible agents](docs/agents/mcp.md)
- [Roadmap and release gates](docs/product_roadmap.md)

The complete user and scientific reference is available at
[haoming-luo.github.io/agentfem](https://haoming-luo.github.io/agentfem/).

## Support the Project

If AgentFEM helps, one explicit command can Star the project through an
existing GitHub CLI login:

```bash
agentfem support --star
```

It never runs automatically. You can also visit
[GitHub](https://github.com/haoming-luo/agentfem) directly. Have a question or
a result to show? Visit [Q&A](https://github.com/haoming-luo/agentfem/discussions/categories/q-a)
or [Show and tell](https://github.com/haoming-luo/agentfem/discussions/categories/show-and-tell).

## Citation

Please cite the AgentFEM version used. GitHub's **Cite this repository** uses
[`CITATION.cff`](CITATION.cff).

```bibtex
@software{luo2026agentfem050,
  author  = {Luo, Haoming},
  title   = {AgentFEM},
  year    = {2026},
  version = {0.5.6},
  url     = {https://github.com/haoming-luo/agentfem/releases/tag/v0.5.6}
}
```

For architecture and methodology, also cite the
[AgentFEM Technical Report](https://haoming-luo.github.io/agentfem/publications/agentfem-platform/)
([PDF](https://haoming-luo.github.io/agentfem/assets/papers/agentfem_platform.pdf)).

```bibtex
@techreport{luo2026agentfem,
  author      = {Luo, Haoming},
  title       = {AgentFEM: An AI-Native Open-Source Platform for
                 Finite-Element Computing},
  institution = {AgentFEM},
  year        = {2026},
  month       = {August},
  doi         = {10.5281/zenodo.22847132},
  url         = {https://doi.org/10.5281/zenodo.22847132}
}
```

## Author

Haoming Luo initiated AgentFEM and released it as open source in July 2026. His interests include computational mechanics, materials engineering, finite-element simulation, and AI-assisted scientific computing. He is currently with Xi’an TPRI, with education and research experience at NWPU, INSA Lyon, and École Polytechnique.

The project is also motivated by engineering needs in materials evaluation,
defect inspection, and simulation analysis for power-generation equipment.

## License

AgentFEM is available under the [Apache License 2.0](LICENSE). It can be used,
modified, and extended in research, education, and commercial products under
the terms of that license.
