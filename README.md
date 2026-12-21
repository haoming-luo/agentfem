<p align="center"><img src="logo/AgentFEM_logo.png" alt="AgentFEM logo" width="280"></p>

<h3 align="center">The First Generation of Open-Source AI-Native FEM</h3>
<p align="center"><strong>全球第一代开源 AI 原生有限元平台</strong></p>

# AgentFEM

[![Test](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml/badge.svg)](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/agentfem.svg)](https://pypi.org/project/agentfem/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/agentfem.svg)](https://anaconda.org/conda-forge/agentfem)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows%20x64%20%7C%20WSL2-informational.svg)](INSTALL.md)

[![AgentFEM Technical Report (PDF)](https://img.shields.io/badge/PDF-AgentFEM_Technical_Report-245B8F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://haoming-luo.github.io/agentfem/assets/papers/agentfem_platform.pdf)

AgentFEM is an open-source finite-element platform that turns an engineering
analysis into a readable Python workflow: define the study, model, materials,
loads, solution procedure, outputs, and verification in one place. The same
workflow can be understood and operated by researchers, scripts, IDEs, future
GUIs, and AI agents.

AgentFEM was initiated by Haoming Luo and open-sourced on GitHub in July 2026.

Its immediate goal is practical: to become a dependable and unusually usable
open-source FEM platform. Its longer-term vision is to make finite-element
simulation an accessible scientific workspace connecting engineering,
computation, data, and AI.

**Explore before installing:** [Browser demos, datasets & models](https://lab.haoming-luo.com/open-science/)
· [Six classroom exercises](https://lab.haoming-luo.com/learn/en.html)
([中文](https://lab.haoming-luo.com/learn/) · [Français](https://lab.haoming-luo.com/learn/fr.html)).
The exercises include prompts, reference results, and downloadable handouts;
running your own FEM cases requires the AgentFEM runtime below.

**[New in 0.5.6](https://haoming-luo.github.io/agentfem/release_056/)** ·
Run AgentFEM directly on Windows x64. Take the same `case.py` to a Linux
workstation or a Mac. Open the saved run on either machine.

## All You Need Is an Agent

> [!TIP]
> **Give this prompt to Codex, DS Harness, or another AI agent:**

```text
Install AgentFEM using https://haoming-luo.github.io/agentfem/agentfem.json.
Use native Conda on Windows x64. Reuse a compatible environment.
Report the version, environment path and doctor result. Stop there.
```

For the mirror, add **“走镜像通道 / use the mirror channel”**.
For conda-forge directly, add **“不走镜像 / no mirror”**.
Prefer manual setup? Continue to [Install](#install).

## Why AgentFEM

- **AI-Native FEM** — finite-element software designed from the start for
  agents to construct, operate, and automate naturally, without replacing
  deterministic mechanics and numerical computation with AI.

- **Humans and Agents, Together** — people and AI agents work through the same
  readable materials, regions, loads, solution steps, and results. AI work
  remains understandable, editable, and reusable by humans.

- **Results You Can Check** — convergence, failures, required outputs,
  benchmark comparisons, and applicability limits remain attached to the
  result instead of being separated from the simulation that produced it.

- **One Run or Thousands** — the same model can support an individual
  analysis, parameter campaigns, parallel execution, restartable studies, and
  reproducible data generation.

- **Simulation to Learning** — results can flow into scientific datasets,
  user-owned models, PyTorch, surrogate models, and high-fidelity fallback
  without rebuilding the workflow around separate glue scripts.

- **Open at Every Layer** — users can begin with a clear engineering workflow
  and still reach operators, UFL, DOLFINx, PETSc, and custom constitutive
  models whenever needed.

> **Our conviction:** Open FEM for everyone. Useful simulation within reach
> with AI. Engineering AI grounded in physical models, observations, and
> verification.

## Install

### Windows x64

> 帮我原生安装 AgentFEM，走清华镜像。装好后只报告版本、环境路径和健康检查结果。

[Start with PowerShell](docs/windows_agent_installation.md#native-windows-conda).
One Conda package brings in the serial solver, precompiled forms and viewer.
No WSL, separate AgentFEM installer or compiler is needed. With Micromamba
and an unused environment name, run in a fresh PowerShell window

```powershell
micromamba create -n agentfem-env --no-rc --override-channels -c conda-forge agentfem
if ($LASTEXITCODE -ne 0) { throw "Install failed" }
$envs = (micromamba --no-rc env list --json | ConvertFrom-Json).envs
$prefix = @($envs | Where-Object { (Split-Path $_ -Leaf) -eq 'agentfem-env' })
if ($prefix.Count -ne 1) { throw "Check the environment path" }
& (Join-Path $prefix[0] 'agentfem.cmd') doctor --json
```

For the mirror, replace `conda-forge` with
`https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge`.
If the channel is still syncing, keep your existing environment.
Use [WSL2](INSTALL.md#windows) for PETSc or distributed MPI on Windows.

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

This command includes SciPy, Matplotlib and Gmsh. For an existing environment,
retain its selected channel and follow the [upgrade notes](INSTALL.md#upgrading-an-existing-environment).

Installation ends after the environment is ready. Try the example below when
you choose; your agent should ask before creating or running it.

On WSL2 only, protect your projects and results once:

```bash
agentfem workspace --protect
```

<details>
<summary><strong>镜像通道 · Linux / macOS / WSL2</strong></summary>

If you request a mirror, or the default source is unreachable and you have
not ruled out mirrors, use the TUNA conda-forge mirror without changing your
global conda configuration. AgentFEM does not infer this choice from IP or VPN
location:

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

From a directory where you keep projects (on WSL,
`~/AgentFEMProjects` after workspace preparation):

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

The run prints key results and the file to open in ParaView. Look for
`displacement_max_abs`: the largest absolute displacement component in
metres, not a measurement at a particular point.

The generated `case.py` models a 2D plane-strain cantilever with a fixed
left edge and a downward traction of 1 MPa on the right. Here is the same
model in compact form; the command above has already solved it.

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

Edit `case.py` and run again for a new result folder. Use `agentfem check`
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

These are executable release assets with numerical contracts, not only syntax
demonstrations. More examples are indexed in [`examples/`](examples/) and on
the [documentation site](https://haoming-luo.github.io/agentfem/).

## Open and Extensible

AgentFEM has three visible layers:

```text
Engineering workflow
    -> reusable FEM operators, constitutive laws, constraints, and outputs
        -> FEniCSx / DOLFINx / PETSc / MPI numerical kernel
```

Users can stay in the concise engineering workflow or descend to operators,
UFL, DOLFINx, PETSc, and custom constitutive implementations when a research
problem needs a lower layer. This is also the extension path for user
materials, new elements, private domain modules, GUIs, and agent tools.

Learning follows the same rule. A laboratory-owned model can connect directly
through the framework-neutral `model.step(target=spec, executor=...)`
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

Haoming Luo is the initiator of AgentFEM. His interests include computational mechanics, materials engineering, finite-element simulation, and AI-assisted scientific computing. He is currently with Xi’an TPRI, with education and research experience at NWPU, INSA Lyon, and École Polytechnique.

The project is also motivated by engineering needs in materials evaluation,
defect inspection, and simulation analysis for power-generation equipment.

## License

AgentFEM is available under the [Apache License 2.0](LICENSE). It can be used,
modified, and extended in research, education, and commercial products under
the terms of that license.
