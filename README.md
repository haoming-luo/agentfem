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
One Python file, `case.py`, describes the model, loads, analysis steps and checks.

**[New in 0.5.6](https://haoming-luo.github.io/agentfem/release_056/)** ·
Run the same project on Windows x64, macOS and Linux. Windows needs no WSL or compiler.

[Install](#install) · [First model](#run-your-first-model) · [Examples](#release-examples) · [Documentation](https://haoming-luo.github.io/agentfem/) · [中文快速入门](docs/get_started/zh.md)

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

**With an AI agent** · Copy this prompt into an agent with terminal access:

```text
Install AgentFEM using https://haoming-luo.github.io/agentfem/agentfem.json
Reuse a compatible environment if available. For a new Windows x64 install,
use native Conda. Run the health check and report the version, environment
path and solver readiness. Stop before creating a project.
```

For the TUNA mirror, add **“Use the mirror channel.”** For conda-forge directly, add **“No mirror.”**

**Manual setup**

<details>
<summary><strong>Windows x64</strong> · Native solver and viewer</summary>

If you need Micromamba, start with the [Windows setup guide](docs/windows_agent_installation.md#native-windows-conda).
If `agentfem-env` is unused, run in PowerShell:

```powershell
micromamba create -n agentfem-env --no-rc --override-channels -c conda-forge agentfem
if ($LASTEXITCODE -ne 0) { throw "Install failed" }
$envs = (micromamba --no-rc env list --json | ConvertFrom-Json).envs
$paths = @($envs | Where-Object { (Split-Path $_ -Leaf) -eq 'agentfem-env' })
if ($LASTEXITCODE -ne 0 -or $paths.Count -ne 1) { throw "Check the environment path" }
$prefix = $paths[0]
& (Join-Path $prefix 'agentfem.cmd') doctor --json
if ($LASTEXITCODE -ne 0) { throw "Readiness check failed" }
```

Check for `solver_ready: true` and `native Windows`. Keep this window open for the first model.
For PETSc or distributed MPI on Windows, use [WSL2](INSTALL.md#windows).

</details>

<details>
<summary><strong>Linux, macOS and WSL2</strong> · PETSc and MPI</summary>

In a [Miniforge](https://github.com/conda-forge/miniforge#download) terminal:

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

On WSL2, run `agentfem workspace --protect` once before creating a project.

</details>

<details>
<summary><strong>TUNA mirror</strong> · Linux, macOS, Windows and WSL2</summary>

On Windows, replace `conda-forge` in the PowerShell command with
`https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge`.
On Linux, macOS or WSL2, use:

```bash
mamba create -n agentfem-env --no-rc --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

[Check mirror availability](INSTALL.md#mirror-channel) before changing a working environment.

</details>

[Upgrade](INSTALL.md#upgrading-an-existing-environment) ·
[PyPI for existing FEniCSx environments](INSTALL.md#pypi-and-source-development) ·
[Optional tools](INSTALL.md#additional-tools)

Installation ends when the solver is ready. Run the example below only when you choose.

## Run Your First Model

Start in a writable directory. On WSL2, use `~/AgentFEMProjects`.

**Linux, macOS and WSL2** · Use the activated environment.

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

Use `$prefix` from the Windows setup above, or set it to your environment directory.

```powershell
$afm = Join-Path $prefix 'agentfem.cmd'
& $afm init beam --template static-solid
if ($LASTEXITCODE -ne 0) { throw "Could not create the beam project" }
Set-Location -LiteralPath .\beam
& $afm run --name baseline
```

</details>

The cantilever is fixed on the left. A downward traction of 1 MPa acts on the right.
On the default mesh, the largest absolute displacement component is about
**0.4274 mm**. The summary reports `displacement_max_abs` in metres.

**Try one change.** In `case.py`, halve the traction in `model.traction`
from `-1.0e6` to `-5.0e5` Pa. [Run again and view the result](docs/get_started/index.md#view-and-change-the-result).
The displacement should halve to **0.2137 mm**.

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

Each run has its own folder. `agentfem show latest` shows the latest summary.
`agentfem verify` checks file integrity, not physical accuracy.

## Release Examples

[Browser demos, datasets & models](https://lab.haoming-luo.com/open-science/) ·
Classroom exercises: [English](https://lab.haoming-luo.com/learn/en.html) ·
[中文](https://lab.haoming-luo.com/learn/) · [Français](https://lab.haoming-luo.com/learn/fr.html)

| Study | Runnable examples and references |
| --- | --- |
| Solid mechanics | [Static elasticity](examples/static_elasticity_2d.py) · [NAFEMS LE10](examples/nafems_le10_3d.py) · [Abaqus C3D10H periodic cell](examples/abaqus_c3d10h_periodic_cell/) |
| Materials | [J2 plasticity](examples/j2_plasticity_3d.py) · [Creep and relaxation](examples/implicit_creep_relaxation_3d.py) |
| Forming and fracture | [NUMISHEET ’93 draw-bend and springback](examples/numisheet93_draw_bend/) · [Mode I center crack](examples/lefm_center_crack_2d.py) |
| Heat transfer | [Transient conduction](examples/transient_heat_2d.py) |
| Dynamics | [Natural frequencies](examples/modal_cantilever_2d.py) · [Harmonic response](docs/release_0.3.3.md#nafems-r0016-test-5h-evidence) · [Wave propagation](examples/wave_packet_inclusion_2d.py) |
| Scientific learning | [From simulation to a surrogate model](examples/static_elasticity_surrogate_campaign.py) |

[All examples](examples/) · [Verification guide](docs/scientific_verification.md) · [PDEAgent-Bench results](docs/pdeagent_bench.md)

## Documentation

- **Model:** [Getting started](docs/get_started/index.md) · [Workflow](WORKFLOW.md) · [Concepts](CONCEPTS.md) · [Theory](docs/reference/scientific_function_reference.md)
- **Automate:** [Agent guide](AGENT_GUIDE.md) · [MCP](docs/agents/mcp.md) · [Results and campaigns](docs/results_and_campaigns.md)
- **Extend:** [Learning API](docs/ai_native_learning.md) · [AgentFEM-Learning](https://github.com/haoming-luo/agentfem-learning) · [Roadmap](docs/product_roadmap.md)

[Ask a question](https://github.com/haoming-luo/agentfem/discussions/categories/q-a) ·
[Share a result](https://github.com/haoming-luo/agentfem/discussions/categories/show-and-tell) ·
[Support and privacy](docs/feedback_and_privacy.md) (telemetry is off by default)

## Citation

Cite the [software version you used](CITATION.cff). For the methods, also cite the
[AgentFEM Technical Report](https://haoming-luo.github.io/agentfem/publications/agentfem-platform/)
([DOI](https://doi.org/10.5281/zenodo.22847132)).

<details>
<summary>BibTeX · AgentFEM 0.5.6 and technical report</summary>

```bibtex
@software{luo2026agentfem050,
  author  = {Luo, Haoming},
  title   = {AgentFEM},
  year    = {2026},
  version = {0.5.6},
  url     = {https://github.com/haoming-luo/agentfem/releases/tag/v0.5.6}
}
```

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

</details>

## Author

Haoming Luo initiated AgentFEM and released it as open source in July 2026. His interests include computational mechanics, materials engineering, finite-element simulation, and AI-assisted scientific computing. He is currently with Xi’an TPRI, with education and research experience at NWPU, INSA Lyon, and École Polytechnique.

The project is also motivated by engineering needs in materials evaluation,
defect inspection, and simulation analysis for power-generation equipment.

## License

[Apache 2.0](LICENSE) · [Third-party licenses, including Gmsh](docs/licensing.md)
