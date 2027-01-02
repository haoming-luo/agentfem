<p align="center"><a href="https://agentfem.com/"><img src="logo/AgentFEM_logo.png" alt="AgentFEM logo" width="280"></a></p>

<h3 align="center">The First Generation of Open-Source AI-Native FEM</h3>

<p align="center"><a href="https://agentfem.com/">Official Website</a> · <a href="https://agentfem.com/zh/">中文官网</a></p>

# AgentFEM

[![Test](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml/badge.svg)](https://github.com/haoming-luo/agentfem/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/agentfem.svg)](https://pypi.org/project/agentfem/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/agentfem.svg)](https://anaconda.org/conda-forge/agentfem)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows%20x64%20%7C%20WSL2-informational.svg)](INSTALL.md)

[![AgentFEM Technical Report (PDF)](https://img.shields.io/badge/PDF-AgentFEM_Technical_Report-245B8F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://haoming-luo.github.io/agentfem/assets/papers/agentfem_platform.pdf)

AgentFEM is an open-source finite element platform for engineers and AI agents.
You and your agent define materials, loads, boundary conditions and analysis
steps in the same Python file, `case.py`. Each run saves its results and
checks in a separate directory.

**[Native Windows x64 since 0.5.6](https://haoming-luo.github.io/agentfem/release_056/)** ·
The solver and viewer run without WSL or a compiler. Use the same project
on Linux and macOS. [Run on a workstation and bring back the results](docs/release_060.md).

**[Inside 0.6.3 · Engineering verification](docs/release_063.md)** · Inspect the
model, change a load and check the result against an independent reference.

[Install with an agent](#install-with-an-ai-agent) · [Manual setup](#install) · [First model](#run-your-first-model) · [Examples](#release-examples) · [Documentation](https://haoming-luo.github.io/agentfem/) · [中文快速入门](docs/get_started/zh.md)

**Explore before installing** · [Replay steel springback](https://lab.haoming-luo.com/springback/?frame=71) · [Browser demos and datasets](https://lab.haoming-luo.com/open-science/) · [AI in finite element analysis](https://lab.haoming-luo.com/ai-finite-element/)

## Install with an AI agent

Give this prompt to an agent with terminal access.

```text
Install AgentFEM using https://haoming-luo.github.io/agentfem/agentfem.json
Reuse a compatible environment if available. For a new Windows x64 install,
use native Conda. Run agentfem doctor --json and report the version,
environment path and solver readiness. Stop before creating a project.
```

For the Tsinghua University (TUNA) mirror, add **“Use the mirror channel.”**
For conda-forge directly, add **“No mirror.”**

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

Already installed? Go to the [first model](#run-your-first-model).
The commands below assume `agentfem-env` is available as a new name.
Choose either conda-forge or its TUNA mirror for the entire installation.

<details>
<summary><strong>Windows x64</strong> · Native solver and viewer</summary>

If you need Micromamba or already have an environment named `agentfem-env`,
follow the [Windows setup guide](docs/windows_agent_installation.md#native-windows-conda).
Otherwise, use a fresh PowerShell window.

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

Check for `solver_ready: true` and `native Windows`. Keep this window open to reuse `$prefix`.
For PETSc or distributed MPI on Windows, use [WSL2](INSTALL.md#windows).

</details>

<details>
<summary><strong>Linux, macOS and WSL2</strong> · PETSc and MPI</summary>

Run in a [Miniforge](https://github.com/conda-forge/miniforge#download) terminal.

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

</details>

<details>
<summary><strong>TUNA mirror</strong> · Linux, macOS, Windows and WSL2</summary>

On Windows, replace `conda-forge` in the PowerShell command above with
`https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge`.
On Linux, macOS or WSL2, run the following in a Miniforge terminal.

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

On WSL2, run `agentfem workspace --protect` once before creating a project.
Installation is complete when `agentfem doctor` reports that the solver is ready.

[Upgrade](INSTALL.md#upgrading-an-existing-environment) ·
[PyPI for existing FEniCSx environments](INSTALL.md#pypi-and-source-development) ·
[Optional tools](INSTALL.md#additional-tools)

## Run Your First Model

A steel cantilever is fixed on the left. A uniform traction of 1 MPa acts
downward on the right edge. **What happens if you halve the load?**

Start in a writable directory with no existing `beam` folder. On WSL2,
use `~/AgentFEMProjects`. Choose the agent prompt or the terminal instructions.

<details>
<summary><strong>Ask your agent to run the experiment</strong></summary>

```text
Create beam from the AgentFEM static-solid template and run it as baseline.
In case.py, change only the vertical traction from -1.0e6 to -5.0e5 Pa.
Run it as trial. Read displacement_max_abs from each saved run, convert
to mm and report both run directories and the displacement ratio.
```

</details>

**Linux, macOS and WSL2** · Use the activated environment.

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

Use `$prefix` from setup, or set it to the full environment path reported by
your agent. In PowerShell, use `& $afm` in place of `agentfem` below.

```powershell
$afm = Join-Path $prefix 'agentfem.cmd'
& $afm init beam --template static-solid
if ($LASTEXITCODE -ne 0) { throw "Could not create the beam project" }
Set-Location -LiteralPath .\beam -ErrorAction Stop
& $afm run --name baseline
```

</details>

In `case.py`, change only the vertical component of
`model.traction` from `-1.0e6` to `-5.0e5` Pa. Run `agentfem run --name trial`.
Read both saved results from the `beam` directory.

```bash
agentfem show outputs/001-baseline --quantity displacement_max_abs
agentfem show outputs/002-trial --quantity displacement_max_abs
```

**Check the physics.** These are the expected values on the default mesh.

| Run | Downward traction | Largest absolute displacement component |
| --- | ---: | ---: |
| `001-baseline` | 1 MPa | 0.4274 mm |
| `002-trial` | 0.5 MPa | 0.2137 mm |

The CLI reports metres. Multiply by 1,000 for millimetres. With linear
elasticity and the same mesh, halving the load halves the displacement.

Use `agentfem verify outputs/001-baseline` to check the original files.
[View the deformed shape](docs/get_started/index.md#view-and-change-the-result)
to check the direction of bending.

<details>
<summary><strong>Equivalent Python model</strong> · 2D plane strain, 20 × 4 quadrilaterals</summary>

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

## Release Examples

**Six classroom exercises** · [English](https://lab.haoming-luo.com/learn/en.html) ·
[中文](https://lab.haoming-luo.com/learn/) · [Français](https://lab.haoming-luo.com/learn/fr.html) ·
[Offline teaching kit](https://lab.haoming-luo.com/gallery/teach-en.html)

| Study | Runnable examples and references |
| --- | --- |
| Solid mechanics | [Static elasticity](examples/static_elasticity_2d.py) · [NAFEMS LE10](examples/nafems_le10_3d.py) · [Abaqus C3D10H periodic cell](examples/abaqus_c3d10h_periodic_cell/) |
| Materials | [J2 plasticity](examples/j2_plasticity_3d.py) · [Creep and relaxation](examples/implicit_creep_relaxation_3d.py) |
| Forming and fracture | [NUMISHEET ’93 draw-bend and springback](examples/numisheet93_draw_bend/) · [Square cup](examples/numisheet93_square_cup/) · [Explicit shell forming (experimental)](examples/explicit_shell_press/) · [One-point Q4 (experimental)](examples/director_shell_bending.py) · [Mode I center crack](examples/lefm_center_crack_2d.py) |
| Heat transfer | [Transient conduction](examples/transient_heat_2d.py) |
| Dynamics | [Natural frequencies](examples/modal_cantilever_2d.py) · [Harmonic response](docs/release_0.3.3.md#nafems-r0016-test-5h-evidence) · [Wave propagation](examples/wave_packet_inclusion_2d.py) |
| Scientific learning | [From simulation to a surrogate model](examples/static_elasticity_surrogate_campaign.py) |

[All examples](examples/) · [Verification guide](docs/scientific_verification.md) · [PDEAgent-Bench results](docs/pdeagent_bench.md)

## Documentation

- **Model** · [Getting started](docs/get_started/index.md) · [Workflow](WORKFLOW.md) · [Concepts](CONCEPTS.md) · [Theory](docs/reference/scientific_function_reference.md)
- **Automate** · [Agent guide](AGENT_GUIDE.md) · [Agent skill](skills/agentfem/SKILL.md) · [MCP](docs/agents/mcp.md) · [Results and campaigns](docs/results_and_campaigns.md)
- **Extend** · [Learning API](docs/ai_native_learning.md) · [AgentFEM-Learning](https://github.com/haoming-luo/agentfem-learning) · [Roadmap](docs/product_roadmap.md)

[Ask a question](https://github.com/haoming-luo/agentfem/discussions/categories/q-a) ·
[Share a result](https://github.com/haoming-luo/agentfem/discussions/categories/show-and-tell) ·
[Support and privacy](docs/feedback_and_privacy.md) · [Star AgentFEM](https://github.com/haoming-luo/agentfem)

Telemetry is off by default.

## Citation

Cite the [software version you used](CITATION.cff). For the methods, also cite the
[AgentFEM Technical Report](https://haoming-luo.github.io/agentfem/publications/agentfem-platform/)
([DOI](https://doi.org/10.5281/zenodo.22847132)).

<details>
<summary>BibTeX · AgentFEM 0.6.3 and technical report</summary>

```bibtex
@software{luo2026agentfem062,
  author  = {Luo, Haoming},
  title   = {AgentFEM},
  year    = {2026},
  version = {0.6.3},
  url     = {https://github.com/haoming-luo/agentfem/releases/tag/v0.6.3}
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

[Haoming Luo (罗昊鸣)](https://github.com/haoming-luo) initiated AgentFEM and released it as open source in July 2026. His interests include computational mechanics, materials engineering, finite-element simulation, and AI-assisted scientific computing. He is currently with Xi’an TPRI, with education and research experience at NWPU, INSA Lyon, and École Polytechnique.

The project is also motivated by engineering needs in materials evaluation,
defect inspection, and simulation analysis for power-generation equipment.

## License

[Apache 2.0](LICENSE) · [Third-party licenses, including Gmsh](docs/licensing.md)
