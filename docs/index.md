<div class="af-home-lead">
  <img class="af-home-logo" src="assets/images/AgentFEM_logo.png" alt="AgentFEM logo">
  <div class="af-home-lead__copy">
    <h1>AgentFEM</h1>
    <p>AgentFEM is an open-source platform for <strong>AI-native finite element analysis</strong>. Engineers and AI agents use the same Python model to define loads, solve the equations and check results.</p>
  </div>
</div>

<div class="af-home-report" markdown>

[:material-file-pdf-box: **Technical Report** · PDF](assets/papers/agentfem_platform.pdf){ .af-report-link }

</div>

<div class="af-project-meta" markdown>

[GitHub](https://github.com/haoming-luo/agentfem) ·
[AgentFEM MCP](agents/mcp.md) ·
[PyPI](https://pypi.org/project/agentfem/) ·
[Installation](getting_started.md) ·
[Examples](examples/index.md) ·
[Python API](reference/api.md) ·
[0.6.0 · Remote projects](release_060.md) ·
[0.5.6 · Native Windows installation](release_056.md) ·
[Release notes](https://github.com/haoming-luo/agentfem/releases) ·
[Apache-2.0 license](licensing.md)

</div>

## Start here

| I want to... | Go to... |
| --- | --- |
| See what I can build or try a browser demo | [Explore AgentFEM](examples/explore.md) |
| Check a simulation against a reference | [Worked examples](https://lab.haoming-luo.com/gallery/en.html) · [Offline classroom kit](https://lab.haoming-luo.com/gallery/teach-en.html) |
| Find datasets and models for research | [AgentFEM Open Science](https://lab.haoming-luo.com/open-science/) |
| Install AgentFEM | [Getting started](get_started/index.md) |
| Build a solid, thermal, dynamic, or creep analysis | [User guide](guide/index.md) |
| Reproduce an executable capability | [Examples](examples/index.md) |
| Connect Codex or another compatible agent | [AgentFEM MCP](agents/mcp.md) |
| Check an AI-assisted analysis | [Worked example: model assumptions and results](https://lab.haoming-luo.com/ai-finite-element/) |
| Look up an equation, output variable, or function | [Theory and reference](reference/index.md) |

The public workflow follows the concepts used in an engineering analysis:

```text
Study → Model → Mesh/Regions → Fields → Materials → Loads/Constraints
      → Solution Step → Results/Verification
```

## Quick installation

[Install with an AI agent](get_started/index.md#let-your-agent-install-it) ·
[中文快速入门](get_started/zh.md)

**Windows x64** · [Install the native solver and viewer](windows_agent_installation.md#native-windows-conda)
in PowerShell. No WSL or compiler is required.

**Linux, macOS and WSL2** · Install the solver with PETSc and MPI.

```bash
mamba create -n agentfem-env --override-channels -c conda-forge \
  python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler \
  scipy matplotlib-base gmsh python-gmsh agentfem
mamba activate agentfem-env
agentfem doctor
```

For the TUNA mirror, [use the mirror command](getting_started.md#mirror-channel).
On WSL2, run `agentfem workspace --protect` once before creating a project.
Installation ends when the solver is ready.

## First finite-element model

On Windows, use the [PowerShell example](get_started/index.md#windows-powershell).
On Linux, macOS or WSL2, run the cantilever template in the activated environment.

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

The summary reports `displacement_max_abs` in metres. Open the reported
XDMF in ParaView, keeping its HDF5 companion alongside it. Edit `case.py`
to change the model; each run gets its own folder under `outputs/`.
The same project runs with or without an AI agent.

The [first-project guide](get_started/index.md) explains the files and next
steps. For Python modeling details, use the
[static elasticity example](https://github.com/haoming-luo/agentfem/blob/main/examples/static_elasticity_2d.py).

## Browse by task

| Topic | Start here |
| --- | --- |
| Create and run an installed project | [Getting started](get_started/index.md) |
| Linear, nonlinear, and thermoelastic solids | [Solid mechanics](guide/solid_mechanics.md) |
| Steady and transient temperature problems | [Heat transfer](guide/heat_transfer.md) |
| Structural dynamics, modes, harmonic response, and waves | [Dynamics and waves](guide/dynamics.md) |
| Plasticity, creep, state, and cutback | [Creep and inelasticity](guide/creep_and_inelasticity.md) |
| Meshes, regions, loads, and constraints | [Model definition](guide/model_setup.md) |
| Fields, histories, output, and post-processing | [Results](guide/results.md) |
| Campaigns, datasets, user models, and surrogates | [Simulation to learning](guide/simulation_to_learning.md) |

## Current scope

| Area | Available workflow |
| --- | --- |
| Solid mechanics | Linear elasticity, thermoelasticity, Neo-Hookean and Mooney--Rivlin finite strain, mixed displacement-pressure hyperelasticity, stateful small-strain J2, and experimental finite-strain J2 with 3D strong/displacement-only affine-MPC plus serial 3D P2/DG0 and 2D plane-strain Q2/DPC1 mixed providers |
| Heat transfer | Steady conduction and implicit transient heat transfer |
| Dynamics and vibration | Newmark/generalized-\(\alpha\) implicit dynamics, central-difference explicit wave propagation, and engineering linear modal and provider-neutral direct harmonic procedures |
| Time-dependent materials | Global isothermal/Arrhenius power-law creep, engineering generalized-Maxwell transient equilibrium, and reviewed material-point creep/damage tools; generalized-Maxwell harmonic coupling remains experimental |
| Mesh and constraints | Structured/XDMF meshes, optional Gmsh and meshio routes, direct Abaqus C3D10H import, equation constraints, and distributed periodic workflows |
| Results and verification | Standard fields, histories, resultants, progress, checkpoints, Golden benchmarks, and explicit quality policies |
| Simulation and learning | Parameter campaigns, scientific datasets, user-model execution, NumPy/PyTorch adapters, surrogate baselines, applicability guards, and FEM fallback |

Capabilities with different maturity levels are identified in the relevant
guide and example instead of being presented as equally complete.

## Theory and reference

Engineering definitions are part of the documentation contract. The
[theory and conventions](reference/theory_and_conventions.md) page collects the
governing equations, kinematic conventions, analysis-procedure distinctions,
and links to the detailed material and output definitions. The
[scientific function reference](reference/scientific_function_reference.md)
is generated from reviewed knowledge cards and records formulas, assumptions,
tests, benchmarks, consumers, and known limitations.

Use the reference according to the question being asked:

- [Theory and conventions](reference/theory_and_conventions.md) — governing
  equations, measures, signs, and analysis assumptions.
- [Output variables and field semantics](result_field_semantics.md) — meanings
  of `U`, `S`, `E`, `LE`, `PE`, `CE`, `MISES`, energies, recovery, and
  visualization fields.
- [Scientific operator contracts](operator_contracts.md) — composition of
  \(\mathbf{K}\), \(\mathbf{M}\), \(\mathbf{C}\), \(\mathbf{F}\), residuals,
  and tangents.
- [Python API](reference/api.md) — public signatures and call-level lookup.
- [Examples](examples/index.md) — executable workflows and their numerical
  maturity.

## Humans and agents

An agent can prepare a model, run it and check the output. Engineers can
inspect the assumptions in `case.py` and compare each result with an
independent reference. Advanced users can work directly with UFL, DOLFINx,
PETSc, MPI, and custom constitutive implementations when a problem requires a
lower layer.

[Haoming Luo (罗昊鸣)](https://github.com/haoming-luo) started AgentFEM and released it as open source on GitHub in July 2026.
