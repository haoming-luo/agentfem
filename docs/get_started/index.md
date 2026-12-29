---
title: "Get started with AgentFEM"
description: "Set up an AgentFEM environment, create a first project and inspect simulation results through the documented finite-element workflow."
---

# Getting started

[中文快速入门](zh.md)

The first project models a cantilever under a downward load. If the solver
is already installed, skip to [First project](#first-project).

## Let your agent install it

Copy this prompt into an agent that can run commands on your computer.

```text
Install AgentFEM using https://haoming-luo.github.io/agentfem/agentfem.json
Reuse a compatible environment if available. For a new Windows x64 install,
use native Conda. Run the health check and report the version, environment
path and solver readiness. Stop before creating a project.
```

For the Tsinghua University (TUNA) mirror, add **“Use the mirror channel.”**
Use one source throughout the installation.

| Platform | Manual setup |
| --- | --- |
| Windows x64 | [Native solver and viewer](../windows_agent_installation.md#native-windows-conda). No WSL or compiler required. |
| Linux, macOS or WSL2 | [PETSc and MPI](../getting_started.md#prepare-the-numerical-environment). On WSL2, run `agentfem workspace --protect` once. |

The installation is complete when `doctor` confirms the solver is ready.
Creating a project is optional.

## First project

Start in a writable directory that does not already contain a folder named
`beam`. Choose the commands for your platform.

### Windows PowerShell

Use `$prefix` from the [Windows health check](../windows_agent_installation.md#native-windows-conda).
In a new window, set it to the full environment path reported at installation.

```powershell
$afm = Join-Path $prefix 'agentfem.cmd'
& $afm init beam --template static-solid
if ($LASTEXITCODE -ne 0) { throw "Could not create the beam project" }
Set-Location -LiteralPath .\beam
& $afm run --name baseline
```

The remaining examples use `agentfem` as shorthand. In PowerShell, use
`& $afm` instead. For example, run `& $afm check` to check your edits.

### Linux, macOS and WSL2

Run these commands in the activated environment.

```bash
agentfem init beam --template static-solid
cd beam
agentfem run --name baseline
```

### Read the result

The summary shows the result path and `displacement_max_abs` in metres.
This is the largest absolute displacement component over all displacement
degrees of freedom, not the displacement magnitude or a tip measurement.
The generated `case.py` defines the physics. `agentfem.toml` holds the project
name, entrypoint and output location.

## View and change the result

On Windows, run `& "$prefix\agentfem-view.cmd" .\outputs\001-baseline`
from the `beam` directory to open the saved run in the included viewer.

On any platform, you can open the reported XDMF file in ParaView, keeping the HDF5 file next to it.
Apply **Warp By Vector** once to the reference geometry using displacement.
The left edge should stay fixed and the loaded right edge should move down.

```text
outputs/001-baseline/
├── execution.json       run status and failure details
├── result.json          quantities, fields, evidence and artifact locations
├── summary.md           readable summary
├── fields.xdmf          ParaView entrypoint for this template
├── fields.h5            field arrays
└── logs/                case logs when running with --json
```

In `case.py`, change only the vertical traction in `model.traction` from
`-1.0e6` to `-5.0e5` Pa. Run `agentfem run --name trial` (PowerShell
`& $afm run --name trial`). The new result goes in `outputs/002-trial`.

To check edits without solving, use `agentfem check`.
To revisit the baseline, use `agentfem show outputs/001-baseline`.
Add `--files` to list the registered artifacts.

## Check what matters

In this linear model, halving the traction halves the displacement.
For the default mesh, expect `displacement_max_abs` to drop from about
**0.4274 mm** to **0.2137 mm**. Multiply the reported values in metres by 1,000 to compare.

For a tip probe and support
reaction, the [3D static-results template](../workflow_usability.md#find-a-task-and-use-its-installed-project)
records both. It is a different model from this 2D plane-strain example.

`agentfem verify outputs/001-baseline` checks that the saved files are intact.
Engineering conclusions need an appropriate reference and mesh convergence.

A healthy installation does not need to be checked or rebuilt for each edit.
Use `doctor` after environment changes or a runtime failure; use the
[upgrade guide](../project_upgrades.md) when changing versions or migrating an
older project.

## Where to continue

| If you want to... | Read... |
| --- | --- |
| Build a solid, thermal, or dynamic analysis | [User guide](../guide/index.md) |
| Understand equations and conventions | [Theory and conventions](../reference/theory_and_conventions.md) |
| Find a complete case close to your problem | [Examples](../examples/index.md) |
| Look up one function or field name | [Theory and reference](../reference/index.md) |
| Operate AgentFEM from an AI coding agent | [For AI agents](../agents/index.md) |

## Restricted homes and run diagnostics

For an agent, shared server or restricted home directory, use the same project
workflow with explicitly local runtime storage:

```bash
agentfem check --project . --local-runtime --runtime --writable --json
agentfem run --project . --local-runtime --trace-after 60 --json
```

`--local-runtime` places managed runtime state, XDG caches, Matplotlib
configuration/cache and temporary files under `.agentfem-runtime/` in the project.
It overrides their environment paths for this invocation and child processes;
Python callers recover their previous environment afterward. It does not relocate
installed packages, project results or arbitrary third-party write paths, and does
not enable telemetry. Use this option on both check and run. Add
`.agentfem-runtime/` to project version-control exclusions; keep `outputs/` when
archiving scientific results. An existing library imported by an embedded Python
caller may already have selected its cache: the installed CLI is the intended
fresh-process entry point.

`--writable` explicitly creates the declared storage directories and tests writes
with a temporary file. It does not execute `case.py`. A passed syntax/runtime check
is not a built or validated physical model. Use `model.validate()` after defining
materials, constraints and loads; then run one coarse case before a mesh study.
For the installed material signature use, for example,
`agentfem capabilities --api constitutive.isotropic_elastic --json`.
Density remains a required material property; it does not affect an ordinary
static case without inertia or gravity.

`--trace-after 60` writes repeated Python stack traces to standard error while a
run remains active, including a non-daemon thread join during shutdown. It does
not terminate the calculation or change its numerical settings. For a hard wall
clock limit and an independent observation of the child-process exit, use the
built-in supervisor:

```bash
agentfem run --project . --local-runtime --supervise --timeout 300 --trace-after 60 --json
```

For a distributed case, add `--mpi N` to the same command. The supervisor writes
`outputs/<project>/<run-id>/process.json` outside the numerical child process.
Its `status`, `return_code` and `process_exit_observed` establish whether the
process exited; `execution.json` and the result manifest establish whether the
case returned and result files were saved. A timeout is accepted only with
`--supervise`, so a wall-clock policy cannot be mistaken for a numerical setting.

A published result, return from `case.py`, and successful process exit are distinct.
Do not infer successful exit from the last JSON record alone. A supervisor timeout
is a failed process even when a previously written result is intact; inspect that
result separately. Preserve the execution record and diagnostic stderr before
retrying. The installed `agentfem templates` and `agentfem init --template ...`
provide version-matched starting cases; keep their visible modeling sequence.
