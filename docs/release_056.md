# AgentFEM 0.5.6 · Native Windows

Start on a Windows laptop. Take the same `case.py` to a Mac or a Linux
workstation. Read a saved result without repeating the solve.

## Install

- [Windows x64](windows_agent_installation.md#native-windows-conda) · One Conda
  package includes the serial solver, precompiled forms and viewer. Pick
  conda-forge or its TUNA mirror. Check the selected channel for the native
  build before replacing any existing environment.
- [Linux, macOS and WSL2](getting_started.md) · Keep the PETSc and MPI
  workflow for distributed runs and custom forms.

[Install with an AI agent](get_started/index.md#let-your-agent-install-it) · [中文快速入门](get_started/zh.md)

## What was checked

| Check | Evidence |
| --- | --- |
| Windows installation | [Native Conda checks](https://github.com/haoming-luo/agentfem/actions/workflows/windows-conda.yml) exercise both sources, PowerShell 5.1 and 7, and fresh standard accounts on Server Core. |
| Same engineering input | [Cross-platform comparisons](reference/portable_workflow_056.md#joint-installed-candidate-b4e9752f) cover 7 templates and 26 projects, including 70 mm draw-bend and 40 mm square-cup forming. |
| Existing platforms | [Installed wheel checks](https://github.com/haoming-luo/agentfem/actions/workflows/platform-acceptance.yml) cover Linux, macOS and WSL2. |

The project comparisons measure agreement between runtimes. The
[square-cup experiment](release_055.md) remains a separate material-model
check. Server Core tests do not exercise an interactive Windows 11 desktop.

## Check an installation

Use `agentfem.cmd doctor --json` in the native environment. A ready native
installation reports `native Windows`, `solver_ready=true` and available
precompiled forms. Check installed capabilities before requesting a new
form. Use the [first project](get_started/index.md#first-project) when ready.
