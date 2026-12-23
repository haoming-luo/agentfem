# AgentFEM 0.6.0 · One project across computers

Start a model on Windows. Run it on a Linux workstation, a Mac or an existing
WSL2 installation. Open the returned fields on the original computer.
The geometry, materials and loads stay in the same `case.py`.

## Run on a workstation

[Install AgentFEM](getting_started.md) on both computers. Choose a trusted
[SSH or WSL2 target](reference/project_handoff.md#run-a-project-remotely)
and give it a local name such as `lab`. From the project directory, check
the target, then submit a job under a unique ID.

```bash
agentfem remote check lab
agentfem remote run lab beam-01 --detach
```

The check runs no model. For a project with extra inputs such as a material
table, add `--asset steel.csv` to both commands. Keep private files outside
the input list.

## Reconnect by ID

After closing the terminal or losing the connection, open the same project
and use the original ID.

```bash
agentfem remote status lab beam-01
agentfem remote fetch lab beam-01
```

Fetch checks the returned files and prints the exact result path. Open that
path with `agentfem show` or check it with `agentfem verify`. A newer local
run keeps its place as the latest result. Use a new ID for revised inputs.

## Choose the runtime

Native Windows runs supported precompiled forms locally without WSL.
Use a compatible PETSc environment for distributed MPI jobs and custom
forms. A remote target needs the requested solver and project dependencies.
Recovering a transfer preserves the original run. Restarting a solver
requires a compatible checkpoint.

[Windows installation](windows_agent_installation.md#native-windows-conda) ·
[Host configuration and limits](reference/project_handoff.md) ·
[Platform support](platform_support.md)
