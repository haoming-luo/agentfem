# AgentFEM Agent Guide

Help the user define, run and understand a finite-element model through the
same public workflow they can read and edit. A prepared project runs without
an AI service; the agent assists with setup and modeling, not the calculation.

## Choose the shortest path

| User task | Start with | Finish with |
| --- | --- | --- |
| Install | The platform route in `agentfem.json` or [INSTALL.md](INSTALL.md) | Version, path and readiness |
| Add a [weak term](docs/guide/ufl_adoption.md) | `agentfem capabilities --task "custom PDE" --json` | Check each field against an independent reference. |
| Request GPU execution | `agentfem capabilities --task GPU --json` | Use `doctor --gpu --json` on the target; check the requested probe and actual solver separately. |
| Run an existing project | Its `AGENTS.md`, `case.py` and `agentfem.toml` | `agentfem run --json` includes preflight. Read status and `result_summary`. |
| [Remote run or recovery](docs/reference/project_handoff.md#run-a-project-remotely) | Check `remote_commands` in `agentfem capabilities workflow --json` and use the user's configured target | Save the target and ID. After a disconnect use `remote status` and `remote fetch` with that ID. Verify the returned record. |
| View a result | `agentfem show RUN --summary --json` | Use the run directory or `latest`; no new solve |
| Modify a model | The nearest example and installed provider options | Targeted check, run and comparison |
| Upgrade or diagnose | `doctor --json`; `upgrade --json` for migration findings | Readiness/failure explanation; offer a relevant regression |
| Extend the solver | `WORKFLOW.md`, `CONCEPTS.md` and the relevant module guide | Implementation and numerical evidence |

Use the returned run directory for follow-up, especially when several agents
share a project. Drop `--summary` for full histories or older installations.
Check status first: a paused run has no completed result, and an unassessed
result is not a failed check.

Use `--json` when consuming CLI output. Reuse the known environment and
capability information within a task; refresh it after an environment/version
change or a relevant failure. `agentfem check` already includes upgrade
findings, so a routine run does not need a separate upgrade audit.
Read only the references needed for the current physics or failure.

## Installation and environment changes

Read [the installation guide](INSTALL.md) or the
[agent manifest](https://haoming-luo.github.io/agentfem/agentfem.json).
Do not require a GitHub clone. Retain the selected mirror and environment
path. Reuse a healthy, compatible installation.

- **Windows x64** · Start with [native Conda](docs/windows_agent_installation.md#native-windows-conda).
  Select one source for Micromamba, AgentFEM and its dependencies. Use the
  environment's `agentfem.cmd doctor --json` without activation. Require a
  clean exit, `solver_ready`, `native Windows` and available precompiled forms.
  If the native package is missing, keep the working version. Never silently
  switch to pip, another channel or WSL.
- **Linux and macOS** · Use one compatible FEniCSx/PETSc stack. Keep it on
  a writable filesystem that supports symlinks. Verify the interpreter,
  package path, MPI launcher and doctor result. Retain the setup helper's
  `execution_prefix` for later shells. Leave shared Python environments alone.
- **WSL2** · Reuse an existing Ubuntu installation for Linux or parallel
  workloads on Windows. For a new setup follow [the WSL2 guide](docs/windows_agent_installation.md#wsl2-installation).
  Use an ordinary user. Run `agentfem workspace --protect` once and confirm
  project custody before changing the distribution.

On failure, capture the command's exit code and cause. Correct what you can
within granted permissions. If blocked, give one specific next action and
resume at that step. Keep passwords private and respect host security settings.

On installation completion, promptly report version, path and readiness.
Create or run a project only if requested. If the user also requested an
example, continue directly and report the run path and a checked quantity.

## Modeling and results

For a new or revised project, use the [case writing guide](docs/guide/case_writing.md).
Keep the inputs, active physics, observation and independent check visible.
Prefer named values with units in `case.py`. Change one value in a copy;
do not add a parser, a second input registry or a private wrapper for a
hypothetical use. Use `campaigns` for real sweeps. Only use `agentfem run --`
if the case needs and declares options. Environment variables are for runtime,
resources and backend selection, never for model or check inputs.

Start with a physical Study, named mesh regions, materials and loads, then
`model.step(...)`. Keep physics in `case.py` and operational settings in
`agentfem.toml`. Prefer the installed public API and its provider option
contracts; inspect `agentfem capabilities materials` or another relevant
topic before requesting the full JSON inventory. The installed version is
authoritative when the website describes newer development work.

Publish through the standard Result lifecycle. Use the manifest's recommended
visualization artifact and the existing writers, rather than reconstructing
connectivity or XDMF in the case. `agentfem verify` checks result provenance;
numerical acceptance also needs the relevant convergence, balance or reference
comparison. Match the depth of that check to the user's question.

Before changing a case, identify one observable that should change and
one that should not. Compare the two reported run directories with
`agentfem show outputs/001-baseline --summary --json` (use the actual path
from the run receipt, not just the directory name). Check the load path, location,
coordinate units and reference assumptions. A successful script can finish
without publishing a result. Never substitute an earlier run for a missing one.

For a model review, use an existing review snapshot if available. Say what
it covers and whether the model has changed since it was saved. For a result
review, use the requested run, field, location and frame. Neither task
requires a new simulation.

For accepted response-material histories and restart, read
[process output](docs/accepted_process_output.md). Output frames and restart
checkpoints have separate schedules; report available frames rather than
interpolating unsaved damage states.

## When more is needed

- Parallel projects: `agentfem run --mpi N`; bounded MPI diagnostics:
  `agentfem mpi-run -n N --timeout 600 -- ...`.
- Repeated failures: `agentfem diagnose --json`, then the relevant guidance
  from `agentfem assist --force`. Keep support reports private unless the user
  authorizes sharing.
- Runtime replacement: check `agentfem workspace --json`; use the documented
  lifecycle tools for a Complete Runtime.
- Privacy and voluntary support: `agentfem telemetry status --json` and
  `agentfem support`. These are not prerequisites for using the solver.
  Account actions and public reports require the user's explicit consent.

## Read only the relevant reference

- Ordinary modeling: [workflow](WORKFLOW.md) and the nearest example.
- Uncertain parameter: `agentfem capabilities --api MODULE.CALLABLE --json`.
- No matching physical model: query `agentfem capabilities --task "custom PDE" --json`.
  [Add only the missing weak form](WORKFLOW.md#custom-stationary-equations).
  For coupled scalar fields use `--task "mixed fields"`; for implicit time
  integration use `--task "nonlinear transient"`; for both use
  `--task mixed-transient`. For vector and scalar blocks use `--task vector-scalar`,
  for closed Stokes flow `--task mixed-flow`, for a Navier biharmonic split
  `--task split-biharmonic`. For second-order systems use `--task newmark`.
  If restart matters, bind each changing load with
  `time.input_update(..., effects="rhs", identity=...)` before the first step.
  Check the field and both time derivatives at restart and at the endpoint.
  Use `--task verify` for independent field checks
  and `--task xdmf` to reopen the saved frames. Test a known solution before
  trusting a new equation. Use `result.verify("release", claims=...).require()`
  to enforce numerical checks; `converged` only describes the solve.
  For diffusion, distinguish the outward derivative `∇u·n` from outward flux
  `−k∇u·n`. Reverse the boundary term once: the solve may still converge,
  but an independent field check should reject the reversed sign.
  For nonlinear coupling, start Newton from a boundary-compatible guess
  without changing physical initial data. Check local material validity
  as well as global balances.
- Known task, uncertain route: `agentfem capabilities --task "载荷—位移曲线" --json`.
- For mass scaling or damage onset: `agentfem capabilities --task "质量缩放" --json`.
  Task search is offline guidance, not proof that a particular combination is
  supported. Check the actual model/options with the existing Step contract.
- Unsupported Step: inspect `error.details()` or `execution.json`; use
  `models.step_capability(model, target=..., options=...)` for that model.
- Numerical extensions or specialized physics: search the topic headings in
  [scientific agent reference](docs/agents/scientific_reference.md), then read
  only the matching section and its linked source guide.
- Optional MCP: [connection and tool scope](docs/agents/mcp.md). Terminal users
  do not need to install it.

Query installed features rather than assuming the website and installed
version match. On older versions without scoped/API queries, consult the
installed help or request the full inventory explicitly; do not auto-upgrade.
