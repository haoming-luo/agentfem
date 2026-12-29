---
name: agentfem
description: Install, build, run, inspect or extend AgentFEM finite-element projects using the public workflow and declared capabilities. Use for AgentFEM modeling, results, migration and solver extensions.
---

# AgentFEM

People and agents use the same readable `case.py` and installed CLI. A prepared
project runs without AI. Choose the shortest path that satisfies the request.

## Start with the user's task

- **Install** · Read https://haoming-luo.github.io/agentfem/agentfem.json.
  Reuse a compatible environment. “走镜像通道” selects TUNA for the whole install.
  Otherwise use the requested channel or conda-forge.
  - **Windows x64** · Start with `installation.windows_native_candidate`.
    Bootstrap only when needed. Run `agentfem.cmd doctor --json` from the
    environment without activation. Require a clean exit, `solver_ready`,
    `native Windows` and available precompiled forms. Keep a working install
    if the source is still syncing. Never silently switch to WSL or pip.
  - **Linux, macOS or WSL2** · Follow `installation.onboarding` and check
    PETSc/MPI readiness. Protect the workspace on WSL only.
  - Report version, path and readiness. Run examples only on request.
- **Run or edit a project:** read its instructions, `case.py` and
  `agentfem.toml`. Use `check` for review alone. `agentfem run --json` includes
  preflight. Read status and `result_summary`; retain the run directory.
- **Remote work** · Check `remote_commands` in `agentfem capabilities workflow --json`.
  Submit only to a trusted target requested by the user. Keep its name and job ID.
  On disconnect, use `agentfem remote status TARGET ID --json`, then
  `agentfem remote fetch TARGET ID --json` from the project directory. Verify
  the returned record. A new ID starts a new solve.
- **View results:** use the run directory printed by the command, for example
  `agentfem show outputs/001-baseline --summary --json`. Use `latest` only
  when the most recent run is intended. Omit `--summary` for details.
  For interactive viewing, read `references/viewer.md`. Do not run a new
  simulation just to answer a result question.
- **Diagnose or upgrade:** inspect the specific failure or migration findings.
  Use `doctor --json` after environment/version changes or runtime failures.
- **New equation:** start with `agentfem capabilities --task "custom PDE" --json`.
  Use a built-in Study when it fits. For a missing term, keep the physical
  assumptions in the case and follow [weak forms](references/extension_rules.md#new-equations).
- **GPU request:** query `agentfem capabilities --task GPU --json` first.
  Check [the requested operation](references/extension_rules.md#gpu-execution)
  on the compute host. Report the actual device and operation. A ready
  CPU solver or an `auto` request alone cannot establish GPU use.
- **Extend:** read the relevant ownership, validation and extension references
  before implementing numerical functionality.

Reuse context already checked within the task. Read one relevant capability
topic before requesting the full inventory. The installed API/options are
authoritative when online documentation describes a newer version.
Find a starting point with `agentfem capabilities --task "support reaction"`.
For an uncertain keyword, query `agentfem capabilities --api MODULE.CALLABLE --json`;
for a concrete Step use `models.step_capability(...)`. Missing query
support in an older install calls for its installed help, not an automatic upgrade.

## Reference Routing

References are relative to this skill directory. Keep the whole directory when
installing the skill; read only what the current task needs.

1. `references/workflow.md`: constructing or changing a model.
2. `references/concepts.md`: selecting physical objects or maturity levels.
3. `references/scientific_workflows.md`: material history, contact, thermal
   transfer, Abaqus migration, restart, campaigns and specialized output.
   Search for the current topic; this is not an installation checklist.
4. `references/module_map.md`: locating code and ownership.
5. `references/validation.md`: model review, result evidence, comparing
   histories, mass scaling and damage onset.
6. `references/extension_rules.md`: adding a public helper, provider, material
   family or extension boundary.
7. `references/viewer.md`: opening local results, display choices and exports.

## Common decisions

- Prefer Study → Model → materials/boundaries → `model.step` → Result.
  Keep physics in `case.py` and operational settings in `agentfem.toml`.
- Use public APIs and provider option contracts; keep lower-level operators and
  FEniCSx available when the task needs them. Reuse framework state, rollback,
  output and restart instead of writing a project-owned solver.
- Publish through Result and use its artifact paths; avoid case-owned
  connectivity or XDMF rewrites. `verify` checks provenance, while physical
  acceptance needs relevant reference, balance and convergence evidence.
- For an editable case, make the loads, units, stages, observed location
  and reference visible in `case.py`. Before a requested change predict one
  measurable effect. Check the named run's ID, completed status, published
  result and actual units. Recheck reference applicability after the edit.
  For path-dependent state choose a real integration point, not a smoothed field.
- On WSL, protect project storage once with `agentfem workspace --protect`.
  Recheck custody before replacing/removing a runtime, not before every solve.
- If permissions or a private password entry are needed, give one concrete
  handoff. Resume from the completed stage instead of repeating installation.
- Offer one relevant next step after completing a task. Suggestions are not
  permission to run extra benchmarks, tune a model, install integrations or
  publish data. Keep support/account actions voluntary and explicitly requested.
