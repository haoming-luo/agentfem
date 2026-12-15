---
title: "Check and upgrade AgentFEM projects"
description: "Inspect project compatibility, review migration requirements and apply supported metadata upgrades without silently changing model physics."
---

# Project Compatibility and Upgrades

`agentfem.toml` names the Python entry point and the project schema version.
The schema and the installed package have separate versions.

## Before running an existing project

For a read-only check while editing, run:

```bash
agentfem check --project ./my-case --json
```

`check` reports structure, Python syntax, `upgrade_status` and
`upgrade_findings` without executing the case. `run` performs the same
preflight before execution. A separate migration audit is not required
for a routine run.

- For a version migration or to review findings, use
  `agentfem upgrade --project ./my-case --json`. This dry run includes
  diagnostic codes, source locations and proposed changes.
- For setup, an environment change or a runtime failure, use
  `agentfem doctor --json` to check the interpreter, imported package,
  installed distribution and MPI launcher.

The upgrade status has four values:

- `current` — no known migration finding;
- `review_recommended` — the project remains runnable, but a newer public
  workflow is available;
- `migration_required` — the operational schema must be migrated;
- `blocked` — resolve the reported errors, such as an invalid or newer schema.

An advisory is not a deprecation. Expert UFL and low-level I/O remain
valid for new physics and custom output.

For module-level functions passed as `lower=` to an imported
`agentfem.step_providers.StepProvider`, `model.add_step(...)` registers a
Step. Do not replace it with a recursive `model.step(...)` call. Other
functions in that file still receive advice. Review dynamic registration
manually. For custom accepted-state output loops, use `io.ResultWriter`
instead of calling `solve_result` recursively.

## Safe automation boundary

After reviewing the plan, apply an approved metadata migration with:

```bash
agentfem upgrade --project ./my-case \
  --apply-safe \
  --write-plan upgrade.json
```

`--apply-safe` only adds or updates the project schema version. It keeps
the original in an adjacent `.bak` file and never rewrites Python.
`--write-plan` records the findings remaining after the change.

For `semantic_review=true`, review the named lines for changes to regions,
tags, loads, constraints, materials, weak forms, constitutive laws, output
meaning or solver choices. After an approved change, [compare the results
against the original](workflow_usability.md#compare-selected-results).

## Compatibility policy

AgentFEM follows three rules while the public language matures:

1. keep package version and project-schema version independent;
2. warn and document before removing a public path whenever practical;
3. automate a migration only when finite-element meaning is preserved.

New installed-use templates record both `schema_version` and `created_with`.
The latter is provenance, not a requirement that a project only run with one
exact package release.

The policy follows established compatibility ideas from the
[Python backwards-compatibility policy](https://peps.python.org/pep-0387/)
and the dry-run/automatic-fix distinction used by
[Rust edition migration](https://doc.rust-lang.org/edition-guide/editions/advanced-migrations.html),
adapted to the stronger semantic risks of scientific simulation.
