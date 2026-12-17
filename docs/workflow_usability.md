---
title: "Check, run and compare AgentFEM simulation results"
description: "Use the AgentFEM CLI to inspect projects, run cases, locate output files and compare declared quantities or histories with explicit tolerances."
---

# Check, run, inspect, compare

## Run a project

In a prepared project, `agentfem run --name baseline` prints a summary
and the path to the published result. To read a saved result without
solving, use `agentfem show latest` or give `show` a specific run directory.
Neither requires an AI service.

Keep physics in `case.py` and operational settings in `agentfem.toml`.
While editing, use `agentfem check` for structure, Python syntax
and [migration findings](project_upgrades.md) without executing the case.
`run` includes that preflight. Add `--runtime` to `check` if the environment
is in doubt. The constructed model's `model.validate()` or `model.check()`
checks the actual materials, regions and loads.

### Follow one run from an agent

Use `agentfem run --json` and keep its exit code and response. Follow
the returned paths, not `latest`: another run can change that pointer.

| Response | What to read |
| --- | --- |
| Preflight or CLI error | Read the returned errors. There may be no execution record. |
| Failed run | Inspect the error or pass this run's `execution_record` path to `agentfem diagnose PATH --json`. |
| `paused` or `prepared` | Report that state even on exit 0. For a pause, check this run's `report.json`, if present, for accepted steps and artifacts. |
| Exit 0, `status: completed`, `structured_result: true` | Read `result_summary` first. It includes `key_quantities`, `trust_level`, `missing_files` and `recommended_visualization`. |

A script can complete without publishing a result (`structured_result: false`).
For supported serial explicit steps, optional `dispatch_counts` report work
actually executed, including rejected trials. A material batch is not an
accepted increment. An absent count means unknown, not zero. The installed
extensions listed by `doctor` alone do not prove that a run used them.
Use `report.json` for the scope of elapsed time in a managed step.
When the step reports scaled inertia, `numerical_inertia.added_mass_ratio`
is added mass divided by physical mass (0.125 means 12.5% extra), not the
budget or a stability verdict. For a physical claim, check sensitivity to
mass scaling and loading rate as well as energy balance.

If the summary answers the question, report the quantity, unit, artifact
and relevant evidence. Otherwise, use the saved `result_manifest` as `PATH`:

- `agentfem show PATH --summary --json` retrieves the compact summary later.
- `agentfem-view PATH` opens the primary local visualization when `PATH` is
  a completed run's `result.json`. For a live run, pass the saved field file.
- `agentfem show PATH --quantity fixed_reaction --quantity tip_U2` reads
  specific values and units from a `static-results` run. Add `--json` for
  the selected values in `key_quantities`. Names must match exactly.
- `agentfem show PATH --json` returns the full record, including larger
  arrays, history metadata and the result menu. Use this
  also on earlier versions without summaries.
- `agentfem show PATH --files` lists registered files and flags missing ones.
  `agentfem verify PATH` checks integrity, not [scientific validity](scientific_verification.md).

For MPI, call `run.publish(simulation, comm=domain.comm)` on all ranks.
Rank zero writes the summary and execution record; errors reach every rank
without a separate barrier. Omit `comm` for serial or root-only publication.

## Review the model, settings and resource budget

For a model review in `static-results`, `dynamic-results` or `nonlinear-results`,
use `python case.py --review` in the project directory. This executes the
model-building code and prints a model card without creating a run or
solving a Step. Boundary measures may compile and integrate forms.
Do not pass `--review` through `agentfem run`.

```python
card = model.review(target=u, step_options=options,
    output_fields=(u, "S"), output_frames=5, output_directory="outputs")
```

The card reports element interpolation, registered independent unknown DOFs,
owned boundary entity counts and ranges, material assignments, physical load
conventions and a resource budget. Node-coordinate bounds do not establish
extrema between curved geometry nodes. Registered DOFs are not a prediction
of the assembled or constraint-reduced solver dimension.

Freeze settings before constructing a Step, using the same declared options:

```python
from pathlib import Path
from agentfem import provenance

settings = provenance.model_settings(model, target=u, step_options=options,
    source_files=(Path("case.py"),))
step = model.step(target=u, **options)
simulation = step.solve_result()
simulation.metadata["model_settings"] = settings
run.publish(simulation)
```

The result templates do this automatically. Compare two published runs with:

```bash
agentfem compare outputs/001-baseline outputs/002-candidate --settings --json
```

Scientific changes have object/parameter paths; operational settings, source
hashes and software-version changes are separate lists. The command also
accepts JSON files containing standalone `provenance.model_settings` records.
Exit 0 means unchanged within complete recorded scope; changed or incomplete
scope returns 2. Missing snapshots and malformed records fail explicitly.
Opaque expressions, direct unlocated constraints and unsupported constraint
identities remain coverage gaps. The comparison never replays Python or edits
either result; the existing quantity/history tolerance comparison is unchanged.
Opaque/missing records remain incomplete even if a producer left a stale
`complete` flag. The dynamic and nonlinear templates share the full output
kwargs between settings snapshots and Step construction, so output-policy
changes are retained separately from physical model changes.
In addition to checkpoint geometry identity, source-label connectivity and
registered DOFs distinguish coincident seam nodes from shared nodes. Pure
source renumbering can therefore change a record without changing its physics.

`diagnostics.resource_budget(model, fields=(u,), frames=5,
output_directory="outputs")` is the same budget without boundary quadrature.
All ranks must call these model-level functions. Resource snapshots retain
each rank's readable host/cgroup/address-space limits and available disk;
shared limits are not summed. Planned frames can be inferred for declared
fixed-step transient schedules; adaptive accepted counts remain unknown.
Payload estimates count uncompressed FE coefficients only. Derived fields
without a function retain unknown size. Mesh/connectivity, projection,
compression and histories can change actual file size; LU fill/peak memory
remain unknown without further analysis. No mesh, solver, output policy or
environment setting is automatically changed.
When a target is supplied, the budget identifies its registered scalar DOF
count and rejects a target on a different mesh. Mesh/region identities and
review integrations are reused only within the current call; edits to geometry
or coefficients are read again on the next call.
Model review agrees on the registered collective call order before validation
or integration. Rank-inconsistent constraint/region declarations, foreign-mesh
regions, invalid local entity indices and local region-sampling failures fail
before peers enter the next reduction. Partition-local entity counts and field
coefficients are not required to be equal across ranks.

## Find a task and use its installed project

If you need a starting point, search for the desired result. For example,
to record tip displacement over time:

```bash
agentfem capabilities --task "端点位移随时间" --json
agentfem init my-dynamic --template dynamic-results
agentfem run --project my-dynamic
```

The query alone is offline and runs no case. Choose one template when
creating a project. If you already know the task ID, use `--task task:point-history`.
For a load–displacement curve, search for `--task "载荷—位移曲线"` instead.
Other topics include modal frequencies, mesh input, standard output and solver
options. No match means the search found nothing, not that the physics is
unsupported. An unknown exact ID is an error.

| Installed recipe | Recorded results | Important convention |
| --- | --- | --- |
| `static-results` | 3D SI U/S fields, interpolated `tip_U2` and `fixed_reaction` | Reaction is support-on-body force; Warp adds U to reference geometry once. |
| `dynamic-results` | Newmark U fields at sparse stations and dense `tip_U2` history | Physical time in seconds; field retention does not thin the scalar history. |
| `nonlinear-results` | Retained accepted load factors and mean-displacement/reaction curve | Serial, homogeneous displacement-only hyperelasticity; no natural loads/contact/MPC. A boundary mean is not a point displacement. |

`show PATH --json` adds a read-only `result_menu`: field positions, shapes,
units, history ranges, saved frames and the recommended visualization.
It checks file presence without loading field arrays. Missing metadata stays
unknown. Time defaults to seconds when unspecified; labels never rescale
values. A continuation without field output does not inherit earlier frames.

Move the complete run directory, keeping XDMF and HDF5 files together.
Relative paths resolve from the moved manifest. `--files` exits 2 for
missing files; it does not check contents.

## Discover only what you need

Pick a topic if you need its vocabulary or limits:

```bash
agentfem capabilities workflow --json
agentfem capabilities materials --json
agentfem capabilities abaqus_user_material_bridge --json
```

Topic queries return the selected contract, limits and evidence only
(`scope.complete` is false). Omission does not mean unsupported.
Use `agentfem capabilities --json` for a full audit and
`models.step_capability(model, target=..., options=...)` for a concrete Step.

When a parameter is uncertain, inspect the installed callable directly:

```bash
agentfem capabilities --api fields.displacement --json
agentfem capabilities --api models.Model.step --json
agentfem capabilities --api constitutive.StrainHistoryRuntime --json
```

The installed signature gives parameter names, kinds, required inputs,
defaults, annotations and Model method lifecycle status. Object defaults
show their type. `inspection` distinguishes simple signatures read from source
from live inspection of loaded modules, dynamic defaults or decorated calls.
Neither route invokes the callable, evaluates annotations, constructs a
queried class or compiles user materials. A signature alone cannot establish
support for a physical combination.

## Review a defined model before solving

After defining materials, constraints and loads, review the actual model without
starting a solver:

```python
card = model.review(target=displacement, step_options={"procedure": procedure})
```

The returned JSON-safe model card records the selected analysis capability,
material and load semantics, boundary measures/resultants, constraint degrees of
freedom, rigid-mode audit, and findings such as an empty boundary selection. It
is a snapshot of the reference configuration: it does not update state or solve
an equilibrium system. Boundary integrals may compile and assemble forms.
`solver_executed` is consequently always `false`. It checks a declared
model, not whether the material law is scientifically valid or a nonlinear
equilibrium path will converge.

For a spatially varying traction, a tuple containing UFL expressions is accepted
and becomes a vector expression automatically:

```python
x = ufl.SpatialCoordinate(domain)
model.traction((load0 * (1 + 0.2 * x[1]), 0.0), on=loaded_edge)
```

The card distinguishes reference-configuration and current-configuration
pressure. Reference pressure integrates `-p N`; current (follower) pressure
uses the deformed area vector `-p J F^{-T}N`. In a two-dimensional solid study,
resultants are forces per declared out-of-plane thickness. These declarations
make the physical convention inspectable; they do not replace a user-selected
modeling assumption.

With `--json`, invalid CLI arguments return an `agentfem.cli-error` record and
exit code 2 before runtime initialization. The stage is `argument_parsing` and
the code is `AFM-CLI-ARGUMENT`. Arguments after `--` remain the case's arguments;
a case-level `--json` does not change AgentFEM's output mode.
JSON output rejects nonfinite numbers rather than emitting nonstandard
`NaN`/`Infinity` tokens or silently replacing scientific values with null.

## Repair Step option errors

`diagnose` reads local messages, rank, Step details and validation hints
without uploading them or editing the model. Exit 0 means the diagnosis
succeeded, even if the simulation failed.

The selected provider checks `model.step` keywords against the same
`StepOptionContract` exposed by capability inspection. In Python, catch
`agentfem.step_providers.StepOptionError` (also a `TypeError`) and call
`error.details()` for provider, issue codes, option names, suggestions and
accepted option names. Details do not contain supplied values or material state.

During `agentfem run`, the same record is retained in `execution.json` under
`error.details`, with stage `step_options`. The command still exits nonzero;
no automatic correction or rerun is performed. An agent can propose a precise
change without parsing the traceback. Ordinary tracebacks remain diagnostic
artifacts and are not a privacy-filtered export.

Suggestions are possible spelling repairs, not approval of physical meaning.
For example, two mutually exclusive frequency inputs require a modeling choice,
not blindly deleting one. This contract checks provider options, not all units,
mesh/material combinations or scientific validity.

For an unsupported analysis combination, `StepCapabilityError` remains a
`NotImplementedError` and exposes `details()` with the analysis, candidate
providers and their rejection reasons. `agentfem run` retains these under stage
`step_capability`. No alternate physics or numerical route is selected as a
repair. Missing explanations remain empty rather than invented.

Capability inspection prefers the same fully satisfied provider as execution.
If only a partial contract matches, `supported` may be true while `ready` is
false; inspect `readiness_issues` to identify missing inputs.

## Compare selected results

For two `static-results` runs, compare the same tip displacement in metres:

```bash
agentfem compare outputs/001-baseline outputs/002-candidate \
  --quantity tip_U2 --atol 1e-8 --rtol 1e-5
```

Repeat `--quantity` to select more quantities, or use `--history tip_U2`
for two `dynamic-results` runs. Use absolute tolerances in the recorded
units. Compare observables separately if they need different tolerances.

The comparison requires completed result manifests, identical declared units
and shapes, and, by default for histories, stored samples with identical increasing
coordinates. It never silently converts units, interpolates histories or maps
fields between meshes. Missing units are not assumed dimensionless: record `1`
explicitly. Missing or incompatible data fails closed. Relative error against
a zero reference norm is unavailable; absolute error is still reported.

Acceptance is componentwise `abs(candidate-reference) <= atol + rtol*abs(reference)`.
Exit code 0 means the selected observables meet these tolerances; code 2 means
failure or incompatibility. Add `--json` for machine-readable output. This is
not independent scientific validation and does not promote either result's trust.

## Check a saved model and follow a result

```python
import json
from pathlib import Path

card = model.review(target=u, check_quality=True)
if domain.comm.rank == 0:
    Path("review.json").write_text(json.dumps(card, allow_nan=False))
```

Call review on every rank with the same options. The optional audit reports
the mesh metric, cell counts and invalid cells. Quality is sampled, not a
proof of validity between samples. `check --review review.json` inspects this
snapshot and project syntax separately. It does not execute the case, prove a
snapshot is current, or infer physical units from numbers. Regenerate the card
after edits. Declare the unit system and check the physical assumptions.
The checker compares saved material, load and constraint details with the
declarations in the same snapshot. Review the `unchecked` list for unsupported
boundary or rigid-mode checks before accepting the model.

```bash
agentfem check --review review.json
agentfem inspect outputs/001-run/result.json --evidence --json
agentfem verify outputs/001-run/result.json --evidence --json
agentfem inspect outputs/001-run/result.json --node 0 --field Displacement --frame 0
agentfem-view outputs/001-run/result.json --frame 0 --field U --association point --component 1
```

`verify` retains its integrity-only exit status. Numerical observations and
recorded claims are separate. Missing values are unknown. For Cartesian
linear solids with blocked nodal displacement and strong reactions, the
moment is computed about the reference origin using owned load and reaction
DOFs. Read `result.metadata["static_equilibrium"]["moment_about_origin"]`
or `inspect --evidence` for these diagnostics. They do not change the default
quantity list. A zero moment scale has no relative error. No planar moment is inferred
for axisymmetry, shells or missing provider reactions.

For parallel PVD output, the viewer and probe validate the PVTU index and
each referenced VTU piece inside the selected run before reading a frame.
Partition boundaries may have duplicate display nodes. Do not sum probe
values to infer global reactions or match node indices between rank counts.

Node and cell indices are zero-based in the saved display mesh, not stable solver
IDs. Probing requires the optional visualization reader. Only recorded aliases
resolve names. In the viewer, clipping keeps displayed coordinates up to the
cut, after deformation. Hiding parts requires an integer cell region array.
The filters are saved with the view and applied to exports, never to the solve.

## Compare published paths or histories

```bash
agentfem inspect outputs/001-run --history tip_U2 --plot tip.png --json
agentfem compare outputs/001-run outputs/002-run --history tip_U2 --atol 1e-8 --station 0.1 --station 0.2 --sampling linear --csv comparison.csv
```

Use `results.sample_path(...).add_to(result, unit=..., distance_unit=...)`
to publish a path as a distance history. Save history values or the history
archive. Plotting retains the declared abscissa. Plot and CSV destinations
must be new files. A station comparison checks only the requested coordinates,
in strictly increasing order inside both ranges. Choose `exact` for existing
stations or `linear` for componentwise interpolation. No extrapolation.
Select a common physical path and use compatible units. Matching distances
alone cannot establish that two paths traverse the same part.

## A small real finite-element campaign

```bash
agentfem init wall-study --template heat-campaign
cd wall-study
agentfem run --name first -- --samples 3
```

The installed template solves steady heat conduction, varies the hot boundary
temperature deterministically, and exports a scalar-response dataset and audit.
To resume the same plan, use `agentfem run --name resumed -- --samples 3`.
The project-local `campaign-data` ledger lets it reuse completed cases.
Consult the template README before changing the model in `case.py`.
The dataset is not a trained surrogate or proof of thermal model validity.
