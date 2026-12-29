# Workflow Reference

For a requested solve, run once (preflight included). Start with `result_summary`
from `agentfem run --json`. Use `agentfem show RUN --quantity NAME --json`
for one recorded value or omit `--quantity NAME` for the full record.
Keep the agreed physics and acceptance tests in the case. Adapt the mesh,
solver or output only within the user's accuracy and cost limits.
For a stop rule, look up `results.history_group` in the installed API. Keep
the measurement and its units in the case; use the current reading for the
decision and the accepted-step maximum for the peak. Do not update history
inside a stop test. Check event and frame support for the actual procedure.

Use `doctor` after environment changes or runtime failures; `check` already
includes migration findings. Use `upgrade` when those findings need review.
On WSL, protect project storage once and recheck custody before replacing or
removing a runtime. Installation itself ends with environment readiness;
create and run a first example only when requested.
Automatic migration is limited to deterministic metadata. A finding with `semantic_review=true`
requires inspection and re-verification of the finite-element meaning.

AgentFEM workflow:

Public discovery is progressive. Begin with `agentfem.public_api("core")` and
`models.model_api("core")`. Methods reported by
`models.model_api("compatibility")` remain compatibility entrypoints but are not
the language for new cases. Built-in Step providers publish accepted and
required keyword names and mutually exclusive scientific-coordinate aliases
through `StepOptionContract`; inspect the same contracts with
`models.step_capability(model, target=..., options=...)` when constructing a
concrete Step. Query `agentfem capabilities workflow --json` for workflow
vocabulary or `agentfem capabilities --api MODULE.CALLABLE --json` for an
uncertain signature; do not load every catalog before every call. Treat
`supported=true` as provider availability and `ready=true` as confirmation
that the concrete request has all required inputs.
The CLI capability record and `/agentfem.json` documentation manifest are
generated views of the same dependency-free product contract; do not infer a
parallel workflow language from one example.
Read `ownership_contract` from `agentfem capabilities workflow --json` when deciding
where an extension belongs. Model describes the engineering problem; State
owns accepted/trial history; Operator owns mathematical contributions;
Procedure owns evolution; Backend owns execution; Result/Verification owns
evidence.

1. Study context: analysis type, physics, dimension, and assumptions
2. Solution procedure preference when more than one algorithm can solve the
   same physical equation
3. Mesh
   - for reviewed numeric archives, use `mesh.read_array_mesh` with explicit
     topology/order/degree/unit and checksum metadata; see
     `docs/guide/array_mesh_inputs.md` for the bounded serial contract;
   - select part exteriors with `mesh.exterior_regions` using input-cell tags;
     an internal shared-node material interface is not an exterior;
   - retain independent coincident nodes and map input identities through
     `spaces.locate_input_nodes`, never through coordinate coincidence.
4. Model registry when auditability is useful
5. Mesh summary and required tag checks
6. Function spaces
7. Fields and states; use `agentfem.state` for generic transient state and
   inspect transaction capabilities instead of assuming every algorithm has
   the same trial signature
8. Constitutive laws; optionally retain identity/source through
   `materials.define(...)` and let `model.material(...)` resolve the Study's
   mechanical or thermal role. A reviewed project can switch a separate
   Python asset with `materials.load("materials/active.py")`; installed or
   private collections should use an AgentFEM extension package instead.
9. Amplitudes when prescribed data changes with time
10. Constraints
11. Loads
12. Boundary models
13. Operators or forms: model-first helpers for standard registered assets,
    operator-first constructors for explicit contributions
14. Analysis step through `model.step(...)` and an inspectable provider, or
    directly from visible operators for research/debugging
    - nonlinear subdivision belongs to `steps.automatic(...)` or the explicit
      compatibility mode `steps.fixed(...)`;
    - output intervals are a separate result request, not solver increments.
    - solver/output/history/progress/checkpoint inputs are retained as one
      inspectable execution-policy summary; declare transient histories on the
      Step when they should be consumed automatically by `solve_result()`.
    - on the bounded response-Hex route, numerical mass scaling is a declared
      `time.FixedMassScaling`, `time.InitialMassScaling` or
      `time.TargetIncrementMassScaling` policy.
      Initial planning uses the current mesh and reference operators, not a
      damaged-path certificate or an automatic choice of accurate time step.
      A target policy consumes reviewed named Operator bounds and an explicit
      added-mass budget, never another case's prepared inertia array. Missing
      contribution coverage must fail rather than be replaced with zeros.
15. Structured validation and optional AF-IR record
16. Assembly, solve, or time integration
    - shared transient procedures may pause through `run(until_step=...)` and
      resume from `save_checkpoint(...)` / `load_checkpoint(...)`;
    - a resumed `solve_result(output=...)` produces an explicitly identified
      continuation segment, not reconstructed earlier frames.
17. `SimulationResult`, physical QoIs, diagnostics, and histories
    - optional engineering assessments consume these histories and attach
      source-preserving decisions without changing the solved state;
18. `result.verify("exploratory" | "engineering" | "release")`, required
    outputs, and explicit scientific claims when the result is described as
    verified/validated
19. A declarative `results.output_plan(...)` for reusable field, history,
    diagnostic, and optional presentation requests
20. Compact unified XDMF/HDF5 artifacts attached to the result; use PVD/VTU
    only when specifically required
    - use `checkpointing.every(..., keep_last=...)` for bounded checkpoint
      storage; do not implement directory deletion in a case or keep repeated
      full delivery ZIPs as a substitute for compact verification evidence.
21. Optional runtime lock before a frozen or blind experiment

If execution fails, read the structured execution record with
`agentfem diagnose --json`. Step errors retain provider, issue codes and
suggestions in `error.details`; suggestions do not authorize changing physics.
On older runtimes without these queries, consult installed help rather than
silently upgrading. A repeated unresolved failure may be lowered to a
private, sanitized Agent task with `agentfem assist --force`. This does not
upload the model or result. Creating a public issue remains a separate
user-authorized action.

For related-case collections:

22. Typed parameter space and deterministic sampling plan, optionally from
    safe JSON
23. Fresh model construction per case
24. Scientific-input declaration and fingerprint-coverage review
25. Serial, spawned local-process, or externally sharded campaign execution
26. Optional multi-axis convergence certificate with explicit fixed coordinates
27. Optional response experiment lowered to baseline/perturbation Campaign cases
28. Named quality policy before dataset admission
29. Scientific dataset plus independent train/validation split
30. Surrogate/ROM validation, applicability guard, and explicit FEM fallback

Do not collapse these steps so aggressively that a reviewer cannot see the
finite-element model.

Use `examples/` as executable workflow references after identifying the target
problem type.

For an Abaqus input deck, run `agentfem inspect-abaqus model.inp --json`
before `agentfem migrate-abaqus model.inp ./project --json`. Review the copied
source graph, Part/Instance scopes, section/material assignments, and issue
codes before replacing the generated fail-closed guard with an ordinary
AgentFEM workflow. Treat `topology_only` as an explicit migration boundary;
never erase `R`, `H`, incompatible-mode, shell, or cohesive semantics merely
because the connectivity can be read. Missing material properties remain
unresolved, and each `pending_assets` entry needs a reviewed lowering decision.
If the plan reports an eligible native subset, run `agentfem lower-abaqus`
with explicit reviewer and unit system, inspect the inactive draft, then
activate separately. Multiple constant isotropic materials may be lowered
through exact ELSET/SOLID SECTION regions; partial or overlapping converted
tags remain blockers. Never modify the decision JSON to hide a blocker.

## Elastic finite rotations

Use `constitutive.saint_venant_kirchhoff` with a nonlinear static solid Study
for small-strain elastic material with finite rotations. Set `plane_stress=True`
only with a matching plane-stress Study. Do not substitute Neo-Hookean silently.
Use the standard `model.step` and existing increment/rollback controls; load
choice and reference thickness remain explicit. Route first to
`docs/guide/geometric_elasticity.md` and its column/cantilever projects.
Explicit point supports now reject globally empty matches; never repair a
rigid translation by shifting only the visualization.
