# AgentFEM Workflow

AgentFEM uses a standard finite-element workflow. Application code should make
this sequence visible unless there is a strong reason to encapsulate it.

For ordinary installed use: **edit → check → run → view**. Use the
[first project](docs/get_started/index.md) as a starting point. The detailed
sequence below is a modeling reference, not a checklist to repeat before
every operation.

For example, to find the support force, start with
`agentfem capabilities --task "support reaction"`. After a requested solve,
`agentfem run --json` includes the key values and units in `result_summary`.
For an existing run use `agentfem show RUN --summary --json` instead. Replace
`RUN` with its directory; omit `--summary` for the full record.

## Specialized entry paths

Read this section for history output, restart or Abaqus migration; otherwise
go to the [standard sequence](#standard-sequence).

For serial accepted-response histories, `results.AcceptedResponseSeries` with
`project.RunPolicy(field_intervals=...)` streams fields independently of
checkpoint cadence. See [process output](docs/accepted_process_output.md).

After a supported restart, `results.join_xdmf_segments` can publish a single
view of existing reference-mesh output segments. Retain source HDF5 files and
declare expected output stations when checking coverage. This presentation
operation neither resumes the solve nor validates checkpoint ancestry.

For an existing Abaqus project, first run `agentfem inspect-abaqus` and then
`agentfem migrate-abaqus`. Review the recursive source graph, Part/Instance
scope, regions, section/material assignments, formulation suffixes, and every
addressable issue before entering the standard sequence below. The generated
project is a source-preserving migration workspace, not an executable
whole-deck translation.
If the narrow native route is eligible, `agentfem lower-abaqus` emits a draft
only after `--reviewed-by` and `--unit-system` are explicit. Activation remains
a separate choice; never bypass a blocked finding by editing the decision
record.

## Standard Sequence

1. Define the study context: analysis type, physics, dimension, and modeling
   assumptions.
   For a revolved small-strain solid use `dimension=2,
   assumption="axisymmetric"`; this declaration lowers kinematics, operators,
   loads, and standard results consistently.
2. Select a solution-procedure preference only when the same physical problem
   admits more than one route, for example Standard/Newmark,
   Standard/generalized-alpha, or Explicit/central difference. Keep this
   numerical choice separate from the study.
3. Define, import, convert, or read the mesh.
   Reviewed numeric archives can use `mesh.read_array_mesh`; use
   `mesh.exterior_regions` to select part exteriors by input-cell identity.
   Keep contact/bond choices in the case, not the reader. See
   `docs/guide/array_mesh_inputs.md` for the serial degree-one contract.
4. Create a lightweight model registry when auditability or agent inspection is
   useful.
5. Inspect the mesh summary and require expected material/boundary tags.
6. Define named mesh regions for boundaries, material zones, or point sets.
   Boundary regions carry `ds(tag)`; cell/material regions carry `dx(tag)`.
7. Create function spaces or application unknown fields.
8. Create state containers when needed.
9. Load or define material properties, then choose constitutive laws.
10. Define reusable amplitudes for prescribed time histories or scale factors.
    For a fifth-order smooth ramp, use `amplitudes.quintic_step(...)`; the
    existing `smooth_step(...)` is half-cosine. Pass the same amplitude asset to
    a rigid-motion schedule rather than coding a second clock in the case.
11. Define essential constraints.
12. Define weak loads and boundary models.
13. Build operators or weak forms. Use model-first helpers such as
    `model.stiffness(...)` for standard registered assets, or operator-first
    constructors such as `operators.stiffness(...)` and
    `operators.combine(...)` when each contribution should be explicit.
14. Create and register an analysis step with `model.step(...)`. Pass an
    explicit `procedure=procedures...` only when overriding or making the
    Study's numerical preference visible. Legacy material/procedure-specific
    Step factories remain compatibility and expert implementation entrypoints,
    not parallel beginner workflows. The step should expose visible operators,
    such as `K U = F` or `(C / dt + K) T_next = C T_old / dt + Q`. For a
    nonlinear path, use `steps.automatic(...)` normally and
    `steps.fixed(...)` only for an intentionally fixed path.
15. Run `model.validate()` or `model.check()` before execution. When the case
    is an auditable artifact, write `model.write_ir(...)`.
16. Compile, assemble, and solve the step, or advance in time. For transient
    inputs, preserve the declared right-hand-side, operator, state, or output
    effect. The Procedure—not the Model—uses this declaration to decide
    whether a prepared operator remains valid.
    For sequential same-mesh thermal--mechanical analysis, solve heat first,
    declare `stage.predefine(T_solid, T, method="interpolate")`, and create the
    ordinary structural Step with `configuration=stage`. Enclose construction
    and solve in `with stage.field_transaction(displacement=u):` to restore
    downstream nodal fields on failure. See `docs/engineering_workflows.md`;
    this is a snapshot handoff, not a two-way coupled solver.
17. Solve to a `results.SimulationResult` as the standard completion path.
    Output may be declared while constructing the step and consumed without
    repeating it: `model.step(target=u, output="results.xdmf").solve_result()`.
    Passing the same request directly to `solve_result(output=...)` remains
    supported. For transient heat or dynamics, this writes the time series and
    attaches the logical XDMF/HDF5 dataset to the same result.
    Declare compact transient probes, integrals, or other scalar histories
    through `history=(results.probe_history(...), results.history(...))` on
    this same call; they are sampled after every accepted increment.
    A paused/restarted step may use the same call; the result identifies the
    artifact as a continuation segment and records its physical start time.
    Stateful small-strain J2, finite-strain J2 strong/affine-MPC, and creep steps
    use the same `solve_result(output=...)` call: raw quadrature state stays
    inspectable in the result, while explicitly recovered `*_CELL` fields enter
    the visualization dataset. The finite-strain J2 route additionally writes
    accepted provider-owned
    `F/P/S/MISES/SENER/ELENER/HARDENER/FP/PEEQ` rather than rebuilding them
    from a stateless material expression. For implicit
    creep, keep Newton convergence, maximum accepted CEEQ increment (and PEEQ
    for the experimental `CreepPlasticityMaterial` composition), and the
    optional endpoint creep-rate time-error tolerance as separate acceptance
    decisions. Declare a model unit system when time histories require a
    physical unit label.
    For local life-assessment input, opt into `material_points` on a serial
    Cartesian 3D creep Step. Select original cell IDs and quadrature indices,
    not partition-local indices or a different maximum for each field. Named
    `site.S`, `site.E`, state and `site.TEMP` histories retain full tensors and
    accepted physical time, independently of visualization frame count. Reuse
    the exact selection on restart; a history cannot be backfilled from the
    last field. See [co-located material histories](docs/material_point_histories.md).
    Convert reviewed rupture tables explicitly with `curve.in_units(...)`
    when their stress/time units differ from recorded histories; keep the
    histories unchanged and preserve the table's conversion evidence.
    Experimental serial finite-strain J2 Steps can consume named rigid contact
    pairs through the ordinary `RigidContactPair` asset, with fixed or
    normalized-prescribed tool motion. The strong-boundary and supported
    affine-periodic routes assemble the same total material-plus-contact
    residual and tangent; tool work, tangential history where admitted, and
    rollback belong to their accepted lifecycle. Geometry, integration and
    friction restrictions are combination-specific: consult the candidate
    matrix in `docs/guide/model_setup.md`, not the material's name alone.
    This does not extend contact to small-strain J2/Chaboche, mixed affine
    fields or distributed implicit execution. Nonuniform spatial accuracy and
    general energy closure remain separate verification gates.
    A modal result additionally retains relative eigenpair residuals,
    mass-orthogonality and stiffness-diagonalization errors. Mode fields use a
    deterministic largest-global-component-positive orientation so repeated
    runs can be compared without mistaking arbitrary eigenvector sign for a
    physical change. Their normalized amplitude is not a displacement unit.
18. Evaluate physical QoIs, diagnostics, and histories. Keep coefficient
    statistics distinct from assembled physical integrals.
    Expert implicit-contact observations may use `accepted_point_samples()`:
    `reference_positions`, current `slave_positions`, point IDs and
    `reference_weights` refer to the same unsmoothed trace. Check
    `measure_configuration`; reference-area pressure is not automatically
    current-area Cauchy traction. The owning Step must be at an accepted state.
    For experimental constant-normal plane augmentation, inspect both the raw
    mechanical-energy residual and the contact-aware residual, signed numerical
    normal work and its discrete absolute-work bound. Refine accepted increments
    before making an energy claim. An AL functional is not stored energy, and
    endpoint complementarity alone does not eliminate contact-onset work.
    With prescribed translation, tool work is external input and numerical
    relative-gap work is separate; never count the tool work twice.
    Optional multiplier acceleration belongs in Step numerical controls.
    Compare the complete accepted path, including partial contact, unloading,
    pressure and restart, before adopting it; retain the default when evidence
    for the intended contact regime is missing.
19. Write visualization/output artifacts and attach them to the result. The
    standard transient lifecycle performs this automatically; low-level
    `run(output=...)` remains available for expert loops.
    Format-specific connectivity belongs to the writer, not to the case or AI
    agent. For custom exports use `io.ResultWriter`; transfer fields through
    their spaces or explicit cell identities, never equal-length array guesses.
20. Apply `result.verify("exploratory" | "engineering" | "release")` and
    declare required quantities, histories, and artifacts. Add reference,
    invariant, discretization, or validation claims when the result will be
    described as verified or validated.

For an existing project, use `agentfem check` before a run. Use `doctor` for
environment setup/changes or runtime failures, and `upgrade` when investigating
migration findings. Review changes to scientific Python and recheck the
affected results; routine model edits do not require a migration audit.

Public discovery is progressive. `agentfem.public_api("core")` is the daily
engineering language; `"advanced"` adds campaigns, fracture, mechanics, and
learning bridges; `"expert"` exposes backend and extension seams. Calling
`public_api()` without a level preserves the complete 0.2.0 inventory.
Within the model facade, `models.model_api("core")` returns the recommended
engineering verbs, while `"advanced"` discloses deliberate lower-layer seams
and `"compatibility"` identifies historical aliases that remain executable but
should not be generated in new cases. Built-in Step providers publish their
accepted and required keyword contracts through `models.step_providers()` and
`agentfem capabilities procedures --json`. For an uncertain public call,
`agentfem capabilities --api fields.displacement --json` reads its installed
parameters. The complete discovery record remains available through
`agentfem capabilities --json`; routine known calls do not require repeating it.

For a collection of related cases, continue with:

21. Define a typed `campaigns.ParameterSpace` with bounds and units, directly
    or through a safe JSON campaign specification.
22. Create a deterministic design of experiments and fresh model variants.
23. Declare reusable scientific inputs such as source meshes, materials,
    loading bases, and observer plans so coverage and fingerprints are explicit.
24. Run serially, through `campaigns.local_processes(...)`, or as deterministic
    external shards; do not nest across-case processes inside within-case MPI.
25. Audit mesh/time/other refinement axes with explicit fixed coordinates and
    observable-specific convergence policies.
26. Require a named quality policy before admitting cases to a learning
    dataset; use a raw minimum trust level only for a project-specific policy.
27. Split the resulting `ScientificDataset` independently before training.
28. Validate a surrogate or reduced-order model, declare its applicability
    domain, and retain a high-fidelity FEM fallback where extrapolation would
    be unsafe.

For elastic finite rotations, choose `constitutive.saint_venant_kirchhoff`
explicitly and retain `model.step(...)`. The material declares its 2D
assumption; the Study must agree. Reference tractions, initial geometry
imperfections, accepted increments and reaction histories retain their usual
owners. See `docs/guide/geometric_elasticity.md`.

For a custom finite-strain history law, first check the admitted
[material-only workflow](docs/history_material_workflow.md). Implement the
local `UserMaterial` update and retain ordinary `model.step(duration=...)`;
do not duplicate Newton, quadrature transactions or output in a project Step
provider when the existing serial 3D/plane-strain route applies. For supported
3D reflection-symmetric laws, a plane-stress Study and explicit
`PlaneStressReduction` use that same workflow; do not truncate the 3D tangent
or hide thickness history in the case. Physical time
and normalized loading coordinate are distinct. Unsupported compositions
require separate development and verification, not project-level bypasses.
For prescribed uniform temperature, use `temperature=` with a positive kelvin
scalar or an existing scalar `histories.temperature` covering the physical
duration. This frozen one-way input shares the material trial/commit/restart
lifecycle; spatial fields and a heat solve are not implied.
The same Step accepts opt-in `material_points` for raw co-located `S/P/F/E_GL`,
state and prescribed-temperature histories. These are accepted-increment
observations, independent of field output cadence, using the existing Result
and restart contracts. `E_GL` denotes total Green–Lagrange strain, not a
mechanical strain-life input. See `docs/material_point_histories.md`.
For scalar fatigue postprocessing, declare a reviewed cycle or mechanical
strain-amplitude domain on `CoffinMansonBasquinCurve`; the latter uses
`from_strain_domain` and derives cycle endpoints without fitting parameters.

The physical-time small-strain UserMaterial Step also accepts `material_points`
for raw co-located `S/E` and named state, with the same accepted-history and
restart semantics. Total infinitesimal `E` does not imply a mechanical-strain
partition; this bounded route remains serial homogeneous 3D.

## Module Map

Package paths below are relative to `src/agentfem/`.

- Mesh import, named regions, tags, summaries, checks, and measures: `mesh/`
- Local coordinate systems and engineering reference points: `coordinates.py`
- Consistent numerical unit contracts: `units.py`
- External CAE mesh inventory/conversion and named-set manifests:
  `mesh/formats.py`
- Scope-aware Abaqus project migration and fail-closed scaffolds:
  `mesh/abaqus_migration.py`
- Study contexts: `studies.py`
- Numerical solution-procedure descriptions: `procedures.py`
- Executable architecture ownership inventory: `_architecture_contract.py`
- Model registry and checks: `models.py`
- Spaces and fields: `spaces.py`
- Time histories and scale factors: `amplitudes.py`
- Low-level dofs and vector access: `kernel/dofs.py`
- Constraints: `constraints/`
- Loads and natural boundary data: `loads.py`
- Constitutive laws and their queryable maturity catalog: `constitutive/`;
  woven-fabric surface response and in-plane energy: `constitutive/fabric.py`
- Provider-neutral director-shell local geometry: `mechanics/shell.py`; the
  experimental global woven membrane remains a Step provider, not a Model
  special case
- Engineering damage and life-assessment consumers: `assessments.py`
  Experimental specimen records and right-censored survival estimates use
  `LifeObservation` and `life_survival`; see `docs/life_observations.md`.
  `fixed_horizon_reliability` provides exact intervals for fixed-horizon tests
  when every specimen's horizon outcome is known.
  Compare frozen predictions using `life_prediction_errors`, submitting
  calibration and validation specimens separately and retaining model identity.
  (`creep_damage_from_result` separates optional quadrature subdivision from
  original-history sampling limits).
- Material library, assignment frames, plies, and laminate sections:
  `materials/`
- Boundary models: `boundary_models/`; solver-neutral analytical rigid
  surfaces, immutable projection evidence, and prescribed rigid motion live in
  `boundary_models/rigid.py` and remain separate from the contact law in
  `boundary_models/mechanical.py`. Projection uses positive-admissible,
  negative-penetration signed gaps and explicit validity/status evidence. The
  plane, circle/sphere, and infinite-cylinder implementations are exact
  analytical projectors. A cylinder's optional `axial_interval` restricts
  admission to its finite lateral interior; rim/end projection remains
  explicitly unsupported, without an implicit end cap.
  The oriented-triangle implementation is a reviewed
  exhaustive reference. `boundary_models/search.py` adds deterministic local
  and distributed-reference AABB/BVH paths whose exact leaves preserve the
  same ambiguity and facet-identity contract. The distributed path owns a
  facet shard per rank and reports its all-gather communication rather than
  claiming scalable routing. A second two-stage rank-AABB path performs sparse
  object all-to-all, reports avoided messages, and remains checked against the
  all-gather oracle. Projection-only surfaces are not silently lowered by the
  bounded plane-contact provider.
- Explicit stability composition belongs to `time/stability.py`. Body,
  material, cohesive-interface, and contact screens contribute named spectral
  upper bounds; the owning Procedure adds them before converting the total
  bound into a time increment. Explicit penalty-contact stability remains a
  separate Operator-side screen under `boundary_models/contact_stability.py`;
  its DOLFINx lowering consumes the reviewed trace and lumped mass but does not
  choose the whole-system time step.
  A finite reference Hex8 material may also provide a reviewed
  `constitutive.FirstPiolaTangentEnvelope`; the ordinary Step converts that
  material-domain declaration using reference geometry/mass. Without one,
  retain the caller ceiling. `dt="auto"` selects a fixed initial increment,
  not an adaptive nonlinear trajectory.
- Weak-form blocks: `forms.py`
- Assembly: `assembly.py`
- Operator families: `operators/`
- Time integration and whole-system explicit stability composition:
  `time/explicit.py`, `time/implicit.py`, `time/stability.py`, and runtime cadence
- Cyclic cohesive damage, cycle jumps and 3D crack observations:
  `fatigue_fracture.py`
- Method-neutral predefined 2D crack geometry, stable tip identity, analytical
  LEFM references, and stress-intensity evidence: `fracture_geometry.py`;
  solver-neutral interaction-integral samples, Williams fields, and reduction:
  `fracture_integrals.py`; DOLFINx field lowering: `fracture_fem.py`; all are
  publicly re-exported by `fracture.py`. The executable finite-element
  acceptance reference is `benchmarks.center_crack_mode_i_benchmark()`
- Structure-level cyclic peak/valley control uses
  `fatigue_fracture.global_cyclic_fatigue_step(...)`. It owns accepted cycle
  coordinates, post-damage equilibrium checks, automatic cycle cutback and
  bulk/interface restart. Use
  `fracture.FiniteStrainCohesiveEquilibrium(...)` for the native
  hyperelastic bulk-plus-interface Newton route; a custom equilibrium callback
  remains a supported extension boundary for other global formulations.
- Several disjoint cohesive cracks should be split together through
  `interfaces.split_conforming_named_interfaces(...)`, then lowered to one
  named force collection with `fracture.named_mode_i_cohesive_forces(...)`.
- Shared transient checkpoint envelope and partition identity: `checkpointing.py`
- Accepted/trial state protocols and generic transient state: `state.py`
- Stable Model facade and model-owned analysis-step entry: `models.py`
- Provider-owned scientific Step builders: `_step_builders.py`
- Analysis lowering and inspectable execution policies: `step_providers.py`
- Stateful nonlinear solid mechanics: `mechanics/`
- Algebraic problems and reusable step containers:
  `problems.py`
- Step incrementation and cutback: `steps.py`
- Solvers and convergence policy: `solvers.py`
- Scientific result/QoI/dataset bridge: `results/`
- Diagnostics: `diagnostics.py`
- Threshold events, first-passage localization, and censoring: `events.py`
- Output: `io.py`
- Element/integration policies: `elements/`
- Verification benchmarks: `benchmarks/`
- Versioned scientific records: `ir/`
- Structured validation reports and issue codes: `validation.py`
- Scientific claims, trust levels, and mesh/time convergence evidence:
  `verification.py`
  `history_errors` compares explicitly aligned histories, preserving units and
  source identity without fitting, resampling or bridging inadmissible gaps.
- Backend capabilities and compilation adapters: `backends/`
- Parameter spaces, sampling, case identity, and resumable execution:
  `campaigns/`
- Multi-axis, observable-aware convergence certificates: `convergence.py`
- Campaign-backed finite-difference response experiments: `responses.py`
- Unit/shape-aware learning data and simulation provenance: `datasets/`
- Quality-gated Campaign-to-field assembly for neural operators and other
  complete-field workflows: `datasets.FieldDatasetAssembler`
- Unified scientific-learning entry, including surrogate compatibility,
  neural-operator contracts, provider-neutral neural-field objectives, and the
  user-owned executor boundary. Neural energy providers may additionally
  declare independent training/validation/refinement integration through one
  `IntegrationPlan`:
  `learning/`
- Exact surrogate/ROM baselines, validation, applicability guards, and the
  0.2.x PINN compatibility API: `surrogates/`

For publication or sensor-aligned field evidence, use one
`surrogates.AffineCoordinateMap` with `datasets.fem_observation_sample`, then
convert to `datasets.RectilinearObservation`. Do not hide axis, scale,
reference/current configuration, or outside-domain masks in plotting code.
Dynamic-fracture research conditions can be exchanged through
`fracture.DynamicFractureEvidenceBundle`; its seal proves artifact integrity,
not scientific validation.

For cohesive research restarts, use
`interfaces.save_portable_cohesive_state(...)` and
`interfaces.load_portable_cohesive_state(...)`. The accepted state follows an
ordered physical facet key across facet order and MPI rank-count changes, and
the writer rejects inconsistent owner/ghost histories. For a split mesh, the
same `fracture.mode_i_cohesive_force(...)` call selects serial or MPI execution;
`step.save_checkpoint(..., portable=True)` retains coincident independent
nodal identities and cohesive history across rank-count changes. The MPI path
uses a one-time physical-node owner schedule and sparse `MPI_Alltoallv`
trace/force payloads. For conforming 2D cell regions,
`interfaces.split_conforming_cell_interface(...)` derives the checked path
without a hand-written facet list. This is not yet a 3D or extreme-scale
neighbor-collective scalability claim.

## Design Principle

For admitted response-only Explicit Hex8 cases, declare numerical inertia with
`model.step(mass_scaling=time.FixedMassScaling(...))` or a
`time.InitialMassScaling` reference-operator estimate or a
`time.TargetIncrementMassScaling` bound-provider policy. Do not make a previous
case's nodal-factor NPZ a prerequisite for a new mesh. Core combines named
operator bounds, enforces the explicit mass budget and owns State; providers
remain responsible for the validity of their material/contact bounds. See
`docs/response_material_workflow.md` for the experimental scope.
Initial reference planning uses the actual mesh and declared contact/bond
assets; it is not a whole-path nonlinear stability certificate.
Use the preparation report's physical/numerical increment diagnostics to locate
the limiting reference contribution. Do not reinterpret that diagnosis as a
certificate for a damaged or deformed configuration.

For accepted response-Hex output, call `step.accepted_material_fields()` and
`step.accepted_contact_evidence()`, then use the ordinary result writer.
Named material variables come from the material's state schema; contact records
declare force/moment conventions and coverage. These read-only observations
neither advance state nor establish scientific verification. Configured
`model.step(history=...)` requests also apply to plain `step.run()`; substeps
publish custom histories only at accepted macro stations.

For long custom transient loops, use `results.AcceptedHistoryJournal` when
repeatedly rewriting the accumulated JSON history dominates reporting. Append
new accepted stations through `append_records`, then publish the returned tip
with status. Retain normal checkpoints for restart and publish ordinary final
result artifacts; the journal neither commits state nor certifies physics.

The bounded serial/MPI finite-Hex route accepts an equal-stiffness elastic
`cohesive_force` plus one registered translating-plane contact boundary model
through the same `model.step`. Their trace nodes must be disjoint. Both remain
separate scientific assets; the common Procedure owns the summed stability bound,
accepted energy ledger and joint recovery. See `examples/finite_hex_bond_contact.py`.

For the experimental nonmatching elastic-interface route, retain independent
P1 trace dof maps, construct `interfaces.pair_nonmatching_triangles` and
`fracture.nonmatching_cohesive_force`, then supply `cohesive_force=` to the
ordinary linear-static `model.step`. See `docs/nonmatching_interfaces.md` for
the deliberately bounded geometry, work and restart contract.

The workflow should be easy for a human researcher to read and easy for an
agent to audit. A simulation file may call reusable helpers, but it should still
show the finite-element meaning of each step.

Prefer `model.tree()` and `model.manifest()` before a solve when an agent,
reviewer, or notebook user needs to inspect the current model state.

Beginner workflows should begin with `agentfem.public_api("core")`: studies,
mesh, models, fields, materials/constitutive behavior, constraints, loads,
steps, results, and verification. Campaigns, datasets, learning, fracture,
operator-first construction, and direct problem/time containers are deliberate
advanced disclosures, not additional beginner routes. Expert backend, form,
assembly, IR, and extension modules remain available without appearing in the
first modeling vocabulary.

The tier inventories, Model verbs, CLI commands, and machine workflow stages
have one dependency-free source in `_api_contract.py`. Do not duplicate these
lists in a frontend, Skill, generated manifest, or documentation script.

First-level Python modules are reserved for the main FEM workflow. Subpackages
hold reusable asset families, such as constitutive laws, material records,
boundary models, element policies, operator families, and benchmarks.
Low-level implementation helpers such as `constraints/boundary.py` and
`kernel/dofs.py` should not be featured in beginner workflows.

## Reliability and Support Boundary

Reliability observation occurs after the CLI command and does not own Model,
Procedure, State, Backend, or Result. Automatic events use an exact privacy
whitelist and must never serialize scientific inputs or outputs. Local
diagnosis reads the structured execution record. Rich support evidence is
sanitized, integrity-sealed, and remains local unless the user explicitly
submits it. A failed collector must never fail or materially delay a solve.

## Reusing a working FEniCSx implementation

Keep its mesh, spaces, boundary data and time/solver choices initially. Adopt
one integrated form at a time with `operators.from_ufl`, compare assembled
operators and solutions, then replace recurring terms with named operators.
Compose `OperatorForm` objects before taking `.expression`; `(M / dt + K).expression`
is valid, whereas a raw UFL Form does not support `M.expression / dt`.
For external cell/coordinate arrays use keyword-only `mesh.from_arrays`; retain
the original coordinate element and node ordering. This is a low-level reuse
route within the public workflow, not a competing physical Study language.

High-order mixed-component boundary and output fields may use
`spaces.independent_subspace(W, i)`; preserve their physical field by explicit
interpolation, not by assuming identical coefficient order.

For serial P1/Q1 imported node identity, use `spaces.locate_input_nodes` rather
than coordinate matching. Source node labels must first be mapped to the mesh's
input indices. Extract a tagged boundary through
`interfaces.reference_trace_from_boundary`; explicitly request
`geometry="bilinear"` for a warped Q1 face, never substitute triangular P1 traces.

## Custom stationary equations

Use a physical Study when it fits. Otherwise keep the unknown, boundary
conditions and source visible, as in [two manufactured problems](examples/custom_weak_forms.py).
The example runs with an installed JIT runtime and writes two XDMF fields.

| What is missing? | What to supply |
| --- | --- |
| A linear term | Add `operators.from_ufl(a, name="reaction")` to a compatible matrix operator. Use `problems.linear_system(K, F, unknown=u, constraints=...)`. |
| A nonlinear law | Build the residual with the live `u.value` and `u.test`. Pass `operators.from_ufl(R, name="balance", role="residual")` to `problems.nonlinear(balance, u.value, constraints=...)`. Omit the Jacobian for automatic differentiation. |
| Coupled scalar laws | Split `w.value` and `w.test` for a named mixed unknown. Pass the bundle to `problems.nonlinear(R, w)`. For time dependence see `agentfem capabilities --task mixed-transient`. |
| Vector and scalar blocks | `fields.mixed_unknown(domain, degrees={"A": 2, "b": 1}, vectors=("A",))`. Split by block with `ufl.split`. Pass the bundle as `unknown` to retain names. |
| Incompressibility | Use `fields.velocity_pressure`. For closed flow check net flux, pressure reference and local divergence. See `--task mixed-flow`. |
| Fourth-order equation | Use `--task split-biharmonic` only when both boundary traces are known for the split. |
| Second order in time | Use [Newmark for fixed linear operators](docs/guide/ufl_adoption.md#second-order-transients). Supply initial field and velocity; the driver solves for initial acceleration. |
| Evidence | Call `problem.solve_result()`, compare the named field with independent data, attach a verification claim and check refinement. Solver convergence alone is insufficient. |

The [eleven benchmark families](docs/pdeagent_bench.md#boundaries-of-the-adapter)
describe a fixed adapter, not eleven general Study factories. Heat and linear
elasticity have physical Studies. Poisson, Helmholtz, convection–diffusion,
reaction–diffusion, scalar wave and Burgers use scalar operators and appropriate
time integration. Stokes and Navier–Stokes need mixed spaces and a pressure
reference where applicable. The biharmonic adapter uses a split formulation;
its boundary conditions do not represent every fourth-order problem.

On precompiled targets, each integral must match an installed kernel, including
loads, tangents and diagnostics. Use `agentfem capabilities --task missing-forms --json`
for a read-only preflight. If any are missing, stop and request a
[reviewed supplement](docs/guide/ufl_adoption.md#adding-reviewed-weak-forms-on-windows)
or ask to use a JIT target. Never change physics, install unapproved code or
silently switch targets.

## Reviewed legacy VUMAT sources

For explicitly reviewed strain-history-only sources, use
`constitutive.StrainHistoryRuntime` with a material declaration rather than
project-owned ctypes, polar wrappers or a second time loop. All unused input
channels and material-domain limits must be declared; this is not general VUMAT
emulation. See [strain-history runtime](docs/strain_history_runtime.md).

For long serial transient projects, `project.execute_step` may handle accepted
journals, partial status, final checkpoints and publication around an already
constructed Step. It never selects physics or replaces `model.step`. Use
`results.export_accepted_response` for supported accepted cell-response fields.
Trusted custom Fortran bundles use `constitutive.build_native_libraries` with
an explicit source manifest; ordinary legacy VUMAT sources retain
`constitutive.compile_vumat`. See [lean project execution](docs/project_execution.md).

Inspect a source with `agentfem inspect-user-material --kind VUMAT` before
explicitly trusting and compiling it with `constitutive.compile_vumat`.
Supply every physical channel through `VumatBatchInput`; retain returned state
only after the enclosing increment is accepted. This experimental batch bridge
does not infer objective kinematics or a stable increment. Reuse
`explicit_user_material` and the existing Step lifecycle for a separately
verified global adapter. See [the compatibility boundary](docs/abaqus_user_material_bridge.md).
