# Response-only materials in an ordinary Step (experimental)

`constitutive.explicit_user_material` adapts a trusted user callback without
inventing a tangent or fixing the number of internal variables. The callback
receives a `MaterialPointArrayBatchInput` and returns an
`ExplicitMaterialBatchOutput`. Core validates the response, publishes trial
fields, and commits only after the complete increment succeeds. The callback
must not mutate accepted history or commit global state.

```python
material = constitutive.explicit_user_material(
    state_schema=schema, update=user_update,
    identity={"law": "my_law", "revision": "pinned-source-hash"},
    density=physical_density,
)
model.material(material)
step = model.step(
    target=u,
    element_policy=elements.uniform_strain_hex8(
        kinematics="finite_strain", hourglass_modulus=modulus,
    ),
    dt=dt, steps=steps, time_increment_ceiling=reviewed_ceiling,
    stress_free_initial_state=True,
)
result = step.solve_result()
```

The runnable `examples/response_only_material.py`
example supplies a small external elastic callback and moving tools, then saves
an accepted checkpoint and material arrays. It requires no confidential assets.
Run it with the installed package and an explicit fresh `--output` directory.

Checkpoint cadence belongs to the Procedure, not a case-specific stepping loop.
Pass `checkpoint=checkpointing.every(5000, directory="run/checkpoints")` to
`model.step(...)`. The policy saves accepted states at absolute increment
multiples and at the final increment. After `step.load_checkpoint(path)`, call
`step.run()` or `step.solve_result()` normally: a restart between stations does
not shift the schedule. A partial `run(until_step=...)` does not create an
unscheduled checkpoint; call `save_checkpoint(...)` explicitly when that pause
must be retained. The response-only provider retains its serial-only boundary;
scheduled saving does not add MPI portability.

For append-only scalar reporting, use the existing accepted event stream rather
than repeatedly calling `run(until_step=...)` just to inspect the last record:

```python
journal = results.AcceptedHistoryJournal("run/history.jsonl")
result = step.solve_result(progress=journal.reporter(step, every=10))
result.metadata["accepted_history_journal"] = journal.summary()
result.add_artifact("accepted_history", journal.path)
```

The observer copies an already evaluated history frame; it does not evaluate
the material, own state, or create a checkpoint. It samples absolute increment
multiples and the final increment, regardless of terminal display cadence.
`every` must be a multiple of `history_every`; stale frames are rejected, not
relabeled with the current time. Use the normal `history=(results.history(...),)`
solve argument for additional scalar channels. Start a new journal after
restart. This observer is serial-only and also works with ordinary explicit,
implicit-dynamic and heat Steps. An output failure is raised after numerical
acceptance: stop the run, save the accepted state if possible, and resume with a
new journal; do not retry a poisoned writer. It does not silently roll back an
already accepted physical increment.

The current admission is serial, three-dimensional, one full-domain material,
and finite uniform-strain Hex8. It starts from a stress-free, virgin state.
Multiple `RigidContactPair` model assets may use planes or frictionless
cylinders with prescribed translation. For sliding against a plane, pass
`friction_coefficient` and `tangential_penalty` together. Keep full Gauss
traces, physical mass or fixed scaling, and supply an increment ceiling
covering both normal and tangential stiffness. Do not combine plane friction
with deformable contact, bonds or automatic mass preparation on this route.
Cylinder projection retains the existing backend's
geometric limitations; this does not add end-cap, self-contact, or general
ALL EXTERIOR enforcement. Rotation, external loads, constraints, eigenstrains,
regional material dispatch and MPI are refused by this provider.

One `boundary_models.deformable_contact_pair` is admitted with explicit
bilinear Q1 traces, independent node maps and candidate selection. It reuses
the existing one-sided reference-area penalty operator, including conservative
path rejection. It is not symmetric ALL EXTERIOR, self-contact or hard contact.

`interfaces.reference_trace(..., geometry="bilinear")` preserves warped Q1
faces. `interfaces.initial_nodal_bond` binds an explicitly eligible, coincident
node set once; `fracture.nonmatching_cohesive_force` passes that pairing to the
Step as `cohesive_force`. Only isotropic elastic bonds are admitted here. The
default `bond_contact_policy="disjoint"` rejects shared trace nodes;
`"independent"` explicitly adds the declared contributions without switching,
rebonding or silently disabling either law. One-sided integration still needs
refinement and side-swap assessment.

Optional `boundary_models.RigidContactTracePolicy` selects Gauss or nodal
integration. Only uniform frictionless nodal laws may coalesce coincident
quadrature nodes by summing their reference areas. A cylinder transverse-strip
bound requires an explicit unit direction, displacement budget, and compatible
nonrotating motion. The budget is checked over every displacement node before
each evaluation; exceeding it rejects the trial rather than omitting contact.

`bulk_viscosity=elements.BulkViscosityPolicy(...)` selects the existing
volume-equivalent length rule. Its reference density must equal the physical
material density. Artificial viscosity work is not constitutive dissipation.

Optional `mass_scaling_factor` is a finite scalar or a nodal array of factors
at least one, in the current serial displacement-node order. It changes only
numerical inertia, not physical material density. Restart verifies inertia
identity; changing nodal order or scaling is not a portable continuation.
The summary records added mass. A successful scaled run does not establish
quasi-static accuracy or mass sensitivity.

For new cases prefer the explicit numerical policy:

```python
mass_scaling = time.FixedMassScaling(factor=2.0, maximum_added_mass_ratio=1.1)
# Pass mass_scaling=mass_scaling to model.step(...).
```

The numbers above illustrate the interface, not a universal recommended mass.
For a measured counterexample see `tests/test_scaled_contact_inertia.py`.
Push one face of a unit cube with a penalty plane through 0.01 at constant
speed V. A zero-stress material isolates contact and inertia: the loaded
nodes carry mass m = 0.5 times the local factor, k = 100, ω = √(k/m).
Before separation, penetration is V sin(ωt)/ω and tool work is
m V² (1 − cos(ωt)). Check both reactions and work at ten stations, and
end velocity, penalty energy, zero friction and work balance at dt = 0.001.

| Travel time | End force change, +0.25% total mass | End force change, +50% total mass |
| --- | ---: | ---: |
| 0.1 | 0.19% | 20.47% |
| 0.2 | 2.43% | 317.44% |

The longer test ends closer to separation and has a smaller reference
force. Each trajectory closes energy within 0.01% of input work, yet
the large change fails the physical comparison. The 3% limit on changes
in final force, work and kinetic energy is for this small-perturbation
test only. For damage or sliding, also check onset, dissipated energy and
frictional work against the original mass at matched physical stations.

**Opening and recontact.** The same test file restarts in free flight.
At constant tool speed V the face leaves at π/ω with speed 2V. The tool
speeds up from 0.01 to 0.04 at t = 0.30, closes the free gap at relative
speed 0.02, then drives a second half sine pulse. For physical mass and
1.5× loaded-face mass, check all four transitions within one step, peak-
normalized penetration error below 1e-4 and exit velocity, kinetic energy
and tool work against the analytical solution. This tests the penalty law,
not a hard-contact impact law.

For a model with declared units, the built-in explicit energy and work
histories use force × length. Project publication includes the samples.
When writing a standalone manifest for comparison, use
`result.write_manifest(path, include_histories=True)`. A history name and
sample count alone are not a curve. Keep custom history units explicit.

For a damage study, keep the physical density in the constitutive model.
First halve the time step without changing mass. Then change the mass at
the original time step. Repeat at a second loading rate. At common times
compare each tool reaction, penetration, cumulative work, kinetic energy
and each damage mode. Report the first positive damage as an interval
between observations. Normalize curve differences by the peak absolute
reference value of that channel; report absolute changes for zero channels.
Do not equate internal work with damage dissipation.

**Separate inertia from loading rate.** In the rate-independent sliding
test below, multiply every mass by a² and both duration and time step by a.
At matched travel the accelerations divide by a², so the inertial forces
and kinetic energy must agree. The test uses a = √1.5 and compares force,
penetration, peak compression, damage loss, frictional work, tool work and
kinetic energy at 20 stations (peak-normalized error below 1e-9). This is
a control for the solver. It does not justify changing mass at fixed speed,
or predict equivalence with local scaling, viscosity or rate dependence.

For example, in a local two-platen compression screen with a
rate-dependent user material, doubling the lumped mass on one face
(+50% total) changed cumulative work by less than 0.4% of peak, but
the kinetic-energy curve by over 40% and the first observed damage
by one sample at the faster rate. A work-only gate would miss this.
This observation is from a private material, not a portable benchmark
or a recommended scale factor.

Reproduce the public sliding control with
[`test_scaled_sliding_damage.py`](https://github.com/haoming-luo/agentfem/blob/98520803d9995b8b489821a9676c63b962b7dae6/tests/test_scaled_sliding_damage.py).
Two planes press a unit cube in X and slide together in Y. Under symmetry
each half moves inward by x and has mass m. With the prescribed inward
speed V, the normal reaction is N = 100(Vt − x). Solve
`m x'' = N − min(80x, 0.1)` and `m y'' = 0.2 N` independently.
The normal approach remains monotone and the tangential motion stays
in sliding. Subtract elastic slip rate `0.2 N'/200` from relative speed
when computing frictional work. The damage law is a one-path verification
fixture, not a material recommendation.

At 20 matched times for each duration, compare the seven curves with
this reference. With step 0.00025 the friction-work tolerance is 0.3%
of its peak; halve the step and require the error to fall by at least
45%. Require peak-normalized errors below 0.005% for damage dissipation
and 0.001% for both normal reaction and penetration, peak compression,
tool work and kinetic energy. Increasing total mass by 0.5% changed
the seven curves by at most 0.95% in the two tests. Increasing it by 50%
changed damage dissipation by 66.8% and 26.9% for durations 0.1 and 0.2.
Each altered mass has its own correct numerical solution; agreement with
that solution does not demonstrate equivalence to the physical mass.

**Local scaling.** The [two-face check](https://github.com/haoming-luo/agentfem/blob/07d315b0637e55ee3584fbc687dde8add1d8a34e/tests/test_scaled_sliding_damage.py)
adds mass to the four nodes
on the left only. Compare both ends, not just the net force. The independent
reference integrates mean translation and tilt on each face. Unequal
sliding displacements give a shear gradient: even with only Cauchy stress
σxx, the nominal stress Pxy is −σxx Fyx for this plane motion. Assuming
parallel faces passes the force check but misses maximum penetration.
The peak is taken at the same face quadrature positions as the solver.
Bracket initiation between consecutive accepted steps, using the known
elastic work at onset for this monotone law only.

| Duration | Added total mass | Left / right reaction change | Damage dissipation change | Friction work change |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.25% | 0.167% / 0.006% | 0.473% | 0.041% |
| 0.2 | 0.25% | 0.538% / 0.027% | 0.164% | 0.134% |
| 0.1 | 25% | 11.73% / 0.41% | 33.13% | 2.86% |
| 0.2 | 25% | 44.02% / 2.10% | 13.46% | 10.25% |

Each change is the maximum absolute difference at 20 matched tool positions
divided by that channel's physical-mass peak at the same loading rate.
The smaller perturbation passes the 2% screen on this fixture. The larger
one fails even though its own equations are solved accurately. Neither
percentage is a universal mass budget. Recheck on the intended mesh and load.

For the admitted zero-displacement/zero-velocity initial state, the built-in
`time.InitialMassScaling(target_increment=..., reference_modulus=...,
maximum_added_mass_ratio=...)` generates a fixed numerical mass directly from
the current mesh. `reference_modulus` is a stress-unit bound on the declared
reference `dP/dF`, **not automatically Young's modulus**. The software combines
the uniform-Hex body/hourglass reference estimate, isotropic elastic bond,
each rigid penalty trace, each initial deformable-contact candidate neighborhood,
and initial linear bulk viscosity. It reuses the actual force trace adapters;
no prepared inertia file or case-written nodal assembler is needed.

Its `mass_scaling_preparation` report identifies all contributions and candidate
coverage. The deformable estimate bounds nonnegative frozen Q1 interpolation
on initial candidate facets; shared vertices are counted once per secondary
point. It does not bound the derivative of moving closest-point projections,
later contact neighborhoods, curved negative geometric stiffness, damage
softening or nonzero-velocity quadratic viscosity. This is explicitly a
**reference-model initial estimate**, not an all-state tangent inferred from
an arbitrary user material. It leaves the explicit step ceiling, cutback,
energy ledger and sensitivity obligations in place. Its mass remains fixed;
use the provider policy below for reviewed evolving bounds.

To see what a larger target would cost, inspect the **physical** mass report:

```python
diagnostics = step.mass_scaling_preparation["increment_diagnostics"]
for row in diagnostics["physical_mass"]["initial_mass_costs"]:
    print(row["target_increment"], row["nodes_scaled"],
          row["added_mass_ratio"], row["exceeds_added_mass_budget"],
          row["exceeds_declared_ceilings"])
```

The rows compare 1, 1.1, 1.25, 1.5 and 2 times the policy target, starting
from physical mass each time. The ratio is added mass divided by physical
mass (1 means twice the original total mass). Stiffness demand grows with
the square of the increment; damping demand grows linearly. Compare
`nodes_scaled` with `node_count` before focusing on a few small cells.
`exceeds_declared_ceilings` names the step, active operators and known
strain-history material limits exceeded by that target. An empty list does
not replace the material's runtime checks. These estimates neither change
the run nor establish accuracy at a larger step.

For a completed run, start with `agentfem show path/to/result.json --summary --json`.
Under `numerical_inertia.physical_mass_reference`, compare `requested_increment`
with `selected_increment` (the initial estimate **before** adding mass).
If `nodes_above_roundoff_band` is close to `node_count`, a local mesh fix
alone is unlikely to resolve the limit. The raw count of strict excesses
is still available in the full report. A budget error gives the required
and allowed ratios; review the time grid instead of silently raising the budget.

To locate a restriction in the input mesh, read
`diagnostics["physical_mass"]["controllers"][0]`. For this node and direction:

- `contribution_demand_ratios` separates body, contact, bond and damping
  demands at the requested increment. Their order can change with the step.
- `leading_body_cells` lists up to three mesh input cell indices (zero-based,
  not external element labels), reference centers and fractions of **only**
  the assembled body/hourglass row. The list can sum to less than one.
  A large contribution does not by itself mean an element is defective.

To check whether only a small region limits the step, look at
`diagnostics["numerical_mass"]["regional_screen"]`. It keeps the planned
mass fixed and compares 1.5× and 2× the **requested step**, not the
mass-scaling target. Each candidate reports:

- `cells_with_row_headroom`: all eight nodes meet the initial row estimate.
- `interior_cells`: those remaining after excluding contact and bond trace
  nodes and one shared-node ring around the excluded or limiting cells.
- `exceeds_shared_ceilings`: known step, body or material ceilings that
  prevent using this interval even in the interior.

For example, a mesh can have many interior cells but no room to skip
material updates because the material already uses its maximum interval.
The screen does not track subsequent damage or switch on local stepping.

`time.TargetIncrementMassScaling(target_increment=..., bounds=provider,
identity={...}, maximum_added_mass_ratio=...)` instead computes nodal factors
from `MassScalingBounds(stiffness={...}, damping={...})`. Its immutable
`MassScalingRequest` provides physical nodal masses, reference coordinates,
cell-to-node layout, accepted displacement/velocity, current factors, time and
the exact required contribution names. There is no precomputed-file dependency.
The provider is trusted deterministic code and must supply all named body,
hourglass, cohesive, contact and damping contributions applicable to the Step.
The code validates coverage and arrays, not the mathematical correctness of a
user's estimate. Bounds are unscaled diagonal majorants for symmetric PSD
stiffness and lagged damping, not previously mass-scaled eigenvalues. A user
material's initial elastic stiffness need not bound a damaged nonlinear path.

`update_every=None` plans once before execution. A positive integer updates at
macro increments `1, 1+n, ...` in the existing transaction; substep retries do
not shift this schedule. The provider must cover evolution between evaluations.
Mass never decreases, and a budget breach rejects rather than silently clips
the proposal. Velocity remains unchanged and the artificial energy/momentum
inputs are recorded separately from external work. Restart checks provider,
policy and layout identity. This is serial and not partition-portable.
`dt` remains explicit and cannot exceed the target used for planning. A policy
neither selects the time step nor proves physical accuracy or full-path
stability. Do not combine `mass_scaling` with legacy `mass_scaling_factor`.

Ordinary completion now accepts
`model.step(..., output="fields.xdmf", history=(request,)).solve_result()`.
The existing writer owns connectivity and attaches U/V/A to one grid per time;
additional material fields still require explicitly named accepted-state data.
Substep retries retain the built-in physical work ledger at accepted fine
increments. Pure configured history requests are evaluated once at each
accepted macro station, after all retries succeed; rejected branches do not
publish user observations. Observers must not mutate the model or accepted
state. Final-only output does not reconstruct an animation of increments that
were not stored.

Inspect the accepted loading history, not only the final kinetic-energy ratio:
a small endpoint value can hide substantial intermediate inertia. Numerical
kinetic energy belongs in the dynamic balance; its physical-mass and added-
inertia components are separate diagnostics, not interchangeable measures.
State the denominator and a near-zero rule for any ratio. In particular, do
not label internal work as recoverable energy or infer quasi-static validity
from an exactly closed numerical ledger. Compare the response under controlled
inertia/time-grid changes before making that scientific claim.

For scaled response materials, `show --summary --json` also reports
`numerical_inertia.inertia_history`. Compare `peak_ratio` with `last_station`.
The full `result.metadata["transient"]["inertia_history"]` includes the
kinetic-energy peak and the contribution of added mass at the computed
velocity. Use the recorded time, not a guessed increment number. A missing
ratio is unavailable, not zero. These diagnostics do not grant verification.

For a separate journal segment or an older run without this summary,
from a checkout run `python tools/inspect_scaled_inertia.py RUN_DIRECTORY`
on a scaled response-material run with `report.json` and a journal.
It checks the journal count and digest, then reports the peak kinetic
energy, peak kinetic / absolute external work and last saved station
separately. Only the ratio excludes stations at or below 1% of peak
absolute external work. The added share uses the same velocities for both
masses: it is **not** the response of an unscaled run. Each journal segment
stands alone; peaks between saved stations are unknown.

The caller's increment ceiling is **not a stability certificate**, including
when contact and damping are present. This provider does not select an automatic
stable step. Internal work is reported as work, not relabelled stored energy.
`completed` does not imply independent physical verification.

`operator_increment_ceilings` may explicitly distinguish `body`, `rigid_contact`
and `deformable_contact` limits; omitted roles inherit `time_increment_ceiling`.
Every declared limit must be finite and at least the actual `dt`, and a contact
override requires that asset. Body damping reduces the declared undamped body
ceiling, so setting the body ceiling equal to `dt` can correctly reject a damped
increment. This option preserves distinct operator assumptions rather than
silencing damping checks; it does not certify their chosen numerical values.

`time.ExplicitSubstepPolicy` enables bounded dyadic retries for typed contact
path failures and optionally material cutback requests. Intermediate work is
recorded along accepted subincrements; a terminal failure rolls back the whole
macro increment. This serial path requires `history_every=1`. Ordinary unknown
exceptions remain failures, not reasons to keep trying. Retry counts describe
the current process and are not a cumulative restart history.

`elements.ExplicitHexBodyKernel` is an optional trusted execution extension.
It receives immutable arrays and fixed reference geometry, not finite-element
Fields or commit operations. Core retains increment checks, output validation,
trial publication and acceptance. The kernel identity participates in restart
admission. This removes the need to replace global methods for fused body
arithmetic; it does not itself prove a native kernel mathematically equivalent
or faster. Private constitutive constants and native binaries remain external.
An optional `prepare_kinematics` callback fuses the mean gradient and the
reference-perturbation sufficient screen. It must not certify cell validity
from the mean determinant alone. Uncertified cells retain core affine and
Bernstein checks, and all mean gradients retain positive-determinant admission.
`evaluate_viscosity` optionally replaces only the admitted bulk-damping
arithmetic. It receives immutable physical coefficients and a reference
fallback; core validates force, power and damping-bound outputs and keeps
artificial damping separate from constitutive dissipation.

The tests exercise ordinary Step selection, response contracts, moving-tool
work, damping/scaling combinations and exact checkpoint continuation on tiny
meshes. They do not establish full industrial-case equivalence or speed.

`boundary_models.Q1ContactExecution` supplies instance-local trusted closest
point, closed-solid classification, conservative distance-bound and swept-path
callbacks. Core still selects candidates,
resolves ambiguities, constructs forces and owns transactions. Callback results
are structurally checked; this is not a proof that a plugin found the global
minimum or classified a solid correctly. Identity is included in contact
restart admission. Reference fallbacks and refitted geometry keep the same
instance configuration; unrelated models are unchanged.
Distance and swept certificates are trusted numerical algorithms, not arbitrary
heuristics: uncertain geometry must use the reference proof or remain
unresolved. A false separation certificate can skip a physical contact and is
not made safe merely by returning a well-shaped boolean array.
An optional `project_batch` callback receives validated query arrays, search
options and an instance-bound reference fallback. It may accelerate complete,
strictly ordered candidate sets, but must preserve candidate budgets, ties,
trace/normal ambiguity and query-indexed errors. Core checks returned facet
identities, bilinear weights, reconstructed points, distances and unit normals
in batches. This transport check does not prove global minimum ordering. No
callback may replace global geometry methods or modify another model's search.

`interfaces.project_reference_points` and `propose_reference_adjustment`
support explicit pre-model preparation. Adjustment returns a proposal, never
mutates a live bulk mesh, and does not infer bond eligibility. Apply through
original node identities, validate affected bulk cells and rebuild pairing.

`step.accepted_material_fields()` returns detached read-only cell records for
export: state schema, internal variables, Cauchy stress, deformation gradient
and cell identity. It rejects an active trial. Private state-variable names and
their interpretation remain the external material provider's responsibility.

Use the reusable cell-data adapter instead of private dof-indexing loops:

```python
accepted = step.accepted_material_fields()
stress = results.cell_field_from_values(
    mesh, accepted["cauchy_stress"], name="cauchy_stress",
    cell_keys=accepted["cell_keys"],
)
with io.ResultWriter("fields.xdmf", mesh, (u, stress)) as writer:
    writer.write(accepted["time"])
```

`cell_field_from_values` requires one finite scalar/vector/tensor per cell in
this serial workflow. Optional keys are original mesh input cell indices, not
external element labels; missing, duplicate or foreign keys are rejected.
It writes detached DG0 values through the actual cell-to-dof map in one array
operation. It does not average material points, smooth interfaces, infer units
or interpret damage columns. Add units and processing evidence to
`SimulationResult.add_field` when publishing the field as a scientific result.
The writer retains reference coordinates and all attributes on one grid, so
ParaView Warp acts on the complete dataset.

For delivery of a 3D solid result, the independent reader check can also
require volume cells:

```sh
pvpython tools/check_paraview_warp.py fields.xdmf --vector Displacement --cell-dimension 3
```

Use the actual exported vector name. This checks one mesh, cell types/dimensions,
complete displacement and Warp coordinates; it does not certify mesh Jacobian
quality or physical accuracy. Two-dimensional models should request dimension
2, not be forced into the solid check.

`material_storage="owned_arrays"` is an explicit serial execution option for
this bounded Procedure. Immutable accepted arrays are the single material-state
owner; quadrature Functions are internal publication buffers. User material
callbacks must consume the supplied request only, not capture/read internal
quadrature Functions. Use `accepted_material_fields()` for observation and the
ordinary checkpoint API for persistence. Those boundaries publish accepted
data; rollback restores the accepted owner. Arbitrary internal-field observers
are not supported in this mode. The default `"fields"` keeps ordinary field
ownership. Both modes retain material validation and finite checks; this
choice does not change the law, time step or inertia. Multiple named state
variables are supported, not a fixed material-specific history length.

The optional `agentfem[exact-geometry]` extra uses GMP rational arithmetic for
exact Q1 fallback predicates when installed. Without it, standard-library
`Fraction` remains available. Selection happens once on import; no case replaces
global geometry functions. `boundary_models.exact_geometry_arithmetic()` reports
the selected library/version. Both paths interpret binary64 inputs exactly;
this is not a tolerance relaxation or a geometric approximation. See the
[gmpy2 rational documentation](https://gmpy2.readthedocs.io/en/stable/mpq.html).

## Public material-frame utilities

User providers may import `constitutive.polar_strain_increment` and
`constitutive.push_corotational_stress` without depending on private module
paths. The first returns a `CorotationalIncrement` with tensor strain (including
tensor shear), endpoint material-to-spatial frames and an explicit `method`.
Inputs are finite real batches of shape `(points, 3, 3)`; total deformation
gradients must preserve orientation and be well-conditioned, and optional
`reference_frame` values must be proper orthonormal axes in the same batch
layout. Masked components are rejected, not silently unmasked. Returned arrays
are detached and read-only; the helper does not own material state.

```python
kinematics = constitutive.polar_strain_increment(
    request.deformation_gradient_old, request.deformation_gradient_new,
    integration_rule="exact",
)
# The user's constitutive update consumes kinematics.strain_increment and
# accepted material history, then returns local symmetric Cauchy stress.
spatial_stress = constitutive.push_corotational_stress(
    local_stress, kinematics.frame_new,
)
```

The declared path is linear in right stretch. `exact` integrates that path;
it does not reconstruct an unknown history, equal `log(U_new)-log(U_old)` for
general noncommuting stretches, or certify a vendor's VUMAT increment. The
opt-in `midpoint` rule has a separate method identity and second-order
subdivision evidence. Include the chosen rule and material axes in provider
identity. Stress rotation does not change Cauchy stress into Piola stress;
core owns the latter conversion in the element route. These helpers imply no
constitutive energy decomposition, tangent, or automatic stable increment.

The separation follows the general distinction between kinematics and material
updates described by [MOOSE finite-strain kinematics](https://mooseframework.inl.gov/source/materials/ComputeFiniteStrain.html)
and [VUMAT local-coordinate conventions](https://docs.software.vt.edu/abaqusv2025/English/SIMACAESUBRefMap/simasub-c-vumat.htm).
Their different increment algorithms are not presented as equivalent.

## Acceptance and remaining promotion gates

### Accepted fields, pair evidence and configured histories

`step.accepted_material_fields()` returns detached, read-only cell arrays and
`state_variables`, a dictionary named by the registered `MaterialStateSchema`.
The flattened `state` array remains available for compatibility. No stress or
SDV smoothing is implicit. Export through `results.cell_field_from_values` and
`io.ResultWriter`, keeping displacement on the same volumetric grid.

`step.accepted_contact_evidence(name=None)` returns JSON-compatible records from
the contact owners without rerunning search or material updates. Rigid records
include accepted forces, motion coordinates, generalized moment, contact
potential and path work. The moment is the surface-motion generalized force,
not an ambiguously labelled tool reaction. Deformable records include opposite
physical forces, current-coordinate moments about a common origin, active
reference area and explicit selected-candidate coverage. Certified separation
does not invent a closest-point projection. These observations reject live
trial/unaccepted displacement and never promote scientific trust.

`step.accepted_interface_evidence()` observes the bounded elastic bond at the
same accepted station. It evaluates that interface at fixed history, without
reintegrating the body, and records separate side forces, current-coordinate
moments, force/moment balance, interface energy and reference-normal opening /
reference-tangential slip. These are not finite-rotation fracture mode measures.
Pairing metadata reports integration area and both trace areas, explicitly not
a geometric overlap proof. With no bond it returns `None`.

Declare custom histories in `model.step(history=(results.history(...),))` or
pass them when first calling `run`. The ordinary configured route works for
both `run` and `solve_result`. With automatic substeps, pure custom callbacks
observe accepted macro stations only; the physical work ledger still consumes
each accepted subincrement. Checkpoint recovery retains stored histories;
changing their schema mid-run is not an implicit migration.

For imported serial P1/Q1 node identities use `spaces.locate_input_nodes`.
For finite-Hex boundary geometry use a tagged boundary and
`interfaces.reference_trace_from_boundary(..., geometry="bilinear")` where
appropriate. Neither helper identifies coincident nodes by coordinate equality.

### Scope of existing full-run evidence

The migrated installed workflow has completed a separately frozen full-case
run, including owned-array state, batch Q1 search, body/viscosity acceleration,
scheduled checkpoints and accepted reporting. Final nodal/material/contact
evidence and the complete reporting history match the retained prior core
implementation; independent ParaView reading verifies the new single-grid
output. The readable-case refactor additionally passed short-run parity and
final checkpoint recovery. See the bounded
[candidate evidence](internal/release_0.4.2_candidate.md).

This is implementation and delivery acceptance, not independent physical
validation. General stability, discretization/inertia sensitivity and external
solver agreement remain model-specific obligations. The bounded serial scope
and unsupported-combination checks above remain unchanged. Confidential source
laws, meshes and detailed case results remain external.

## Independent geometry scheduling

`contact_execution="overlap"` is an opt-in execution choice for a registered
deformable pair. It evaluates copied contact kinematics in one run-scoped worker
while the owner evaluates the body. Only the owner accesses PETSc, adds forces,
publishes trial state and commits. A rejected branch joins the other branch
before contact rollback; serial contact-before-body error precedence is retained.
Worker shutdown occurs on every `run` exit, including failure. The default is
`"serial"`; MPI and concurrent use of the same Step are not supported.

This requires the geometry operator and its trusted callbacks to have exclusive
state and no access to live FEM fields or the body material. It is not generic
thread safety for arbitrary callbacks. Scheduling does not change the contact
law, assembly order, time grid or checkpoint schema. Small serial/overlap and
restart comparisons are regression evidence, not a full-case speed claim.

## Optional stateless native arithmetic

Source builds may opt into `AGENTFEM_BUILD_NATIVE=1 python -m pip wheel .`.
This compiles a small core extension, without NumPy C headers, for conservative
affine/orientation screens, guarded small determinants, finite-storage scans,
ordered cell-to-node force reduction and bounded pairwise work contraction. Ordinary
pure-Python builds remain supported; a missing compiler or unavailable extension
retains NumPy, LU and Bernstein fallbacks. No compilation occurs during solve.
Native compilation disables floating-point contraction and refuses fast-math
builds; finite-value admission must not be optimized away. CI imports the
installed extension explicitly before its targeted suite, so a silent optional
build fallback cannot count as native-kernel acceptance.

The affine screen uses a near-identity homotopy for orientation and a guarded
Gram-matrix bound for the residual deformation. Uncertified cells still use the
existing affine/SVD/Bernstein admission; a positive mean determinant alone is
never sufficient. It does not change the element formulation or stable step.
Force reduction preserves the input order for every nodal component, validates
indices and finite outputs, and returns detached storage before PETSc publication.
Those stateless arithmetic kernels contain no material law or accepted state.
The optional fused material dispatcher described below owns only temporary,
joined worker batches; accepted-state ownership remains in the Procedure.
The work contraction still uses force times nodal displacement, not a power
substitute. Its signed and absolute products use bounded pairwise reduction;
floating-point reduction grouping may differ from NumPy and is checked against
the same absolute-product roundoff budget. Small determinants retain the exact
six-product order and the LU fallback for cancellation, overflow and tiny inputs.
Finite-storage scans preserve NaN/Inf rejection, including unaligned buffers.

The response Step summary reports `affine_geometry_screen`. Checkpoint physics
identity remains unchanged by this implementation-only optimization. Builds and
runtime artifacts must still be recorded in performance/reproducibility evidence.
Native and reference results must be compared at equal accepted stations before
making a throughput claim; native availability alone proves neither speed nor
independent physical validity.

For packaged material-independent body and Q1 geometry acceleration, including
the trusted compiled-material ABI and ordinary factories, see
[built-in explicit execution](native_explicit_execution.md).
