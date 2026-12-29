# Benchmark modeling and reusable platform capabilities

A benchmark should show **what physical problem is solved and what is compared**.
It should not implement a second mesh engine, state manager or solver. Small
functions that express a physical map, loading history or observable are useful;
replacing the whole case with one opaque call is not the objective.

For nodal bricks, shell inertia, modal interval selection and contact/crack
observables, see [solid and trace sampling](solid_modal_sampling.md).

## Five checks before adding a public API

| Decision | Evidence required before recommending the interface |
| --- | --- |
| Does it have value outside this deck? | Solve a second physical configuration. A renamed copy or just changing a tolerance does not count. |
| Can an engineer change the problem without editing the solver? | Vary the support, load, material or geometry at the call site. Predict a signed change or an invariant; test a rejected combination. |
| Can a reader reconstruct the physics? | The project identifies active fields, idealizations, signs, attachments, units and independent targets. Keep the reference separate from the solver. |
| What existing operations already do the work? | Name the operations reused and the missing operation. A different deck number, output file or set of constants is not an API gap. |
| Can a new agent use the same operation elsewhere? | Discover it in the installed package. Have a fresh reader predict and edit an unseen case, reopen the named result and detect a converged wrong model. |

For example, the [annular pressure model](flow_and_release.md#acoustic-harmonics-and-compliant-walls)
combines the existing Fourier pressure forms, shell section, static condensation
and modal solve. The model specifies which wall moves, where springs connect
and which rotations are fixed. A single compliant wall with a radial support
also has an independent pressure-work check. Do not add a solver for each layout.

Run `python -m validation.cast3m.audit_library SITE/benchmarks --distribution`
and the case checks in `validation/cast3m/README.md` for source review.
Never infer generality from a use count. Repeated equations, independent
references and standalone downloads can share text without sharing policy.
CI can reject mechanical violations; keep the physical decisions and test
results in the review record.

## Review a new case or a migration

Use the [case writing guide and review card](../guide/case_writing.md) to score
readability and record the evidence separately from numerical acceptance.

A reader should be able to change the material, move a support, change the
loading path and identify the measured quantity without opening solver code.
Review the resulting numerical change as well as the default answer.

**Read the case before running it.** A reader unfamiliar with the project
should be able to answer these questions without following a solver call:

1. What is the physical question, unit system and approximation?
2. What geometry, frame, regions, elements and integration rule represent it?
3. What fields and laws apply where? Which table, units and extrapolation?
4. What is the initial state, including any preload? Which motions are fixed?
5. Where do loads, contacts and interactions act, with which signs and units?
6. In what order? What persists, unloads or resets? What controls increments
   and termination? Distinguish seconds, fractions of a path and travel.
7. Which observable, at which location, layer and accepted times? Is it
   raw, projected or averaged? Which outputs can actually restart the run?
8. Which independent reference applies, how is error normalized, what is
   the limit? For exploration, say which claims remain unverified.

These are review questions, not mandatory headings. A mesh reader may return
named sets. It must not quietly import supports, contacts or process steps.
Keep material integration in the material provider. Show the law and its
inputs in the case. Keep run settings in `agentfem.toml`. Promote common
mechanics or a demonstrated correctness fix to its existing owner; do not
create another Step, solver, schema or case-specific façade just for brevity.

Use `run.artifact(...)` to choose an output location, and
`result.add_artifact(key, path, required=True)` for each promised file
after writing it. This prevents a missing file or a conflicting key from
passing publication. Register both CSV and metadata from
`results.write_dynamic_history`; compare clock name, unit and samples
before combining columns. Keep load or travel curves on their own axes.

For direct MPI launches, use `project.current_run(comm=domain.comm)` so
each process receives the same run ID and directory. If all ranks hold
the same complete result, use `run.publish(result, comm=domain.comm)`.
When the writer gathers the inventory on rank zero, publish once there
and propagate any error with `provenance.collective_call`.

**Acceptance drill.** Use the installed package outside the source checkout.
Record a baseline and predict one change before rerunning (e.g. double the
Norton coefficient at fixed traction). Inspect each named run, not the newest
file. Require successful execution, a matching published result and readable
artifacts. Check the actual observable and an intentionally wrong control.
Keep the frozen numerical target separate from an editable reference. If
the assumptions no longer hold, decline that comparison. An exit code, a
result seal, numerical agreement and experimental validation answer different
questions. For restart compare the same accepted trajectory, including state;
for timing match mesh, quadrature, time grid, contact, output and hardware.

Installed review: `evidence/installed_projects/2026-12-27-case-review.md`
records the changed-input checks, negative controls and scope of the
published results. Re-run these checks on the target build.

| Decision | Keep visible in the project | Reuse in the platform |
| --- | --- | --- |
| Geometry | Dimensions, symmetry, orientation, discretization and physical regions | Connectivity, distribution, coordinate and component indexing |
| Materials | Law, parameters, units, hardening table and integration points | Constitutive integration, consistent tangent and committed state |
| Boundary conditions | Reference frame, displacement vs force, clearance, friction and signs | Shared validation, interpolation and motion schedules |
| Stages | Order, what persists, what releases, controls and increment policy | Station conversion, restart validation and committed callbacks |
| Evidence | Measured paths, windows, units, independent target and applicability | Sampling, line fitting, serialization and artifact resolution |

Use physical parameter names and keyword arguments where positional values
could be confused. Prefer an existing named selector, field or option to a new
alias. Keep small functions that express a physical decision. No single
benchmark switch should choose the solver, constants and answer together.
A line count is a review signal, never an acceptance criterion.

### Read a project in engineering order

A reviewer should be able to sketch the domain and predict the sign of a
reaction before running the file. Locate these decisions in the project:

1. **Region and discretization.** Use `mesh.polyline` for an ordered open
   member; use explicit connectivity for a branch or a seam. In
   `mesh.graded_axis`, state the spans, divisions and which ends to refine.
   Do not replace duplicated crack faces with one coordinate-based node.
2. **Control and history.** For a small end rotation on an edge centred
   at y = 0, `model.prescribe(u, on=end, component="x", profile=lambda x: theta * x[1])`
   leaves the transverse component free. Positive theta here prescribes
   positive axial displacement above the centre. The profile takes
   coordinates shaped (dimension, owned nodes); the step supplies the
   loading fraction. A callable `value` is a time history, not this profile.
   A total axial force times the first nodal displacement is not the work
   of a nonuniform displacement.
3. **Measurement.** `X, U = results.nodal_values(u)` returns corresponding
   owned rows, not global node IDs. `basis.nodal_values(field)` selects the
   corresponding full serial modal rows. For integration points use
   `Xg, S = results.sample_quadrature(stress, degree=2, flat=True)` with
   the actual model's rule. `results.stress_components(S, "XX", "XY")`
   extracts tensor shear, not doubled engineering shear. State any stress
   transformation explicitly; never label smoothed values as raw ones.
4. **Evidence.** Store the measurement once. Use
   `result.check_quantity("force", expected=F0, absolute_tolerance=tol, reference=source)`
   for a named value, or a direct verification claim for a different
   comparison. Keep the independent reference and its range of validity
   in view. Check that a conditional gate actually sampled the intended
   regime. Use `result.add_table` for one writer and finite numeric columns;
   retain a labelled writer for text and collective output for distributed fields.

For example, a prescribed travel of 0.101 over a 0.100 clearance compresses
the block by only 0.001 before penalty compliance. Increasing **travel** by
1% predicts 2.01 times the reaction in the linear contact regime, not a 1%
increase. Keep the nominal target fixed for that perturbation. A converged
run must still fail the nominal comparison. This is an independent test of
the active load path, not permission to rescale the reference.

### Model choices belong in the case; reusable operators belong in the library

A reader should be able to change a support, a load or an observation by
reading the project entry point. Keep the experiment visible: dimensions,
units, material path, physical clock, independent runs, observations and
acceptance criteria. A material routine can live elsewhere; do not hide
which branch is active, what it cannot handle, or which state is committed.
Run an off-reference input once: a converged solve may legitimately fail
the original verification.

* Choose the discretization explicitly. `mesh.mapped_grid` exposes the
  triangle diagonal; `mesh.quarter_cylinder_grid` and `mesh.split_rectangle`
  construct topology, not boundary conditions. For line shells specify
  `traction` or `pressure` with `outward_from`; `on` restricts the loaded
  cell region. The latter pressure is a dead load.
* `results.sample_cell_points` uses reference coordinates, returning local
  values in the requested order. At a physical vertex use
  `results.sample_cell_vertices(expr, at=x, cells=side, expected_cells=1)`.
  Multiple traces require a side or an explicit reduction. A mean is an
  unweighted corner average, not a continuous projection.
* Use `dynamics.nodal_projection` for exact nodal relations,
  `dynamics.at_station` for an accepted time, and `dynamics.rigid_displacement`
  to visualize an already computed rigid pose. None supplies a time integrator.
  `dynamics.projected_buckling` reports residuals on a supplied serial Ritz
  subspace, not convergence of a full-space buckling solution.
* `fracture.dolfinx_opening_samples` reads one lip with explicit symmetry.
  `fracture.dolfinx_membrane_j_integrals` applies to flat uncoupled elastic
  membrane response. `fracture.laminate_energy_profile` reports energy at
  section points and its weighted mean; these are not independent local J values.

### Preload, release and reduced histories

* Declare a straight beam's reference frame, active components and elastic
  rigidities in the application. `operators.PlanarBeam` uses a serial P1
  six-component field. Its total option evaluates a chord energy (principal
  angle); incremental kinematics carry accepted local strains. In-plane
  translations and rotation about the normal are the only active motions.
  Constrain the others. Use `rod.internal - rod.pressure_work(...)` in the
  existing residual factory. A centered end patch supplies no plate stiffness
  or eccentric moment. The rigid normal rotates at constant area. Incremental
  transport is opt-in: a start-frame linear update grows area under finite
  rotations. Compare time steps; do not interpret this drift as true strain.
* `equilibrium.solve_ramp(start=..., target=..., subdivisions=..., set_load=...)`
  uses Newton trial solutions as guesses within one physical increment.
  The setter must assign the absolute load and imposed values, never commit
  state. On failure it is called again with the starting factor. A converged
  nonlinear equilibrium need not follow the same branch as another predictor.
  Check the preload rotation and reaction before removing supports.
* With `operators.euler_bernoulli_mass_operator(planar_configuration=rod.previous, ...)`
  the frame and length follow the previous accepted chord. Densities are
  per current length. Hold coefficients fixed during a Newmark increment;
  advance with `run(until_step=i)`, then `rod.commit()` on success. State
  transfer is in memory. Do not infer disk restart or momentum conservation
  for changing mass.
* For diagonal generalized dynamics, `fu_de_vogelaere` and
  `newmark_link_release` are explicit method choices with restricted elastic
  stops. `time.radial_impact.RadialStop` instead describes translating
  circular or faceted walls; orientation and impulse variants are not defaults.
  Check the contact force, loss of contact and re-entry, not just final travel.
* Use `studies.transient_heat_transfer(dimension=2, assumption="axisymmetric")`
  for a revolved meridian with constant heat properties. The model applies
  the radial measure. Pass the support returned by `prescribed_temperature`
  to `results.heat_reaction_history` to include storage at accepted increments.
  The earlier `results.thermal` boundary selector must match one entire,
  nonoverlapping support. It reads the same residual.
* `mechanics.axial_patch.axial_patch_modes` condenses uniform elastic tests;
  `constitutive.viscoplastic_paths` supplies separate uniaxial and hydrostatic
  histories, not general multiaxial return maps. In a lateral traction-free
  cycle state whether equilibrium holds continuously or at each step end.
  For plane sections, `mechanics.fiber_section.FiberSection` accepts grouped
  uniaxial laws and explicit fiber areas. Trial states are returned, not
  committed. `constitutive.concrete_envelope.ConcreteEnvelope` is a monotone
  envelope with degraded unloading, not a general cyclic damage model.

### Ownership and compatibility

Step binds an existing model to a solution procedure and reports progress.
Keep geometry in mesh, motion in boundary models, state in its operator,
sampling in results and storage in the project or checkpoint subsystem.
Adding a material, tool or output must not introduce a case-name branch in Step.
Independent formulas, research UFL and low-level array inputs remain valid
in their own layers. Avoid wrappers whose only effect is to obscure them.

Before merging similar functions, compare units, sign, reference configuration,
MPI behavior, error handling and return types. Document the canonical entry,
callers, replacement test and rollback. Keep public imports compatible during
migration. Remove temporary code only after checking examples, installed
templates, CLI, plugins and recovery of prior evidence. Do not silently relabel
a saved checkpoint when the scientific input changes.

### Two reusable examples

Both the end moment strip and the frictional draw use
`mesh.rectangular_surface` (XY triangles in 3D), `mesh.everywhere()`,
`shell.displacement`, `shell.rotation` and `results.AcceptedFields`.
The latter consumes a provider's committed fields. The end moment example
writes every accepted state. The draw uses a physical travel interval and
an independent checkpoint callback. Neither changes the nonlinear algorithm.

```python
travel = amplitudes.UniformPath(start=1 + clamp_increments, extent=70., increment=.125)
remaining = travel.remaining(shell.accepted_time, until=until_mm)
frames = results.AcceptedFields(writer.write_fields,
    section_fields={"equivalent_plastic_strain": range(1, 6)})
frames(shell)
if remaining:
    drawing.solve(accepted=frames.on_path(travel, every=1., until=until_mm,
                                         checkpoint=checkpoint, checkpoint_every=5.))
```

The example above illustrates different frame and checkpoint intervals. The
NUMISHEET teaching project saves both every millimetre. This path is for a
fixed positive increment indexed by ticks. Direction belongs to the prescribed
motion. Use accepted callbacks directly for adaptive unloading. Distinguish a
starting snapshot from a new increment. Persist only accepted states.

For contact use `ShellProfileContact.from_profile` with named axes and law.
A prescribed translation and a force target are mutually exclusive.
`results.profile_orientation` fits an ordered planar polyline with arc-length
weighting. The NUMISHEET comparison owns its two material windows and signed
reference interval. Agreement in that interval says nothing about other fields.

### 0.5.4 interaction and procedure review

Read the case as an engineering specification. Before adding a helper, name
the decision that should remain visible and the existing owner that can
implement it. Check a second use outside the benchmark.

| Decision | Public entry | Compatibility check |
| --- | --- | --- |
| Normal and tangential laws | `interactions.ContactProperty` | Bind a supported penalty law via `.rigid_pair()` and compare the old pair identity. A shell-only law must fail on that path. |
| Which tool acts and how | `interactions.ShellContact(...).tool(...)` | Compare the full `ShellProfileContact.from_profile` summary, including ordered axes, motion, offsets and friction. |
| Newton settings shared across stages | `procedures.NonlinearStaticPlan.step` | Register through `model.step`. Check fixed and adaptive controls and prove that a local override cannot change the next stage. |
| Stop and restart arguments | `project.station_run` | Keep the unit and the meaning of stopping visible. The case decides whether to release. |
| Signed global force | `ForceMomentResultant.force_component` | Reject a missing axis. Keep the sign convention explicit in the case. |

Contact properties carry laws only. Keep separate tool names and histories.
State whether a shell half-thickness enters the gap law or the face offset.
A prescribed motion excludes simultaneous force control. For each stage,
inspect `model.review()["contact_stages"]` using the appropriate review
target. The list describes resolved declarations, including inherited tools
and releases. It cannot establish actual contact pressure or validate a gap.
An unresolved inheritance conflict needs correction before solving.

Keep the solver options, load amplitude, increments and duration independent.
A zero reference load factor must not stop a tool clock. At peak restart,
bind the accepted reactions without taking another increment. Do not hide
a stage transition or put profile-specific dispatch in Step. The legacy
boundary constructors and direct model.step calls remain valid fallback
paths. No general contact search or self-contact is implied.

For installed discovery use `agentfem capabilities --api interactions.ShellContact --json`
and `agentfem capabilities --api procedures.NonlinearStaticPlan --json`.
Test both a force-controlled and a prescribed-motion patch with independent
displacement and force targets. Resume the new path using the legacy call.

#### Named tables and continuation

Use `materials.read_table(path, "plastic_strain", "yield_stress_MPa")` to
select finite numeric columns in the requested order. Keep units visible.
The reader does not sort, interpolate or convert. The material owns admissible
ranges and extrapolation. Keep a material factory when another case uses
it independently. The strip bending test reuses `steel(table)` without
any forming tools.

For an increment-indexed path, `NonlinearStaticPlan.advance_uniform` derives
the remaining fixed ticks from the accepted clock. Use a constant step
amplitude and absolute tool schedules. A segment-local ramp would otherwise
restart at the wrong load. An explicit stop must advance and skips unloading
in the draw-bend project, even at 70 mm. With no stop, a restart at the
endpoint binds the original configuration for reactions without advancing
or emitting another accepted frame. Keep adaptive unloading and its ramp
explicit. Compare checkpoints and final fields independently, including
the no-advance endpoint and a stop between regular output stations.

#### Full draw and release regression

On 2026-12-12 the serial macOS FEniCSx runs of `2ec93c2d` and `31b66c17`
started independently from the undeformed strip. Each used the matching
source tree, unchanged steel table and one thread per math runtime. Run
`agentfem run --name full` in each clean NUMISHEET project without a stop
or a checkpoint. Both seated the holder, ramped to 175 N over 16 increments,
advanced 560 × 0.125 mm to 70 mm and unloaded to path coordinate 578.
Both result manifests passed provenance verification.

| Comparison | Samples | Maximum absolute difference between versions |
| --- | --- | --- |
| Accepted state at every 1 mm | 70 checkpoints, including all five plastic layers, friction, tool travel, force and work | 0 |
| Geometry, displacements, rotations and layer strains | 141 frames, 1,129 HDF5 datasets | 0 |
| Peak forces and moments, work and final angles | Three tools and both edges | 0 |
| Released profile | 702 material points | 0 |

The maximum deviation from the prescribed holder force at saved stations
was 2.88e-11 N or less. The signed outer flange angle was −16.585345°
on both edges. The experimental interval of −23° to −9° applies only
to that angle. Equality of stored results tests implementation parity.

A separate wheel install built from the candidate, sharing the FEM
dependencies, restarted from its own matching `stroke-70` checkpoint.
The peak and 70 subsequent unloading frames, final tool quantities and
profile were identical to the continuous candidate run. Cross-version
restart was not used. See [numeric deltas](https://github.com/haoming-luo/agentfem/blob/e949722d6d05c974c7547cb97559eb9b6ab6d7a7/evidence/contact/numisheet93-054-parity.json).

#### Interaction migration against 579efb4b

In the same serial environment all 17 datasets at 0.25 mm matched exactly.
Starting from the common 69.875 mm fixture described below, the peak tool
forces, moments and work matched exactly. Maximum absolute differences
were below 2.2e-11 in stored units across 72 frames (577 datasets) and
1.6e-11 mm over 702 released profile points. A restart from the new
70 mm checkpoint reproduced all 71 peak and unloading frames within
1.6e-11 in stored units. The installed wheel resumed at 0.125 mm and
matched continuous 0.25 mm displacement and section outputs within
1.8e-13 in stored units. These checks do not cover the entire forming
history from zero or certify other contact formulations.

### Draw-bend workflow follow-up (2026-12-12)

Keep the physical transitions visible in the project. The measured seating
reaction starts the force ramp. The last contact tractions drive unloading.
The case selects the material edges and the section points to observe.

* `project.StationCheckpoints` owns station paths and restart identity.
* `results.AcceptedFields.shell_series` closes and registers the series.
  `results.record_contact` collects the requested tool resultants and work.
* `results.export_deformed_paths` exports material paths. The benchmark
  interprets the flange angle and the experimental interval separately.

Compared with the original project at 0.25 mm, the maximum tool force
difference was below 1.8e-12 N. Restarting the installed wheel at 0.125 mm
gave identical final fields, tool wrenches and work at 0.25 mm to the
continuous source run. The wheel shared the existing FEM dependencies.

Using the same frozen-state adapter described below, the 69.875 mm to
70 mm segment and full unloading matched the original peak wrenches and
work exactly. Across 72 frames and 577 datasets the largest absolute
array difference was below 1.8e-11 in stored units. All 702 released
coordinates agreed within 1.2e-11 mm. A separate restart with the new
case's own 70 mm checkpoint skipped drawing and reproduced the 71 peak
and unloading frames within 1.7e-12 in stored units, with identical frame
coordinates. The later full draw and release regression above covers the continuous path.

### Local comparison against e7441bd8 (2026-12-12)

The original project matched the 4eedd3c5 candidate byte for byte. Same
material table, serial macOS FEniCSx environment. Checks are local development
evidence, not a release qualification.

| Paired runs | Observed maximum difference |
| --- | --- |
| Fresh to 0.25 mm, old vs new | Tool force 1.76e-12 N, moment 1.28e-11 N mm, work 2.85e-14 N mm (rounded up) |
| New 0.125 → 0.25 mm restart vs continuous | Final stored fields, three tool wrenches and work identical |
| Same 69.875 mm frozen state → 70 mm → complete unloading | Tool forces, moments and work at peak identical. 72 frame coordinates identical. Maximum coordinate change over 702 released points below 7.6e-12 mm. Both outer flange angles about −16.5853°. |
| Both columns and both Norton projects, original vs installed build | All stored HDF5 datasets identical. Compared 43 scalar histories with absolute tolerance 1e-8 and relative tolerance 1e-9. |

A local test adapter loaded the old frozen state under its original input
fingerprint for the late segment only. The fixture and production identity
checks were unchanged. This does not demonstrate cross-version restart or
a continuous 560-increment run. Use the matching case to resume a saved run.
The independent benchmark interval checks only the signed flange angle.

The non-native wheel was installed without the source tree on PYTHONPATH
into a virtual environment sharing the existing FEM dependencies. Five
projects passed check, run and provenance verification. The two-rank mesh
test covers connectivity and collective invalid input, not parallel friction.
The short project test in tests/test_strip_forming_project.py covers real
seating, clamping, stage transfer, continuation and invalid stopping points.

## Architecture review (2026-12-11, #209)

### Material batching and deep-increment measurements

The section driver gives the material its own first-trial inputs and builds a
Newton lane only for a point that still has transverse traction. Retried lanes
recreate the request from committed arrays. A test material deliberately
overwrites its inputs: the old history, corrected gradient, stress and tangent
must still agree with the scalar reference. Nothing depends on the specimen or
the Hill law.

Measured on the same macOS host, serial, one BLAS/OpenMP thread, from the
same 69.5 mm checkpoint without changing the project, material table, tool
law or increments. Both processes used a warm form cache and a fresh process.
The values below measure accepted equilibrium, excluding file output and the
comparison probes. The first column includes the first solve after restore.

| Implementation | 69.625 mm | 69.750 mm | 69.875 mm | Process including project output and capture |
| --- | ---: | ---: | ---: | ---: |
| Installed reference, before input reuse | 13.01 s | 13.22 s | 14.10 s | 41.21 s |
| Deferred surface trials | 11.57 s | 11.76 s | 12.52 s | 36.83 s |
| Existing array transport for flat sections, final confirmation | 8.42 s | 8.51 s | 9.06 s | 26.96 s |

All three updates took 11 Newton iterations. At each station, all 20
captured arrays matched exactly: shell degrees of freedom; three tool forces,
moments and works; and five layers each of equivalent plastic strain and
plastic deformation gradient. The compressive holder force remained 175 N.
An instrumented second pair identified the batch plastic correction and
tangent (about 0.3 s and 0.64–0.69 s respectively) as only parts of section
refresh. The first change cut the three-step sum by about 11%. The second
uses the existing material array contract for both J2 and Hill: responses and
section resultants can be collected without constructing one Python object
per equilibrated layer. Non-equilibrated points follow the original Newton and
line search. Curved charts keep their original reference-map integration path.
With the final validation in place the sum fell from 40.33 to 26.00 seconds
(about 36%). All 20 arrays again matched exactly, at every station. A prior
development run was slightly faster at 8.12/8.17/8.64 s; the final run above,
not that minimum, is the comparison. These are three deep steps, not cold
compilation or an extrapolation to a complete forming run.
Use `tools/profile_shell_project.py --capture NEW_DIR CASE --resume CHECKPOINT
--until 69.875` on both installations; `--profile` enables nested timings.

The [machine-readable comparison](https://github.com/haoming-luo/agentfem/blob/feat/elastic-beam-foundation/evidence/performance/2026-12-11-shell-flat-section.json)
records input hashes, step timings and exact comparison fields.

On the installed `e0a9ade4` wheel a fresh form cache took **46.98 s** for
the same three-step project, versus **25.55 s** when a second process reused
that cache. The first accepted step took 13.69 s cold versus 8.13 s warm;
the next two took 8.25/8.74 s and 8.21/8.76 s respectively. In both runs
every one of the 20 arrays per increment exactly matched the original path.
The cold cost is real; it is not part of the steady-step speed claim.

For the separate 16-increment history/output experiment, matching outputs
matters as much as matching work. At 16 frames, reusing preparation reduced
the two-pair mean from 1.397 to 1.121 s for the viscoelastic example and
from 1.304 to 1.004 s for damage. At four frames the gains were smaller:
1.151 to 1.075 s and 1.048 to 0.969 s. Frame counts, output bytes, final
state vectors, forces and accepted-increment records matched for each pair.
Raw measurements and exclusions: `evidence/history_output_cadence/2026-12-11-equal-output.json`.

An installed viewer also opened the unzipped project's two-frame continuation
and the 72-frame final-increment/unload replay: both reached the last frame,
read all 350 cells and exposed UR_CELL and SP1–SP5 without editing XML.
A process-level lifecycle check opens two local WebSocket clients, disconnects
one, waits longer than the configured three-second idle limit, then disconnects
the other. The same viewer stays alive for the second client and exits normally
after it leaves; HTTP requests and mouse inactivity are not the test signal.

The affected material, shell load, LE10, inelastic cylinder, fracture,
delamination, cyclic plasticity and external contact serial group passed 132
tests. Its one distributed sliding-contact test was separately run with two
ranks; both ranks passed and the launcher returned zero. The reduced-integration
creep benchmark emitted its existing hourglass warning, not a suppressed skip.

From the same 69.875 mm checkpoint, the new path ran the final increment
and unloaded: all five layer plastic-strain fields matched the installed
reference exactly on every one of 72 saved frames. All 578 HDF5 datasets
were compared. The largest displacement difference was 1.79e-11 mm, the
largest rotation difference 1.98e-13 rad, and the final x/z coordinates at
all 702 profile points differed by less than 1.76e-12 mm. The published
quantity records were identical. This compares two implementations of the
same frozen problem, not a new independent experiment.

### Installation compatibility

An isolated install of the official 0.5.2 wheel generated and ran its beam
project. The same environment was upgraded to the development wheel without
changing the project or the first output. Re-running it produced identical
quantity records and identical arrays in all seven HDF5 datasets. New beam
and heat projects explicitly declare SI for the fields and quantities;
existing results without a unit declaration are not relabeled.

The unchanged seven-tool MCP server also read the extracted project using
the installed non-editable wheel: project inspection returned its validation
and recent runs, and result inspection reported `completed` / `computed`
with fields and quantities. Inspection did not start another solve.

### Finite crack tips

The centre-crack mesh now uses the existing conforming-interface splitter.
Endpoints are selected by node identity, not by a strict inequality against a
floating-point coordinate. At half-length 1 the coordinates and connectivity
are byte-identical to the previous mesh. At half-length 0.7 the old fixture
duplicated one tip; the repaired model has the same connectivity as the unit
case. At fixed aspect ratio and remote stress the two computed mode-I factors
are 1.75306833 and 1.46672219, scaling as the square root of crack length.
The infinite-plate references are 1.77245385 and 1.48294129. No tolerances
or applied loads were changed.

### Editable solid plate

The inventory below predates the addition of `examples/elliptic_plate`.
Its project gives the ellipse map, edge supports, mid-thickness support,
top pressure and measurement point directly in `case.py`. The older LE10
runner remains a separate verification entry. At 1 MPa the new project
passes the 1% check against −5.38 MPa at D. Halving the pressure halves
stress and displacement and quarters strain energy; the reported surface
stress is a continuous recovery, not an overwritten cell value.

With 1, 2 and 4 ranks the installed project gave −5.39876983 MPa at D,
vertical displacement −9.89161961e−5 m and energy 171.09745008 J. The
recommended output contained 96 cells in all three cases; parallel VTK
pieces carry their own partition-boundary nodes. Maximum relative force
imbalance was 2.57e−14. The MPI examples publish through the collective
manifest contract, not by letting every rank write the same JSON.

### Viewer display cost

On a saved 255,041-cell composite frame, copying only geometry, field
metadata and the selected scalar reduced the median of ten warmed
cell-to-point color updates from 9.65 to 7.59 ms. On a four-cell model
with multicomponent history it took 0.18 rather than 0.36 ms. Input
arrays, output topology and averaged values had identical hashes before
and after. These are filter timings, not end-to-end animation rates.

### Inventory and decisions

Scope: all 21 tracked Python modules in `src/agentfem/benchmarks`, the 22
example project manifests, and a source-level scan of Python entry points in
`examples/` and the built-in templates. The legacy Abaqus Python 2 ODB
postprocessor is a vendor-side reader, not an AgentFEM model. This inventory
does not establish that every scientific benchmark has passed on this revision.

| Finding | Decision |
| --- | --- |
| Draw bending registers tool roles, the centreline and a fixed sequence in a case-specific object. Its mechanics driver also contained the SHA-256 whitelist for the frozen source deck and steel CSV. | Move source authentication to the benchmark; an editable material is not a golden file. Keep the legacy input identity for restart. Do not promote the strip procedure to a general shell modeling API. |
| Elastic roof, plastic end bending and draw bending independently constructed the same P2 displacement / CR1 rotation space. | Share that space under `spaces`. Preserve the individual mesh, supports, loads and independent element tests. This does not extend the supported element types or MPI combinations. |
| Four entries delegate the solve to a benchmark: thermal cylinder, NAFEMS creep cylinder, NAFEMS LE10 and centre-crack LEFM. | Distinguish a **verification runner** from a **modeling example**. Prioritize the two project cases. Show the thermal and structural steps, or pressure and creep history, in the teaching path. Keep the one-command runners and independent checks. Do not copy a solver into each project. |
| Static elasticity, transient heat, hot-wall creep and the reference-material extension use a golden record *after* building the model. | Keep this dependency: using a reference for a check is not using the answer as input. |
| Analytical references, released-profile measurements, benchmark registry, evidence records and the independent mixed thermoelastic formulation have different jobs from a user model. | Keep their independence. The later additions to the historical inventory below are `thermal_cylinder`, `numisheet93`, `_draw_bend_flange` and `_draw_bend_wall`. Import guards now also inspect subdirectories. |

### First-pass inventory outside the benchmark package

Scope is the tracked tree on the #209 lineage at `3848f78a`, not downloaded
evidence, build products or other developers' working copies. This is a
triage record: an entry here is not a claim of numerical acceptance.

| Surface / consumer | Disposition | Check before changing or removing it |
| --- | --- | --- |
| Seven built-in project templates; CLI used by people and agents | Keep one installed route. Check template and example imports separately: templates ship inside the distribution. | From an empty directory, use the installed CLI to create, check and run. Use the original installed artifact as the comparison. |
| Two shipped skill guides, MCP guide and machine-readable capabilities | Keep the CLI contracts authoritative; update examples in the skill and MCP guide only when the public behavior changes. | Compare the same action, failure reason and suggested next command. The MCP server has a separate repository and release cycle. |
| Viewer and XDMF/HDF output | Preserve field association, units, component names, shell layer and frame identity. No case-specific XML repairs. | Open an old result and a newly written one with the installed viewer; inspect a component and a layer, not just the file names. |
| Eight workflow definitions | Keep scoped tests on edits, full solver and installed-artifact gates on milestones. Don't add installers to prove a model. | Verify the head SHA of each relevant job. A cancelled or missing job is not a pass. |
| Historical branches and evidence | Ancestry alone does not justify deletion. Keep independent experiments apart from production. | Compare patches against their merge base, check the actual consumer and record a replacement before archival. |

Branch triage against local `origin/main` at `b88d97bb`: the creep precision
branch had no unique commits; that makes it an archival **candidate**. The J2
promotion, native Windows, unified output, viewer fit and P92 research branches
each had unique commits: inspect the patch before considering a transplant.
Keep #209 as the shell integration branch. No branch deletion is required.

Tracked-tree inventory at `0a862df6` (`git ls-files`, 3,133 paths):

| Paths | Count | Owner, decision and recovery check |
| --- | ---: | --- |
| src | 778 | Numerical runtime, installed templates, scientific records and historical release metadata. Keep the layer contract executable. Numerical implementations must not import benchmark code, even inside a function. Use a prior installed wheel and frozen checkpoints for rollback. |
| tests, validation, evidence | 664 / 122 / 706 | Independent tests, comparison drivers and retained measurements are different artifacts. Preserve raw references and failures. Re-run the affected comparison before replacing its derived report. Never regenerate an expected value from the code under test. |
| examples, tools | 134 / 154 | Keep editable engineering data in projects. Keep one-off audits and opt-in instrumentation in tools. Require two consumers and a physical comparison before promoting a numerical helper. |
| docs, site, skills | 309 / 170 / 13 | Edit source documentation and shipped skill references; Pages builds the site from source. Do not hand-fix HTML or delete historical pages as a shortcut. Verify generated sources and navigation; restore the source change to roll back. |
| packaging, .github, services | 26 / 12 / 9 | Runtime preparation, CI, and optional reliability reporting have distinct users. Keep WSL setup independent of a solve; keep collection out of the default solve. Run installed/upgrade checks and the service's isolated tests, respectively. No service deployment in a numerical PR. |
| Root files, logo, overrides, licenses | remainder | Preserve provenance, citation and licensing. Root build and promotion scripts own artifact checks; do not move those checks into the CLI solve path. |

This is coverage of tracked *paths*, not a claim of source-line review or a
scientific pass for every entry. The existing architecture audit inspects
the package AST; its explicit owners cover stable interfaces, not all tools.
Only the static import guard, not source scanning in general, is regression evidence.

For branch triage, compare both patch history and actual blobs. For each
topic, take added/modified paths since its merge base with `origin/main`
and compare the topic tip's blobs to this integration commit:

| Local remote-tracking topic | Same bytes / changed paths | Decision |
| --- | ---: | --- |
| evidence/j2-promotion-complete | 0 / 29 | Related candidate evidence exists here, but 19 paths are absent. Keep the original promotion record. Do not promote its scientific claim on directory names alone. |
| feat/native-windows-runtime | 0 / 84 | 11 paths absent. A different installation route needs an independent native runtime gate; do not import it into supported WSL onboarding. |
| feat/unified-result-output | 0 / 29 | 16 paths absent. Compare accepted-frame behavior against current XDMF/reader tests; don't restore the old writer wholesale. |
| fix/creep-small-increment-precision | no unique commits | Archive candidate; no code transplant. |
| fix/viewer-fit-padding | 265 / 300 | All changed paths exist here; remaining differences include creep verification. The branch name is not a reliable guide to its patch. No blanket cherry-pick. |
| science/p92-recovery-discriminator | 0 / 423 | 413 paths absent, largely scientific research. Keep separate, with no new fitting or deletion. |

These counts describe particular local refs, not live PR status. Missing
and byte-different files are not by themselves evidence of a missing feature.

Repeatable scientific baselines for shell work:

- Frozen steel: `examples/numisheet93_draw_bend/steel.csv`, SHA-256
  `31ae10af9cd0f0709923487746bfa6b4f9a03b9b4440a23de7f375c116e175d2`.
- Released reference-pitch profile: `evidence/contact/numisheet93-reference-pitch-released.csv`,
  SHA-256 `b3b83c806c3b089865d70e1dfa8e468ed0fcffc3437e111b087ca201baaa49f6`.
  See `evidence/contact/numisheet93-signed-release.md` for the measurement
  convention. Keep the reference independent of the project declaration.
- For a behavior-preserving change, first compare the short 0.125 mm stop and
  the resumed 0.25 mm state against the previous implementation: shell DOFs,
  five layers, force, moment and work. The old checkpoint must remain
  loadable; matching only a final flange angle does not pass this gate.

Original acceptance sequence (implementation and results follow):

1. Use the same public shell modeling route for an end moment with no tools
   and for draw bending. A project selects its material law, section, named
   constraints, tool motion and load stages. No benchmark is needed to solve
   a user model. Preserve the already accepted load/restore path.
2. Move the engineering definition of the thermal and creep cylinder projects
   into a readable modeling path without duplicating the mesh/solver or the
   analytical oracle. Changing an input must change the model; a benchmark
   comparison is meaningful only for the declared reference conditions.
3. Check the installed project, reactions/work, layer fields and restart
   against the existing accepted states. Do not substitute syntax checks for
   numerical tests, rerun an entire forming simulation on every edit, or
   change a tolerance as part of the refactor.

### Shared shell path: first implementation

Both the unloaded end-moment example and the tool-contact driver now create
the shell with a shell Study, one material assignment and
`operators.plastic_shell(model, thickness=..., layers=...)`. This is a
whole-domain shell operator, not a general contact Step. The material owns
plastic work density; the forming case integrates it over its section.
The NUMISHEET steel is an ordinary Hill48 law, not a steel-specific class.

On the unit end-bending mesh, the existing J2 example reached a peak transverse
displacement of 0.19982793. Using the draw-bend steel under the *same applied
moment* gave 0.0008282765 with either end clamped; the right-clamped peak
also restarted and unloaded. These checks exercise material substitution and
boundary selection, not a new experimental validation. In forming, a J2
substitution reached 0.125 mm under 175 N. The original Hill48 project resumed
its existing 0.125 mm checkpoint to 0.25 mm: holder load magnitude
175.00000000001 N; numerical shell, tool/work and five-layer state arrays
matched the earlier checkpoint at rtol=atol=1e-8. No full plate rerun.

At this first implementation those three items were still open: the three-tool
sequencing object, installed distribution parity, and the two cylinder teaching
paths. See the later implementation and acceptance records on this page.
Sharing the shell operator is not evidence
that arbitrary tool arrangements or multi-material sections already work.

Follow-up: both the end-moment project and the forming procedure use
`model.fix` on the displacement and rotation subfields. The 0.125 → 0.25 mm
restart against the preserved project reproduced all 26 numeric checkpoint
arrays exactly (7 tool/work, 15 section, 4 portable shell). The case still
needs to own its stage sequence. The end-moment example also completed a
continuous loading and unloading run after this change.

The project declares punch travel and holder force as amplitude histories,
sampled on the same fixed increment schedule, and the release traction as a
ramp from one to zero. End bending and tool unloading now use the same shell
load-path driver. Only accepted frames are published. A changed forming
history changes the restart identity; an unchanged uniform schedule still
reads the earlier checkpoints. An optional change to future release controls
does not rewrite a forming checkpoint.

From the preserved full-stroke deck checkpoint (no new draw), the common
driver completed release with a free residual norm of 3.36e-9 or less.
All 702 frozen edge stations matched by reference coordinates. Maximum
post-release position difference was 2.58e-11 mm; the outer flange angle was
−16.585344879° on the first edge, unchanged to the shown digits.
This verifies the migration against an earlier solution, not a new
calibration or a claim that all contact/section combinations are supported.

The end-bending example declares the edge moment per unit reference length
and uses ordinary `model.step(kind="nonlinear_static", target=shell, ...)`
for both loading and unloading. Its one stage amplitude multiplies the active
reference-edge tractions and generalized moments; the latter act on rotation
parameters, not translations. The existing engineering stage selects named
loads. No contact or follower-moment capability is implied by this provider.
On the unit strip, restarting at peak moment reproduced translation, rotation
and five layer fields at the starting frame and all four unloading increments
(relative tolerance 1e-11, absolute 1e-13). Replay:
`pytest tests/test_strip_forming_project.py tests/test_shell_load_path.py`.

End bending and flat-strip forming publish the same accepted-field layout:
nodal U, cell-centre rotation UR_CELL (radians), and selected Gauss layers
with their signed reference offsets. In a project restart at 0.125 → 0.25 mm
the VTK reader opened both frames (352 points, 350 cells each). Topology,
geometry and all pre-existing point and cell arrays were bit-for-bit equal
to the previous project result. The added rotation has shape (350, 3).
The published result seal verified. A curved reference chart is not silently
exported as a flat physical surface.

The tool-release stage now uses the same public nonlinear shell Step as
end bending. It activates the three *last accepted* tractions as reference
area forces, adds the two retained vertical supports and ramps those forces
to zero. It does not keep the tools in contact during springback.
From the frozen 70 mm checkpoint the 702 positions matched the reference CSV
within 1.13e-11 mm; final free residual 3.32e-9 or less, force imbalance
below 9e-11 N, moment imbalance below 6.2e-9 N mm. The forming stage itself
still uses a strip-specific controller; this release-stage check is not a
claim that the full project migration is complete.

Normal pressure and planar Coulomb friction now use the contact laws declared
in the project. A material-point comparison covers sticking, reversal, sliding,
opening and reclosure. For the old 0.125 → 0.25 mm restart, all 26 existing
numeric arrays matched exactly. New tool checkpoints also store Fx, Fz and My
for each tool, so an independent reader no longer needs the solver transcript.
At 69.875 → 70 mm the new result gave 175.00000000000028 N holder force.
Against the earlier full-stroke run, maximum differences were 9.16e-11 N
in force, 2.64e-9 N mm in moment and 3.64e-12 N mm in work. Across five
layers, plastic strain and plastic deformation gradient differed by less than
4.1e-13. Replay with `tools/compare_draw_bend_stations.py REFERENCE CANDIDATE
70 --reference-log OLD_LOG`. This comparison tests the numerical migration,
not additional forming accuracy or speed.

Prescribed tool motion is now tested independently of force-controlled forming.
In `test_two_moving_shell_face_contacts_use_physical_clock_not_load_multiplier`,
two parallel planes touch opposite faces of a shell with area 2. Their equal
normal stiffness is 1000 per unit area. Moving the top plane down by 0.02
must move the free sheet down by 0.01 and give equal 20-unit forces. Both the
intermediate and final stations pass using an ordinary nonlinear static Step;
the external load multiplier is deliberately zero. A separate steady-heat
test removes and restores convection by stage: the insulated body is 400 K;
restoring the boundary recovers the 328.5714286 K cold-end temperature.
Changing a stage does not delete boundary definitions from the model.

The translated profile frame is shared by the global drawing model and
the cut-boundary replay; point projection provides an independent check for
the gap and normal. The standard shell Step supports normal contact on a
flat reference surface. For one translating tool, set
`force_control=ForceControlledTranslation(direction=(0., -1.), target=175.,
travel_bounds=(lo, hi), initial_travel=h0, force_atol=tol)` on its contact
instead of prescribing its motion. The target is positive compression;
use an amplitude evaluated in physical time for a changing force. The
standard Step admits fixed increments and a single rank for this mode.
The same parallel-plane fixture checks the inverse problem: demand 10 and
20 force units, compare the tool and sheet travel with the two spring
deflections, and restore the halfway checkpoint before repeating the final
increment. Tool position is saved with the shell and named frame, not in a
project sidecar. Arbitrary 3D friction is not covered by this check.
The standard Step stores planar shear at contact integration points and
saves it with the accepted shell. In the sliding-plane test a pressure of
10, friction coefficient 0.25, and slip stiffness 50 give shear 2 after
0.04 relative travel and 2.5 after 0.08. The halfway restart reaches the
same cap; a failed face update leaves the displacement and every layer
unchanged. For the rectangle of area 2, the accepted force is (5,0,-20);
the independently checked moment uses its centroid (0.5,1,0.1), not the
midsurface. A frozen traction does not change if the shell is rewound.
The legacy drawing route uses the same planar friction expression while
retaining its old checkpoint reader. Joint force control
and its safeguarded fallback belong to the shell assembly; two supported
flat-tool tests check the independent analytic displacement, including retry.
Profiling hooks specific to Hill48 and FFCx are confined to the diagnostic
tool (`verify_draw_bend_seating.py --timings`), outside the installed solve.

The standard Step was exercised directly on the full-size strip without
running the full stroke: seat by 0.014 mm, ramp the holder over 16 accepted
increments, then draw 0.125 mm. The holder reached 175.000000000009 N;
its travel was 0.333940286673 mm. Against the original checkpoint at
load coordinate 18, the maximum nodal-value difference was 1.5e-14 and
all five equivalent plastic strains and plastic gradients agreed exactly.
This early station is primarily elastic; it does not validate deep drawing
or unloading with the migrated project. The separate 70 mm restart checks
the history on the plastically deformed mesh.

The teaching project now constructs public mesh, material, constraints,
planar tool contacts and engineering stages in `case.py`. It imports no
benchmark or forming recipe. In an isolated venv using installed wheel
475066ed…f07f, CLI check/run/inspect/verify and restart were exercised.
At 0.25 mm, uninterrupted and restarted forming gave identical tool poses
and **28 bit-identical numeric checkpoint arrays** (including the three
friction fields). The viewer loaded both restarted frames, each with 350
cells, U, UMAG, UR_CELL and five distinct section-point strain fields.
This checks installed behavior without claiming a new full-stroke timing.

The separate installed candidate b74bf488…211b adds optional tool-work
tracking. At 0.25 mm, the uninterrupted, restarted and frozen baseline paths
agree in accumulated tool work within 6.1e-14 N mm (holder 18.56182742 N mm;
die and punch zero). The installed run reports field units and five layers;
the checkpoint differences on restart were below 1.8e-13 for nodal
translations, 2.9e-13 for stored shear and 5.8e-10 for section resultants.
The analytical moving-plane test covers nonzero tangential work in sticking
and sliding independently of this mainly elastic early station.

**Deep station and unloading:** the same installed case resumed at 69.875 mm,
advanced one increment under 175 N, released the tools and exported 72 frames.
Use `python -m tools.replay_frozen_draw_station --help` for the verification-only
adapter. It authenticates the original deck and public project, compares full
material/DOF identities except the equivalent degree-one triangle node variant,
checks every physical DOF key and validates the mapping of old local shear rows
against the independently run short station. The originals are read-only;
the adapter writes the input hashes beside its new checkpoint.
`tools.compare_draw_bend_stations.compare_released_project` checks the
independently computed outputs. At 70 mm: max force difference 8.63e-11 N,
moment 2.87e-9 N mm, tool work 3.64e-12 N mm, all five PEEQ/Fp layers
within 4.02e-13. After unloading, both edges (702 material positions)
agreed within 3.69e-11 mm; the ordered flange angle is −16.585345°,
0.514655° from the existing −17.1° comparison. No new full-stroke solve
or change to the reference angle, measurement window or numerical tolerances.

### Cylinder teaching projects: model inputs drive the solve

Both cylinder projects now declare their mesh, material, constraints and
two physical steps. Only the independent post-solve comparison is imported
from the benchmark catalog. In the hot cylinder the original relative L2
errors (temperature, radial and hoop stress) are 3.32e-7, 0.005954 and
0.000272 respectively; the limit is 0.01. Reducing the inner wall
temperature from 400 to 350 K at a 300 K outer wall halves the exported
Mises stress and quarters the exported stored-energy density. The regression
now edits **both** walls from 400/300 to 375/325 K, measures both endpoints
from the written field and independently checks the same one-half and
one-quarter responses. This caught a hardcoded outer boundary.

The NAFEMS cylinder first pressurizes elastically and then holds the
pressure. At 1000 h the relative L2 stress errors (radial, hoop, axial) are
0.000157, 0.0000683 and 0.000180; the limit is 0.005. Equivalent creep
strain changes from 0.061225 at 1 h to 59.546864 at 1000 h. This historical
small-strain benchmark tests an equation, not the physical applicability
of small-strain theory at that deformation. Reproduce the two input
changes with `pytest tests/test_cylinder_teaching_projects.py`.

The creep project also writes its final 1000 h fields using the common
serial writer. All 343 original displacement nodes are retained; the eight
degree-six quads are displayed as 288 quads. The independent VTK reader
checks nodal values, parent orientation, measures and discontinuous tags on
both a degree-six quad and a degree-three hex. Existing linear/quadratic
XDMF paths are unchanged.

For unloading, `constraints.hold_current` fixes the individual solved
values on a support, including high-order edge nodes, without pinning
them to zero. Releasing from the frozen 70 mm state with this support
gave a free residual norm of 3.44e-9 and right flange angle −16.585345°.

## Historical module audit (2026-11-06)

All 17 Python modules in `agentfem.benchmarks` were reviewed. The following
classification covers the executable providers and the supporting modules.

| Modules | Physical content kept in the benchmark | Platform implementation / decision |
| --- | --- | --- |
| `delamination_fem`, `enf_fem`, `mmb_fem` | Arm dimensions, material/interface laws, precrack, opening/bending/lever loading, damage-front criteria and mode partition | Shared split rectangle, named traction loads, monotonic cohesive-state/work bookkeeping. See [delamination workflow](delamination_benchmark_workflow.md). |
| `elasticity_3d` | LE10 ellipse equations, thickness, supports, pressure and stress recovery at D | `mesh.mapped_grid` owns Q1/Q2 connectivity and MPI distribution; solve stays `model.step`. |
| `inelastic` | Cylinder geometry, plane-strain constraints, pressure/history, Lamé and creep references, explicit axisymmetric `2*pi*r` factor | Reuses mapped grid and `QuadratureField.owned_physical_points/weights`; no hand-written backend sampling. |
| `ratcheting_structure` | Published specimen profile, cycle history and 3 mm gauge window | Public centroid selection replaces backend midpoint access. Gmsh geometry construction remains explicit because it defines this specimen. |
| `dynamic_fracture` | Wave excitation, cohesive laws, loading histories, preload compatibility and crack-speed measurements | All six legacy step calls become `model.step`; tensor/energy averaging uses `results.average`. |
| `contact_sliding` | Contact surfaces, preload/sliding stages, friction and facet-crossing observations | All four legacy step calls become `model.step`; existing contact operators remain the numerical implementation. |
| `forced_vibration` | Supports, frequency axis, damping, K/M/C/F composition, independent response references | Already uses public operators and result APIs; retained. |
| `cyclic_plasticity` | Published material coefficients, stress/strain histories and material-point comparisons | Already uses public material/path workflows; retained. |
| `lefm` | Refined crack mesh, shared tips/split faces, loading and independent interaction-integral evidence | Public array-mesh constructor replaces backend mesh creation. A single explicit `ufl.grad(u)` remains to identify the displacement gradient being measured. |
| `thermoelastic_coupling` | Independently written mixed UFL reference and coupled energy balances | Deliberately retained as a bounded formulation experiment, not an introductory case or a production solver provider. Reusing the tested solver for its reference would remove independence. |
| `mixed_mode` | Beam references, compliance/energy-release formulas and comparison conventions | Analytical oracle; retained independently of the numerical providers. |
| `registry`, `evidence`, `golden`, `__init__` | Inventory, evidence rules, tolerances and exports | Supporting metadata, not numerical solver code; retained. |

The later `thermal_cylinder` provider also imports UFL solely to express the
published logarithmic temperature and radial/hoop stress references and their
volume-error norms. Both numerical solves use public `model.step` calls.

Only these explicitly identified formulation/evidence modules import
UFL directly. `test_benchmark_public_workflow.py` checks that ordinary providers
do not regain backend imports or legacy structural step entry points. New
independent formulations can be added with an explicit justification; this is
not a ban on mathematical expressions.

## New reusable geometry vocabulary

A curved domain remains readable because its physical map stays in the case:

```python
def cylinder(parameters):
    radius, angle, height = parameters
    return np.asarray((radius*np.cos(angle), radius*np.sin(angle), height))

domain = mesh.mapped_grid(
    axes=(radii, angles, elevations), mapping=cylinder,
    cell_type="hexahedron", geometry_degree=1, comm=comm,
)
```

The axes contain **geometry nodes**, so each direction has `degree*cells+1`
entries. Q2 quads/hexes use Basix's actual local node ordering. Q1 triangles and
tetrahedra use a fixed subdivision. Axis 0 varies fastest. The routine handles
root-owned input and distributes the mesh; it does not infer materials,
constraints, cracks or units. The map must be nonfolding; successful mesh
creation is not a mesh-quality certificate.

For explicit topology, existing callers can continue to pass
`coordinate_element` to `mesh.from_arrays`. Ordinary cases may instead specify
`cell_type` and `geometry_degree`; these alternatives cannot be combined.
Connectivity remains in Basix order, including higher-order nodes.

Sampling is also explicit:

```python
gauge_cells = mesh.locate_cells(
    domain, lambda x: (x[1] >= 35.9) & (x[1] <= 38.9), by="centroid",
)
coordinates = stress.owned_physical_points
weights = stress.owned_physical_weights()
```

Centroid selection returns owned cells only. Default vertex-based selection
is unchanged. The benchmark still decides the averaging window and whether a
physical measure requires an additional axisymmetric factor.

## Validation record

Starting point: `origin/main` at `2c9ddbb7`, followed by the delamination commit
`cdcf4316` on `refactor/delamination-benchmark-platform`.

- The first pass compared six delamination paths / 72 sampled point records:
  every recorded field was exactly equal before and after refactoring.
- The second pass independently recorded LE10, J2 cylinder, axisymmetric creep
  cylinder, center-crack LEFM, thin-3D plane-stress patch, wave arrival,
  cohesive energy, classical cohesive crack and finite sliding: all nine
  serialized evidence records were exactly equal before and after changes.
- Final serial suites: **223 passed, 4 skipped** across three nonoverlapping
  groups. The opt-in real shouldered-specimen tests were explicitly enabled.
- Skips: a two-rank contact test, a distinct-rank thermoelastic test, the
  unavailable optional SIMULIA deck and the opt-in full three-level forced
  vibration study. These are not counted as passes.
- Independent new geometry tests cover affine area/volume, Q1/Q2 connectivity,
  invalid maps/inputs, array-mesh element width and centroid sampling.
- A two-rank check completed all assertions for Q1/Q2 global volume, shared
  boundary measures, owned-cell selection and collective invalid-input errors.
  This machine then hung in `MPI.Finalize`; those processes were stopped.
  Numerical/collective assertions passed, but clean MPI shutdown is **not**
  claimed from that run. Serial test workers recorded pytest's exit status and
  bypassed the same local teardown problem without changing test execution.

Reproduction groups:

1. `test_mapped_grid`, `test_external_elasticity_3d_benchmark`,
   `test_external_inelastic_benchmark`, `test_fracture_fem`, `test_array_mesh_archive`:
   47 passed.
2. `test_dynamic_fracture_benchmarks`, `test_external_contact_benchmark`,
   `test_ratcheting_structure`, `test_external_forced_vibration_benchmark`,
   `test_external_cyclic_plasticity`, with `AGENTFEM_RUN_EXTERNAL_STRUCTURE=1`:
   49 passed, 3 skipped.
3. `test_benchmark_public_workflow`, the three delamination suites,
   `test_cohesive_path`, `test_split_rectangle`, `test_boundary_partition_assembly`,
   `test_interfaces`, `test_sprint_interfaces`,
   `test_thermoelastic_coupling_prototype`, `test_thermoelastic_procedure`,
   `test_release_goldens`: 127 passed, 1 skipped.

No analytical references, acceptance tolerances, loading histories or material
parameters were relaxed. This is a benchmark/platform refactor, not a change to
the mechanical models or a claim of new numerical accuracy.

### Mainline integration follow-up (2026-11-13)

The current `fenicsx-env` run with process-local `FI_PROVIDER=tcp` and single
BLAS/OpenMP threads completes normally; no teardown bypass is used. Four
two-rank Q1/Q2 mapped-grid tests verify root-owned input, global area/volume,
boundary measures, owned centroid selection and collective invalid-input
rejection. Both ranks report four passes and the bounded `agentfem mpi-run`
launcher exits with status zero. These tests are in the existing distributed
mesh CI suite, so clean exit is now an executable regression rather than an
uncommitted local assertion. This does not certify every MPI backend.

The affected serial geometry, cohesive-path and benchmark suite passes 143
tests, with three explicit skips: the separate two-rank contact case, the
unavailable optional SIMULIA deck and the opt-in full three-level vibration
study. Public API generation, focused Ruff and diff checks also pass. Existing
before/after reference evidence above is retained; no new full-composite speed
or scientific accuracy claim is made. Remote macOS acceptance remains required
before merge.

### Candidate cross-check (2026-12-12)

At `9c2efe6e`, the three-level NAFEMS Test 5H refinement ran rather than
using only saved values: all 11 tests passed in 367 s. The independent target,
50-point frequency axis and error limits were unchanged. On a clean checkout,
the macOS arm64 wheel passed the distribution gate (seven templates and a
two-rank solve). Installed viscoelastic and damage projects each reproduced
all 16 frames after restart, all four sparse frames and the final state.
An independent VTK reader warped each frame without losing stress or history.
The installed viewer and recovery group passed 253 serial tests; the skipped
contact redistribution test then passed on two ranks, alongside two thermal
rollback tests. These are local candidate checks, not a blind agent trial or
a native Windows result.

The follow-up whole-tree function comparison found the same Newton right-hand
side in four material procedures. Assembly now owns the shared operation used
by those four routes, the finite-strain user material and finite-strain J2.
The equation and sign are unchanged: assemble, add any native contact terms,
lift prescribed corrections, sum ghost values, negate and set constrained
rows. The caller owns a successful vector; assembly releases a failed one.
Interrupting native contact after allocation now releases the vector and
discards the tangent without changing accepted plastic history. The material
law still owns its update. The matching progress reporters and zero harmonic
boundary conditions also reuse their existing owners. No public API changed.

The four-rank fixed-plane J2 test included two ranks with no contact points.
It recovered from a single-rank rejection, round-tripped the checkpoint and
XDMF/HDF data, and matched the independent displacement within 4.47e-16.

### Project handoff

At `c4d16752`, the ordinary installation ran all 23 example projects.
There were no differences in 633 HDF5 arrays or in their reported quantities
against the frozen baseline. The reference-material example uses its own
installed provider: without it `check` reports the missing extension.

For both the legacy absolute-link format and new relative-link format, copy
each solved project to a different folder and leave the original in place.
`inspect`, `show --files`, `verify` and verification through the copied
`execution.json` selected the copy. Each cohort contained 78 registered
artifacts, 93 saved frame coordinates and 654 XDMF references into HDF5.
Changing one copied field in the regression invalidated the copy, not the
original. This does not promise relocation of separately stored external data.

A damage-plate project moved between installations resumed from its original
checkpoint. Across 16 coordinates, 136 mesh/field arrays (including both
copies of the restart endpoint) exactly matched uninterrupted calculation.
In the draw-bend ZIP, an existing 69.875 mm checkpoint copied to a different
path completed the last forming increment and unloaded. Across 72 frames
the installed VTK reader retained five plastic-strain layers; the deformed
points changed in all 71 transitions. The maximum difference from the saved
reference contour was 3.52e−11 mm over 702 points. This was not a full rerun.

The unit audit also found a missing label on the primary displacement of
user-material solids. Small- and finite-strain output now uses the model's
declared length unit; with no declaration the unit remains unknown. This
only labels new results; no displacement, old record or restart is converted.

A separate handoff test sent Ctrl-C to the test CLI immediately after the
accepted 70 mm checkpoint was published. The two-frame partial XDMF remained
readable and no final result was claimed. After moving the interrupted project,
the installed CLI resumed from that checkpoint and completed the 71-frame
unload. All 702 final contour points were identical to the uninterrupted tail.
Diagnosis distinguishes this user stop from a material or convergence error;
it does not promise a restart if the project never saved a checkpoint.
