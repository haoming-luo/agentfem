# AgentFEM Concepts

Process frames are selected accepted fields, not restart states. Their cadence
is independent of checkpoints and scalar histories. A completed run may retain
one integrity-checked owned checkpoint while preserving many visualization
frames; failure/partial runs retain their restart safety policy. See
`docs/accepted_process_output.md`.

This file defines the vocabulary that humans and AI agents should use when
working with AgentFEM.

## Study

The early analysis context: analysis type, physics, dimension, and modeling
assumptions. Examples include linear static solid mechanics in 2D plane strain,
transient heat transfer in 2D, or second-order dynamics in 3D. A study is a
modeling declaration and validation object; it does not assemble or solve.
Constitutive laws and operators may use it to select modeling assumptions such
as 2D plane strain or plane stress.

An axisymmetric solid is declared as a two-dimensional `(r,z)` Study but is not
a planar unit-thickness approximation. Its displacement is `(u_r,u_z)`, its
stress and strain remain full `(r,theta,z)` tensors, and physical integrals use
the full-revolution `2*pi*r` measure.

## Solution Procedure

A numerical route used to solve a declared study. The study answers what
physical equations and assumptions define the problem; the procedure answers
how the discrete equations advance. Examples are linear static,
implicit-Euler heat transfer, Standard/Newmark dynamics,
Standard/generalized-alpha dynamics, and Explicit/central difference.

`SolutionProcedure` is a compact description used by summaries, validation,
and the same step-provider request that performs lowering. An explicit
`model.step(procedure=...)` therefore changes the selected numerical route; it
is not decorative metadata. It should not grow into a second study object or
force every algorithm parameter into beginner-facing code.

## Model

A lightweight registry of mesh, regions, fields, amplitudes, materials,
constraints, loads, and boundary models under a study. A model supports checks
and summaries for humans and agents. It should not hide operator construction
or solving.

## Mesh

The computational domain and its topology/geometry. Mesh generation may be
application-specific, but standard mesh import, reading, tagging, and boundary
measures should use reusable helpers when possible.

A mesh summary records dimension, local/global entity counts, and available
cell/facet tags. A required-tag check is a modeling guard: it should fail early
when a material region or boundary label is missing.

A numeric mesh archive binds connectivity order, geometry degree, units and
byte identity without defining a physical problem. Input cell tags must follow
the backend's original-cell identity after reordering. Part-exterior extraction
selects global exterior facets by their parent cells; it does not split an
internal shared-node material interface or merge coincident independent nodes.

External CAE mesh formats such as Abaqus input, NASTRAN bulk data, VTK, and
COMSOL-exported neutral formats should be converted into a DOLFINx-readable
format before analysis. AgentFEM treats this as mesh-format conversion, not as a
physics or solver concern.

## Migration Plan

A migration plan is a side-effect-free bridge from an external engineering
model to the ordinary AgentFEM workflow. It retains source identity, naming
scope, regions, material cards, assignments, and unresolved decisions without
pretending that syntax recognition establishes numerical equivalence.

For Abaqus, the plan distinguishes model, Part, Assembly, and Instance scopes;
section assignment remains separate from material behavior. The plan may name
a reviewed native candidate, but only an explicit lowering step may create the
corresponding AgentFEM material, element formulation, load, constraint, or
procedure. A generated migration project is therefore fail closed until its
scientific decisions have been reviewed.

A reviewed native lowering is a second, narrower object. It binds the source
fingerprint, reviewer, unit interpretation, accepted asset mappings, retained
warnings, and generated public AgentFEM workflow. Draft generation and project
activation are separate actions.

## Mesh Region

A named geometric location on the mesh, such as a boundary, material region, or
point set. Loads and constraints should be described as acting on regions and
targeting unknown fields.

Boundary regions provide restricted `ds(tag)` measures. Cell regions provide
restricted `dx(tag)` measures for material-dependent domain integrals.

AgentFEM should treat regions as the user-facing modeling concept and
`MeshTags`/integer tags as implementation details. The long-term mesh/domain
language should follow:

```text
Domain -> Region -> Assignment -> Step
```

Concrete geometry predicates such as disks, boxes, planes, or user functions
are selectors: they are ways to create regions, not the core concept. A region
may also originate from imported CAE mesh semantics such as Abaqus `NSET`,
`ELSET`, and `SURFACE`, NASTRAN sets/properties, or Gmsh physical groups. These
sources should be mapped into the same AgentFEM region interface so materials,
loads, constraints, boundary models, and outputs can all target named regions.

Application examples should prefer named region collections such as
`regions.matrix` or `regions.left_boundary` over exposing `tag=1`, `tag=2`, or
raw `MeshTags` unless the example is explicitly teaching the low-level mesh
tagging layer.

A node region is a named set of finite-element source nodes, commonly imported
from an Abaqus `NSET`. It includes high-order geometry nodes such as C3D10
midside nodes, can drive strong constraints and nodal observations, and does
not provide a surface measure. A boundary region is a set of facets and does
provide `ds`; the two must not be silently interchanged.

## Coordinate System and Reference Point

A coordinate system declares how local vector/tensor components map to global
components. A reference point is a named physical location used to state
remote forces, moments, rigid boundary motions, resultants, and output
origins. These objects record engineering meaning; an independent unknown
reference-point degree of freedom exists only when a solver procedure creates
and couples one explicitly.

## Unit System

A unit system records the consistent base-unit contract used by model numbers.
It is model metadata and validation evidence, not an implicit coefficient
conversion service.

## Selector

A reusable rule for selecting mesh entities by coordinates, imported tags, or
another backend-specific source. Selectors do not generate geometry or meshes;
they answer whether coordinates or entities belong to a region.

Selectors may be composed with boolean logic, for example complement, union,
and intersection. Convenience selectors such as disks, boxes, planes, and
layers are useful for common examples, but `where(lambda x: ...)` should be a
fallback for custom advanced selection rather than the beginner-facing path.

## Region Set

A named collection of related regions, often representing a cell partition,
boundary grouping, or imported set/surface table. Region sets should support
attribute and dictionary-style access, summaries for agents, and optional
visualization fields when backed by cell tags.

For cell material partitions, AgentFEM should check that selected regions do
not overlap and do not leave unassigned cells unless the API explicitly allows
partial partitions.

## Function Space

The finite-element approximation space for scalar, vector, or mixed unknowns.
Examples include displacement, temperature, pressure, and internal variables.

## Unknown Field

An application-level finite-element unknown that bundles the space, solution
field, trial function, and test function. Unknown fields let beginner workflows
say `displacement` or `temperature` instead of manually managing `V`, `u`,
`du`, and `v`.

## Mixed Unknown

A mixed unknown represents coupled fields whose approximation spaces and
stability requirements must be selected together. The public
`velocity_pressure` unknown uses a Taylor--Hood pair for incompressible Stokes
and Navier--Stokes flow and exposes velocity and pressure subfields without
hiding the underlying mixed state. A mesh does not select a stable mixed
method by itself; element pairing, pressure reference or nullspace treatment,
and boundary completeness remain explicit numerical decisions.

## Split Higher-Order Problem

A higher-order equation may be lowered to coupled second-order fields when a
conforming high-continuity element is neither necessary nor desirable. For a
biharmonic problem AgentFEM uses `w = -laplacian(u)` and two reusable
Laplacian blocks. The additional boundary condition required by the split is
part of the scientific contract. If it is derived from public primary-field
data, that closure must be recorded with the result; it must never be inferred
from a hidden reference solution.

## Field

A finite-element function living in a function space. Fields may represent an
unknown, a state variable, a coefficient, or an output quantity.

AgentFEM fields support eager same-space field algebra. For compatible fields
on the same function space, operations such as `u + dt * v` immediately compute
and return a new field with numerical dof values, similar to Cast3M field
operations or tensor-style array arithmetic. This is intentionally different
from symbolic weak-form expressions.

## Amplitude

`amplitudes.quintic_step(...)` is a C2 polynomial transition with zero first
and second endpoint derivatives. `smooth_step(...)` retains its existing
half-cosine meaning. These are different loading histories, not interchangeable
spellings. Rigid-motion schedules may consume an explicit amplitude on their
physical start/end interval; that amplitude is part of restart identity.

A named time history or scale factor used to drive prescribed data. Amplitudes
may be constant, ramped, tabular, sinusoidal, or application-defined. They are
model assets, but they are not finite-element fields: they do not own a
function space or spatial degrees of freedom.

Loads, constraints, sources, and prescribed data may reference amplitudes.
Model-owned amplitudes can be registered once and referenced by name. Their
independent coordinate follows the owning Step: a one-solve static analysis
evaluates the step-end value at 1; nonlinear statics evaluate the normalized
load coordinate from 0 to 1; transient procedures evaluate physical time.
An amplitude-driven nonlinear natural load supplies the complete load scale
and is not multiplied by a second hidden ramp. A natural load without an
amplitude follows the Step's default proportional ramp.

An amplitude basis is an ordered set of named, serializable histories with a
declared coefficient vector. It is a scientific input asset for multi-actuator
loading, inverse problems, impact design, and response studies. Built-in
histories expose value, velocity, acceleration, endpoint audits, and a content
fingerprint. An arbitrary Python callable remains a supported escape hatch but
is explicitly non-serializable unless the user supplies a separate record.

## Cycle Coordinate and Cycle Block

Fatigue cycle count is an independent physical coordinate. It is not physical
transient time and it is not an output-frame index. A cyclic fatigue procedure
may solve the peak and valley of a load cycle, then advance irreversible state
over an accepted integer cycle block.

A cycle block has explicit begin, commit and rollback semantics. Adaptive
cycle jumping must bound a declared damage/front increment, land exactly on
requested output and checkpoint cycles, and record why the jump was selected.
Material-point equivalence under constant extrema is necessary but does not
replace a global structural cycle-jump error check as the crack changes the
equilibrium solution.

## Engineering Assessment

Measured specimen lives are separate from simulated damage: `LifeObservation`
and `life_survival` retain source, exact test conditions and right censoring.
Pointwise survival confidence limits are not design-life allowables. See
`docs/life_observations.md` for the bounded statistical contract.
For a fixed test plan with known outcomes at a prespecified horizon,
`fixed_horizon_reliability` also handles zero failures with exact two-sided
binomial limits; early censoring is not silently discarded.
`life_prediction_errors` compares an already frozen point prediction with each
specimen outcome. It preserves right-censoring bounds, reports exact errors
only on failures and does not infer validation independence or an allowable.

An engineering assessment consumes simulation histories and reviewed project
data without changing finite-element equilibrium or constitutive state. The
first creep--fatigue contract keeps creep time fractions, stress-life fatigue
damage, and an interaction diagram as separate inspectable assets. Every
rupture relation and nontrivial interaction curve retains its source;
AgentFEM does not embed licensed or material-specific allowable data.
An explicit rupture-table `in_units` transformation changes only numerical
unit representation and retains its source and conversion factors. It does
not relabel accepted histories or alter the material's scientific meaning.
The scalar strain-life option uses a calibrated Coffin-Manson-Basquin curve
and an explicitly declared signed total mechanical strain history. It reuses
rainflow and the same interaction assessment without converting PEEQ into a
cycle amplitude or feeding assessed damage back into equilibrium. See
`docs/strain_life_assessment.md` for the calibration and mean-stress boundary.
Time-fraction quadrature may explicitly subdivide interpolated input intervals;
this is not extra physical sampling or an integration-error certificate.
Calibration may be declared in cycle counts or, using `from_strain_domain`,
total mechanical strain amplitude. Model-implied cycle endpoints in the latter
case are distinct from the scatter of observed failure lives.

## Constitutive Law

A declared strain-history runtime lowers a reviewed user source into existing
material and execution contracts. Its manifest describes source dependencies,
state layout, unused channels and the chosen kinematic/work convention; it is
not an operational project setting. The runtime owns transport and batching,
not constitutive equations or global acceptance. Unsupported context-dependent
laws retain the complete material-point input contract rather than fabricated
physical inputs. See `docs/strain_history_runtime.md`.

A local response relation that maps state to stress, flux, tangent, or another
response quantity. Elastic stress-strain equations belong here. Future
viscoelasticity, plasticity, thermal conduction, and coupled response laws
should also live here.

A constitutive name does not imply a complete FEM analysis. AgentFEM records
whether a capability is FEM-integrated, material-point verified, or a
postprocessor. The first global J2 route has committed/trial quadrature state,
an algorithmically consistent tangent, rollback/cutback, rank-count-portable
restart, and serial/MPI evidence from a public thick-cylinder structural
benchmark. Temperature-dependent Arrhenius power-law creep is integrated in a
three-dimensional or axisymmetric small-strain global Step with shared
quadrature state, shared E(T)/nu(T)/alpha(T) thermoelastic properties, an
analytical algorithmic tangent, atomic cutback/restart, prescribed temperature
histories, mechanical work/energy evidence, and serial external structural
evidence. Its distributed state is MPI-safe, while distributed global
equilibrium retains an explicit experimental boundary. `isotropic_sinh` reuses
that implicit lifecycle with a separate experimental global-patch gate.
`CreepPlasticityMaterial(creep=..., plastic=...)` solves simultaneous creep
and J2/Chaboche evolution with a joint state and consistent tangent; its current
global scope is serial homogeneous 3D small strain with constant elastic and
plastic parameters, optionally prescribed temperature/Arrhenius creep. Neither
composition implies heat generation, contact or distributed admission. Other creep
families remain local or assessment capabilities unless their own catalog
evidence says otherwise. Path-dependent material FEM integration additionally
requires quadrature state, a consistent tangent or documented alternative,
increment control, convergence evidence, and restart behavior.

A cyclic cohesive law is one path-dependent constitutive family. Its platform
contract is the monotonic limit, local cycle extrema, fatigue threshold,
irreversible state, dissipation and transaction lifecycle. One fatigue damage
formula is a replaceable implementation of that contract, not the definition
of fatigue fracture in AgentFEM. Scalar Mode-I cycles use positive normal
opening extrema. The experimental mixed-mode route instead consumes complete
local valley/peak jump vectors and a declared cohesive-energy driver; its
`GI_COH` and `GII_COH` quantities are local material forces, not structural
J-integral or VCCT results.

A global cyclic-fatigue step is a lifecycle consumer, not another material
law. It solves accepted load extrema, advances all named interfaces as one
cycle-block transaction, re-solves the degraded structure, and commits only
when damage, structural-feedback and optional energy errors satisfy the
declared tolerances. Cycle count remains independent of physical time and
output frames. The finite-element equilibrium adapter remains independently
replaceable so the same controller can serve hyperelasticity, plasticity and
future user-material providers.

The first native equilibrium adapter combines a UFL finite-strain bulk
residual and automatic-differentiation tangent with analytically integrated
2D/3D cohesive forces and algorithmic tangents in one PETSc Newton system. It
supports physical scalar force control, strong-constraint reactions, serial
and sparse-owner MPI assembly, while leaving cohesive state commit/rollback to
the owning monotonic or cyclic Step. A converged Newton correction therefore
does not silently advance crack history.

An experimental generic implicit `UserMaterial` consumer now integrates
declared reference `dP/dF` and named history through ordinary `model.step`.
The local contract supplies Cauchy stress; the driver transforms it to first
Piola for total-Lagrangian assembly. A positive physical duration maps the
normalized path to material time. Candidate evaluations never commit history;
accepted response fields are restored directly rather than reconstructed with
an invented time increment. The scope is serial homogeneous 3D, plane strain,
or explicitly declared reflection-symmetric plane stress, with strong
constraints/reference dead loads and same-layout restart. The bounded
`PlaneStressReduction` solves positive thickness stretch from transverse
equilibrium and supplies a separate Schur-condensed in-plane tangent; the
material retains its full 3D Cauchy response and `dP/dF`. Effective thickness
belongs to State, not a hidden material or case cache. It is not a shell or
an automatic multiaxial extension of a one-dimensional experiment.
No new material-specific Model or Solver API is introduced. See
`docs/history_material_workflow.md` for limits and executable evidence.
An optional prescribed uniform kelvin temperature, constant or a frozen scalar
physical-time history, supplies endpoint temperature and its increment to
that same local update. The Procedure owns knot alignment, cutback and accepted
TEMP output/restart. It does not solve a heat equation, add thermal strain
outside the material, or infer a thermomechanical energy balance.

### Material stability envelope

A `FirstPiolaTangentEnvelope` is optional material-owned stability evidence,
not a constitutive update or time integrator. It bounds symmetric `dP/dF` in
reference configuration over a principal-stretch domain and all of the
provider's admissible internal states/inputs. The Operator supplies geometry
and mass conversion; the Procedure composes contributions and selects time.
Observed violations reject the increment. A declaration is not a proof of
nonlinear trajectory stability or scientific verification.

### Finite-rotation elasticity

`constitutive.saint_venant_kirchhoff(...)` explicitly couples Green–Lagrange
strain to second Piola–Kirchhoff stress. It supports finite rotations with
small material strains through the existing nonlinear-static Study and Newton
Procedure. Plane stress eliminates the thickness strain; it is not a renamed
plane-strain law. Standard `S` output remains Cauchy stress. See
`docs/guide/geometric_elasticity.md`.

## Material Record

A reusable set of material constants with units and provenance. Material
records are data assets. Constitutive laws are equations. Keep these concepts
separate so one material record can be used by different solvers or law
families when appropriate.

## Material Properties

A typed parameter object created directly by a user or loaded from a material
record. For example, isotropic elastic properties store `young`, `poisson`, and
`density`; the constitutive relation uses those properties to compute stress.

## Material Frame and Fiber Frame

A material frame is a right-handed orthonormal basis attached to a material
assignment, not a duplicate set of constitutive constants. The same
orthotropic behavior may be assigned to different regions with different
frames. Constant 2D and 3D frames are lowered by the standard small-strain
elastic operator; spatial fields and finite-strain frame evolution require
their own explicit providers.

A fiber frame contains two independent structural directions. It is distinct
because textile warp and weft may become non-orthogonal during trellising.
Treating those directions as an ordinary orthonormal coordinate system would
erase the in-plane shear measure that a forming model needs.

## Ply and Laminate Section

A ply binds a plane-stress material behavior to a thickness, section angle,
integration-point count, and stable name. A laminate section owns the ordered
through-thickness placement, reference-surface offset, classical `A/B/D`
operators, and per-ply recovery. It does not choose a shell element or a
Solution Procedure.

For small rotations, use `operators.laminated_shell_operator` with DKT
triangles (thin limit) or Q1 quadrilaterals (MITC4 / warped MITC4+).
Give every Q1 ply its local `transverse_shear=(G13,G23)` in stress units.
The section rotates and thickness-integrates the full 2x2 shear law,
using a common shear strain and correction (default 5/6). The assumption
does not recover layerwise interlaminar shear. The ordered normal controls
the signs of bending and shear resultants. Use SF, SM and (Q1 only) SQ;
a laminate cannot use the homogeneous linear top/bottom stress formula.

```python
ply = materials.ply(law, 0.002, angle=30., transverse_shear=(4e9, 2e9))
section = materials.laminate([ply])
K = operators.laminated_shell_operator(
    shell.trial, shell.test, section=section, direction=(1., 0., 0.),
    normal=(0., 0., 1.))
F = operators.shell_pressure(shell.test, pressure=-800., normal=(0., 0., 1.))
model.step(target=shell, K=K, F=F).solve()
W_num = 0.5 * operators.quadratic_form(operators.shell_drilling_operator(K), shell.value)
```

A positive pressure here follows the **chosen** reference normal. The
default drilling spring penalizes relative spin. An explicit
`drilling="normal"` instead stabilizes just the independent normal
rotation of a flat plate with an unloaded or fixed drill. It is a consistent
distributed spring, not a discrete nodal diagonal; it penalizes an imposed
rigid spin and is not for free-body motion. Neither spring is a physical
ply modulus. The model does not cover large rotations or forming.

### Projected dilatation of wedges

Use `mesh.mapped_grid(..., cell_type="prism")` with linear geometry and
`elements.prism15_displacement_element()` for six corner and nine edge
displacements. Under `operators.elastic_stiffness(..., mean_dilatation=True)`
the small-strain isotropic affine wedge projects divergence onto the four
linear modes and retains the full deviator. Use
`operators.projected_dilatation(u)` also for mean stress. This is not
a curved wedge importer. Mixed triangle/quad facet assembly is not assumed:
a uniform pressure on the **entire** skin is equivalently the work of
`operators.stress_work_vector(u.test, -p*np.eye(3), measure=ufl.dx(degree=4))`.
Do not use that identity for partial, varying or follower loads. These
extensions are tested on local DOLFINx/PETSc; no precompiled wedge runtime
or nonlinear projected material update is implied.

## Surface Constitutive Law

A surface constitutive law maps surface kinematics to membrane, transverse-
shear, or bending resultants and a consistent local tangent. It is an extension
boundary between reusable material physics and a membrane/shell provider.

The initial woven-fabric law keeps yarn tension, trellising shear, and bending
independent and reports convected fiber directions and stored energy. Its
tension and trellising channels now enter an experimental finite-kinematics
in-plane membrane Step. The membrane provider rejects nonzero bending rather
than silently ignoring it. Objective director-shell measures are a separate
local kinematic foundation; a global shell still requires interpolation,
locking control, assembly, output, and independent benchmark evidence.

## Constraint

An essential or algebraic restriction on degrees of freedom. Dirichlet data,
periodicity, and MPC relations are constraints.

Neumann force, flux, and traction terms are not constraints.

## Nonmatching Interface

A fixed nonmatching interface keeps geometric integration separate from its
traction law. The experimental coplanar P1 route uses common-refinement
quadrature without replacing either side's interpolation. Its elastic
linear-static Step is serial and small-strain; local damage transactions do
not imply global damage evolution, finite rotations or portable restart.

For the bounded finite-reference Hex8 route, an equal-stiffness elastic
nonmatching bond may coexist with one serial/MPI translating-plane contact boundary
on disjoint trace nodes. This composes existing Operators and State transactions;
it does not imply a damage-to-contact transition or convected anisotropic law.

## Load

A weak right-hand-side source term, such as body force, heat source, Neumann
flux, or traction.

Natural boundary data is expressed as a load because it enters the weak form,
not as a direct dof restriction.

## Boundary Model

A weak boundary physics model that is not simply an external load. Robin,
impedance, convection, and absorbing boundaries are boundary models.

### Rigid surface and prescribed rigid motion

A rigid surface describes geometry; prescribed rigid motion describes its
kinematics; a contact boundary model supplies the law that couples that surface
to a deformable field. These are separate assets so changing a tool path does
not redefine contact enforcement, and changing a contact law does not redefine
geometry.

Accepted contact samples distinguish reference material positions from current
slave positions and projected master positions. Their point IDs, pressure and
integration weights share one trace and a declared measure configuration.
Reference-area nominal pressure must not be relabeled as current-area Cauchy
traction. Reference coordinates are optional for legacy external providers;
exports report their absence instead of reconstructing them from current
positions. Contact sample archives are observations, not restart state.

Every rigid surface exposes one solver-neutral projection contract: query
points, closest points, admissible-side unit normals, signed gaps, validity flags, the
projection method, geometry fingerprint, and optional stable entity identities.
An entity identity is never valid without its geometry fingerprint. Positive gap denotes
the admissible half-space and negative gap denotes penetration. A discrete or
trimmed surface must report failed projections explicitly; it may not return a
plausible closest point and silently treat it as valid.

Discrete projections may additionally carry local coordinates. Triangle
surfaces use three barycentric weights in the reviewed connectivity order, so
`weights @ facet_vertices` reconstructs the closest point. Local coordinates
are bound to the facet ID and geometry fingerprint; invalid projections carry
NaN coordinates rather than a reusable-looking location.

The initial analytical plane route uses a point and outward unit normal. Its
orthogonal projection is exact and therefore has no facet identity. The same
geometry contract is used after solve to audit nonzero-reaction contact nodes;
this is independent evidence for the weak-form gap convention rather than a
second contact law.

Analytical circles/spheres and infinite circular cylinders provide exact
radial projection. Their `admissible_side` is explicit: `exterior` points the
normal away from the body and `interior` points it into a cavity. A query at a
sphere center or on a cylinder axis has no unique closest point and therefore
returns `singular_projection`, not an invented normal. A finite capped
cylinder remains a compound/trimmed surface and is not implied by this asset.
The optional cylinder `axial_interval` bounds its lateral patch along the
supplied axis. It admits only strict-interior radial projections; queries
at or beyond either rim return `unsupported_rim`. It neither adds caps nor
silently extends a finite tool to an infinite one.

An oriented three-dimensional triangle surface is the reference discrete
geometry asset. It validates indices, scale-aware facet area, duplicates,
shared-edge orientation and manifoldness; preserves stable facet IDs and a
geometry fingerprint; and distinguishes `no_candidate` from
`ambiguous_projection`. Its built-in exhaustive closest-point search is a
correctness oracle for accelerated backends, not an industrial search path.
It is not yet accepted by the bounded plane-contact Operator.
An independent experimental facet Operator now consumes reviewed
triangulated projection evidence in the serial finite-J2 Step. It contributes
reference-area normal-penalty residual and a planar-branch Newton tangent.
The serial source candidate lifts that native tangent when its trace shares
strong Dirichlet DOFs, then preserves identity rows/columns; this does not
admit non-smooth edges or distributed contact assembly.
For one normalized prescribed motion, its BVH searches in the rigid reference
frame and publishes accepted-path tool force, moment and work. It rejects
active free or noncoplanar features of an open patch. A selected face-interior
planar branch has bounded serial penalty-Coulomb evidence. The affine-periodic
J2 route also admits selected locally planar Coulomb branches, with total
bulk/contact assembly before MPC reduction and joint trial history. This is
not general frictional feature traversal; the current geometry/friction/MPC
matrix in `docs/guide/model_setup.md` defines the admitted combinations.
Distributed implicit assembly remains rejected. A separately certified closed-convex tool has a
one-sided selected-feature branch; none of these routes certifies general
faceted die forming.

`triangle_surface_bvh(...)` builds a deterministic, process-local AABB tree
over that reviewed surface. The tree changes only broad-phase candidate
discovery: its leaves call the same exact triangle kernel, retain every
equidistant candidate needed by `ambiguous_projection`, and return the same
`SurfaceProjection` contract. Optional diagnostics record visited tree nodes
and exact facet evaluations per query.

`partition_triangle_surface(...)` and
`distributed_triangle_surface_bvh(...)` form the MPI correctness reference.
Each rank owns only its deterministic stable-ID facet shard and local BVH;
rank-local queries and nearest-candidate evidence are then reduced with the
same ambiguity rule as the serial oracle. Diagnostics state the gathered byte
volume and explicitly mark neighbor routing as absent. This proves that
projection physics is partition independent, not that industrial-scale
parallel contact search is complete.

The routed distributed search adds one conservative optimization without
changing that contract. A deterministic spatial-centroid partition gives each
rank a compact bounding box. The closest rank box is queried first; its exact
distance bounds a second sparse exchange to every rank box that could still
tie or improve the answer. The all-gather path remains the oracle. Diagnostics
record queried ranks, avoided messages and approximate payload volume. The
routed exchange uses packed numeric `MPI_Alltoallv` buffers; this does not yet
claim a general neighborhood-collective or extreme-scale search.
Two-dimensional rotation is one counter-clockwise angle; three-dimensional
rotation is an axis-angle vector. A normalized Procedure coordinate scales the
declared end translation and rotation. The contact Operator owns gap, penalty
potential, residual, tangent, resultant force, and moment. The Procedure owns
accepted path stations and rollback. Result/Verification integrates generalized
force against translation and rotation; it never infers moving-tool work from
contact energy.

Explicit penalty contact adds a numerical stiffness that can control the
central-difference time increment independently of the body's wave-speed
limit. A contact stability estimate is therefore Operator/Procedure evidence,
not a material property and not a Model asset. The reviewed bounded route uses
the actual trace interpolation, positive quadrature, normal/tangential penalty,
Coulomb pressure-cap coupling, and lumped displacement mass to form a
conservative mass-scaled spectral upper bound. Curved-normal geometric
stiffness remains outside that bound and therefore fails closed in automatic
mode. Because body and contact stiffness add, their spectral upper bounds must
be added before converting the result into a time increment. Taking the
smaller of two separately derived time limits is not generally conservative.

## Form

A UFL expression representing a weak-form contribution before assembly.

## Operator

An assembled vector, matrix, diagonal/lumped operator, or linear algebra object
that acts on a field or residual.

At the application layer, operators should read like engineering finite-element
notation: `K u = F`, `M a + C v + K u = F`, or
`(C/dt + K) T = C T_old/dt + Q`. AgentFEM operator constructors may still
store UFL expressions before assembly, but their names should communicate the
matrix/vector role.

Operator contributions should remain addable. A multi-material stiffness may be
represented explicitly as `K = K1 + K2` or, preferably in audited scripts, as
`operators.combine(K1, K2, name="K")`.

Model-first helpers such as `model.stiffness(u)` may generate these
contribution sums from registered materials and regions, but the generated
operator should still be inspectable.

## Analysis Step

An engineering configuration may predefine snapshot fields from a previously
solved analysis. Copy requires identical function-space identity; explicit
interpolation requires the same runtime mesh and value shape. A declaration
does not infer physical time, units, cross-mesh mapping, or a live coupling.
`state.field_transaction(...)` owns collective in-memory nodal rollback;
`configuration.field_transaction(...)` includes its predefined targets and
explicitly named downstream unknowns. It does not replace constitutive-state
transactions or serialize a combined multiphysics restart.

A solve stage under a study. A step records the analysis method, time increment
when relevant, visible operators, boundary conditions, and solver options.

Examples include a linear static step solving `K U = F` and an implicit Euler
heat-transfer step solving `(C / dt + K) T_next = C T_old / dt + Q`.

Transient steps share one result lifecycle. Calling
`step.solve_result(output="results.xdmf")` advances the procedure, writes its
default primary/state fields to one XDMF/HDF5 series, records every accepted
time increment, and attaches those artifacts to the returned
`SimulationResult`.

A model-owned step may retain its completion request:
`model.step(target=u, output="results.xdmf").solve_result()`. The numerical
provider still owns assembly and advancement; the common completion layer owns
result metadata and artifacts. This keeps output out of solver dispatch while
allowing a case to declare its intended product beside the Step.

Completed stateful static/transient procedures use the same result vocabulary.
J2 and creep keep accepted integration-point fields as raw constitutive
evidence and write separately named recovered cell fields when
`solve_result(output=...)` is requested. Output never silently converts an
integration-point field into a smoothed nodal field.

Accepted-increment history requests are procedure-independent. Heat,
Standard dynamics, and Explicit dynamics all accept `history=(...)` on
`run()` or `solve_result()`. A request is evaluated only after the increment
has been accepted, then follows the same checkpoint/restart and result
contract as built-in energy or conservation histories. Requests must remain
unchanged across continuation because missing past states are not fabricated.

For local material assessment, a quadrature history is not a nodal probe or a
history of spatial extrema. The serial Cartesian 3D creep Step accepts
`material_points=(results.material_point("site", cell=..., point=...),)`.
Original input-cell identity and reference quadrature index select one fixed
material location. The Procedure samples stress, total tensor strain, committed
internal variables and supplied kelvin temperature at each accepted increment;
Result retains their shared mesh/rule/material/time identity. Checkpoint restore
includes these histories atomically and refuses a changed selection. No missing
initial equilibrium state or past fields are reconstructed. This first consumer
also has a serial finite-strain UserMaterial consumer. That route records
full `S/P/F`, total Green–Lagrange `E_GL`, state and supplied uniform `TEMP`;
it does not relabel finite strain as infinitesimal or mechanical strain.
Both consumers preserve selection and accepted history through their existing
restart contracts. MPI and other Step families remain separate admission gates.

A time input also declares what it can invalidate: right-hand side, operator,
accepted state, or output only. The owning Procedure uses that declaration to
select matrix reuse or refresh. Linear implicit dynamics and linear
implicit-Euler heat transfer may reuse one prepared operator for RHS/output-
only changes; nonlinear first-order residuals remain per-step assembled.
Untyped callbacks take the conservative refresh path.

The step should not hide the finite-element meaning. It is the place where
visible operators become a solveable algebraic problem.

For a generalized Hermitian modal Step, SLEPc supplies mass-normalized
eigenvectors. AgentFEM separately fixes their otherwise arbitrary sign through
one deterministic global degree-of-freedom convention and records both
mass-orthogonality and stiffness-diagonalization errors. A mode shape is a
normalized spatial pattern, not a physical displacement until a modal
coordinate supplies its amplitude. A repeated eigenvalue has no unique ordered
set of eigenvectors, so AgentFEM clusters the spectrum and compares the whole
invariant subspace rather than treating one solver-dependent rotation as a
scientific identity. A result records if its requested truncation cuts such a
cluster.

Material-point procedures use the same ownership logic without pretending to
be global FEM analyses. `GeneralizedMaxwell.history(...)` advances accepted
branch state increment by increment and returns a `SimulationResult` carrying
stress, internal state, work, stored energy, dissipation, and balance. The
global tensor-valued viscoelastic residual and tangent remain a separate
provider responsibility.

## Increment, Attempt, and Iteration

An Increment advances load or time within one analysis Step. An Attempt is one
try at that Increment; a failed nonlinear attempt may be rolled back and
retried after a cutback. An Iteration is one Newton correction inside an
Attempt.

Automatic incrementation chooses accepted Increment sizes from convergence
behavior. Its `max_increments` value is a termination limit, not a requested
count. A fixed subdivision is a separate, explicit policy. Newton `max_it`
limits Iterations in one Attempt and therefore has different semantics.
For stateful materials, a converged global Attempt may still be rejected when
a declared inelastic-state increment is excessive; that is a physical/numerical
acceptance control, not a Newton tolerance.
Implicit creep may also declare an endpoint creep-rate error tolerance. It
controls physical-time integration accuracy independently of both the Newton
residual and the magnitude of the accepted CEEQ increment; failure of any one
criterion rolls back the same complete transaction.

## Output Interval and Frame

A continuation view is a presentation index over existing frame segments, not
a new result or checkpoint. `results.join_xdmf_segments` checks reference mesh,
schema, order and shared-boundary values without copying heavy data. Requested
stations can be audited explicitly; no interpolation or scientific continuity
is inferred from an ordered visualization.
An explicit `overlap="identical"` policy can verify and deduplicate an interval
recomputed from an older checkpoint. It does not select between conflicting
solution branches or relax exact field equality; the default is boundary-only.

A visualization frame owns one geometry and the point/cell attributes attached
to that geometry. Element node ordering is a backend output responsibility,
not an application modeling choice. Field length alone is not a spatial map.
The serial unified writer validates a complete frame before storage, preserves
the time/schema contract, and shares unchanged reference geometry. Presentation
validity and scientific verification remain distinct.

An output interval or time point requests when fields should be persisted. A
Frame is the saved result state produced at one such point or accepted
Increment. Frames do not drive the nonlinear algorithm. Exact output marks may
require the solver to land at those values, while cutbacks may introduce
additional internal Increments.

## Element Policy

A reusable interpolation, quadrature, or integration choice. DOLFINx should
remain the backend, but AgentFEM may eventually name common element policies for
consistent human and agent workflows.

## State

A collection of fields used by a solver or time integrator. Examples include
first-order transient states and second-order displacement/velocity/acceleration
states.

State snapshots and restores reject non-finite field values. Checkpointing a
NaN or infinity would preserve file bytes but not a valid numerical state, so
this guard belongs to State rather than to an output format.

For explicit second-order dynamics, the state may also store a mid-step
velocity such as `v_mid`, because central-difference boundary damping and
absorbing boundaries often use half-step velocity data.

## Quadrature Transaction

The atomic committed/trial state mechanism used by integration-point material
models. A transaction begins from committed state, allows repeated trial
updates during global iterations, commits all state variables only after an
accepted increment, and rolls every trial variable back after rejection.

The transaction does not define stress or a material law. J2, creep, damage,
and user-material adapters supply distinct updates and consistent tangents
while sharing state-transition and restart semantics.

## Time Integrator

Numerical mass scaling is a Procedure policy, not a new material density.
`time.FixedMassScaling` declares factors and an added-mass budget;
`time.InitialMassScaling` constructs fixed nodal mass from the current mesh,
declared reference stiffness and admitted initial penalty/damping operators;
`time.TargetIncrementMassScaling` computes factors from provider-supplied named
operator majorants. The owning State retains accepted mass, artificial energy
and momentum inputs, rollback and restart. Bound-provider identity and coverage
are explicit. A target increment is not a nonlinear stability certificate or
a claim that altered inertia preserves the physical response.

A time integrator advances a transient state according to a named numerical
method. AgentFEM provides implicit Newmark and generalized-alpha descriptions
for linear structural dynamics and
`time.explicit.central_difference(...)` for explicit central difference, i.e.
the Newmark family with `beta=0` and `gamma=1/2`.

Integrator names should describe the analysis route first, such as explicit
dynamics, and expose method parameters through `summary()` rather than forcing
beginner workflows to start from algorithm parameters.

## Problem

A discrete algebraic or transient system, such as `K x = F`,
`C xdot + K x = F`, or `M a + C v + K u = F`. Problems solve systems; steps
describe the analysis stage, studies declare context, and models register
assets.

## Diagnostic

A scalar or field quantity used to inspect correctness, convergence, stability,
or physical behavior.

## Simulation Result

An accepted-history journal is an append-only reporting artifact, not a solver
state or restart checkpoint. `results.AcceptedHistoryJournal` receives newly
accepted reporting stations from one writer. Its digest chain and externally
retained final tip detect damaged, reordered, or truncated evidence; they do
not confer scientific validity or replace the State lifecycle. A restart may
create another journal segment while retaining its checkpoint provenance.

The scientific view of one completed analysis: named quantities of interest,
fields, histories, solver/model metadata, and artifact links. XDMF, CSV, and
NumPy files are result artifacts rather than the result abstraction itself.
A simulation result can supply declared campaign outputs without serializing
live finite-element fields into a tabular dataset. Execution status and
scientific trust are separate attributes. A result can also attach a
content-addressed scientific-input manifest before its artifact seal is
written; an empty declaration remains explicitly incomplete.

## Runtime Lock

A runtime lock freezes the compatibility-relevant execution identity for a
campaign: AgentFEM and backend versions, Python and scalar types, MPI vendor
and rank count, and either the source commit/dirty state or installed
distribution identity. Paths and the working directory remain evidence but do
not gate compatibility. Runtime identity, scientific input identity, and the
result artifact seal are distinct records; none of them is a validation claim.

## Scientific Input Manifest

A deterministic identity for the parameter values, mesh and source files,
materials, loads, constraints, procedures, output/observer plans, and resolved
model structure that a campaign can actually describe. Files are hashed by
content; arrays by dtype, shape, and content; public scientific objects by
their IR or summary contract; callable source files, defaults, closures, and
bound state are included when available. The same manifest can be attached to
one `SimulationResult`. Opaque runtime objects remain visible and make coverage
incomplete rather than receiving a misleading identity.

## Event Observation

An event observation records when a declared response first crosses a physical
threshold. It carries the sample bracket, localization rule, direction, and
left/right censoring status. Linear interpolation is an assumption for a
continuous monitored response, not an exact event solve for discontinuous
damage, contact, or active-set changes.

## Verification Claim and Trust Level

Aligned history errors are descriptive observations, not acceptance decisions.
Coordinate-weighted errors integrate a declared piecewise-linear sampled path;
they do not infer unsampled peaks, uncertainty or independence. The existing
VerificationClaim remains the owner of the criterion and scientific decision.

Numerical constraint work is distinct from stored energy and irreversible
dissipation. In bounded constant-normal plane augmented contact, accepted pressure/gap
endpoints define signed normal work and a non-cancelling discrete work bound.
That bound does not bound the unknown continuous path or prove integration
accuracy. Results retain raw and contact-aware energy residuals; increment
refinement and explicit verification remain necessary. Only accepted states
enter the work history, and missing checkpoint history is not reconstructed.
For prescribed plane translation, structural contact work is tool work plus
relative-gap work. The tool follows the Step's resolved amplitude, while the
multiplier basis follows fixed material-side reference nodes. Checkpoint
restoration must agree on both identities; this is not a general history
transfer rule for rotating normals or changing contact partitions.

Multiplier acceleration is a numerical Procedure policy, not a material law.
Its secant history belongs to one attempted increment and is discarded on
retry or restart. Changing the policy must not change contact acceptance or
permit a failed trial to enter State. A partial-contact patch needs its own
opening/recontact checks; a uniformly compressed patch alone is insufficient.

A verification claim binds an observable to a reference, criterion,
applicability domain, evidence record, and passed/failed/inconclusive decision.
The ordered result trust levels are `not_computed`, `computed`, `converged`,
`verified`, and `validated`. A result advances only when the required evidence
passes; an inapplicable theory remains inconclusive.

Routine users apply `exploratory`, `engineering`, or `release` with
`SimulationResult.verify(...)`. Automatic runtime checks remain distinct from
scientific claims, so convenience cannot turn finite output into validation.

`validated` is reserved for explicitly labeled physical or experimental
validation claims. A fixed-mesh Golden or cross-code comparison is verification
evidence, not experimental validation.

## Benchmark

A standard verification problem with expected quantities and tolerances.
Benchmarks validate platform capabilities; examples teach workflows.
The benchmark registry links a stable identifier, criterion, reference,
automated test, and capability maturity.

## AF-IR Document

A versioned, JSON-safe scientific record of the supported AgentFEM model
structure. AF-IR 0.1 is experimental: it records public semantics and marks
unresolved backend runtime objects as opaque. It is not yet a complete
backend-neutral executable serialization.

The readable Python program remains the primary authoring language. AF-IR is
the persistent exchange, validation, provenance, and future lowering artifact.

## Validation Issue

An addressable finding with a stable code, scientific-object path, severity,
message, repair hint, and optional context. Validation reports let people and
agents repair a model at the level of `model.materials[1].region` or
`model.steps[0]`, rather than inferring scientific intent from a Python
traceback.

## Backend Adapter

The explicit boundary through which a supported scientific operator is
compiled and assembled by a numerical backend. FEniCSx is the only production
backend in the current release. The adapter is a seam for progressive
architecture, not evidence of multi-backend coverage.

## Parameter Space

An ordered, typed schema for related simulation cases. Each parameter carries
its admissible values and may carry units, description, nominal value, and
linear or logarithmic scale. A parameter space is scientific input metadata,
not merely a matrix column list.

## Campaign

A reproducible collection of immutable-by-construction case variants. A
campaign binds a parameter space and sampling plan to deterministic case IDs,
fresh case construction, declared output quantities, execution evidence,
failure records, and resumable artifacts.

Within-case MPI and across-case distribution are distinct. All ranks may
cooperate on one FEniCSx solve. Independent cases may use the spawned local
process provider, while deterministic campaign-plan shards may be sent to
separate MPI jobs or schedulers. Python threads and post-initialization process
forking are not assumed to be safe FEM executors.

## Convergence Certificate

A multi-axis decision assembled from Campaign evidence. Each axis declares its
characteristic size and fixes every other varying parameter. Each observable
declares a relative, absolute, or exact comparison policy. Missing/failed
cases, ambiguous slices, unavailable order evidence, and topology/event changes
remain passed, failed, or inconclusive addressable checks rather than being
removed from a plotted refinement curve.

## Response Experiment

A response experiment asks for derivatives of named outputs with respect to
named scientific parameters. Its first provider uses forward, backward, or
central finite differences lowered to an ordinary Campaign, so baseline and
perturbed cases retain deterministic identities, failures, cache/restart
behavior, units, and provenance. Future tangent-linear or adjoint providers
must satisfy the same result contract; irreversible events are not assumed to
be differentiable.

## Scientific Dataset

Successful campaign samples together with their parameter schema, output
names, units, shapes, field encodings, case identities, provenance, and
artifact links. A scientific dataset must retain enough information to explain
what a learned mapping means and which simulations supplied its evidence.

## Surrogate Model

A learned or reduced-order approximation to a declared mapping. In AgentFEM,
the model is incomplete as a scientific asset until it has independent
validation evidence, a stated applicability domain, and defined behavior for
out-of-domain inputs.

Surrogates may substitute for repeated solves, accelerate components inside
FEM, or participate in hybrid screening/active-learning loops. These roles
require different evidence.

## Predefined Crack Geometry and Crack Tip

A predefined crack geometry is a scientific input asset, not a solver-owned
string or a plotting annotation. The first public contract is a named,
oriented, straight segment in two dimensions. A `CrackSet2D` preserves stable
crack and tip identities, reference coordinates, tangent/normal directions,
and a content fingerprint across FEM, cohesive, XFEM, phase-field, and neural-
field consumers.

The segment orientation defines the reported local coordinate and sign
convention; it does not prescribe Mode I or Mode II loading. Fracture mode is a
result of geometry, material, and loading. Intersecting, touching, overlapping,
curved, boundary-terminating, or otherwise unsupported cracks must be rejected
explicitly by a consumer rather than silently simplified.

A stress-intensity result belongs to one stable tip and retains every evaluated
integration radius, the local coordinate system, units, extraction method, and
path variation. Every tip frame is right-handed: `x1` is its outward extension
direction and `x2` is the counterclockwise normal. A scalar `K_I` or `K_II`
without this evidence is not the full AgentFEM result contract.

The core analytical oracle and interaction-integral reducer are deliberately
solver-neutral. FEM, XFEM, or neural fields supply quadrature samples; the core
validates shapes and finiteness, applies the same LEFM normalization, preserves
all rings, and compares the result with an independent reference. The initial
integral scope is a straight traction-free crack in homogeneous isotropic
linear elasticity without body force or eigenstrain. A consumer must reject or
explicitly extend that scope when additional terms are physically required.

The DOLFINx adapter samples owned cells, rotates tensor fields into the same
right-handed tip frame, and performs one global scalar reduction. A public P2
split-mesh center-crack benchmark verifies the full chain from `Study` and
`Model` through the finite-element solution to extracted (K_I), (K_{II}),
(J), path variation, and reference error. Its mesh is a verification fixture,
not a substitute for general crack insertion or imported crack meshes.

## Neural Operator

A learned function-to-function map. Its contract must specify field units and
components, mesh/grid/graph/sensor representation, geometry and boundary
encoding, projection to and from FEM spaces, and field/physics validation. An
architecture name such as FNO or DeepONet does not supply this scientific
contract by itself.

## Neural Field Solver

A method that represents the unknown field of one physical problem with a
neural function and solves that problem by optimizing residual, variational,
energy, data, or constraint objectives. Strong-form PINNs, VPINNs, Deep Ritz,
DEM, and XDEM belong to this family. Unlike a surrogate or neural operator, a
neural-field solver normally performs a new optimization for each physical
problem or load history.

`learning.NeuralFieldSpec` declares fields, objective terms, physical
conditions, neural representations and enrichments, sampling, inferred
parameters, and verification obligations without selecting PyTorch, DeepXDE,
PhysicsNeMo, XDEM, or another provider.
A user-owned callable may execute that contract directly through
`model.step(target=spec, executor=...)`; it receives one immutable
`NeuralFieldExecutionRequest` and must return `SimulationResult`. An installed
provider remains appropriate for reusable lowering, dependency checks,
standard artifacts, and benchmarked SolutionProcedures. Neither route makes a
training framework part of the AgentFEM core.

## Integration Plan and Evidence

An `IntegrationPlan` distinguishes points used by optimization from an
explicitly independent validation rule and optional refinement rules. A
provider owns point generation and tensor execution; AgentFEM owns their
scientific identity and evidence.

`IntegrationEvidence` compares the optimized-point integral, held-out
re-integration, refinement sequence, and an optional independently defined
physics-balance residual. A decreasing optimizer loss is therefore not enough
to establish an accepted neural energy solution. A large training/validation
gap is retained as possible quadrature exploitation rather than hidden by a
single final loss.

## Physics-Informed Model

A learning workflow with explicit strong, weak, or discrete physics residuals
and boundary, initial, interface, or observation conditions. Arbitrary UFL
forms are not presumed to convert automatically into valid PINN residuals.

## Reliability Event

A coarse, schema-checked product-health observation produced outside the
scientific solve lifecycle. It may describe the AgentFEM/runtime version,
command outcome, duration bucket, AFM failure code, execution stage, exception
class, and a message-free fingerprint. It must not contain a Model, mesh,
material parameter, source code, name, path, exception message, traceback, or
simulation result. Reliability evidence cannot promote scientific trust.

## Support Bundle

A local, sanitized and integrity-sealed diagnostic task for a human or AI
agent. It contains structural failure and runtime evidence but no scientific
model or result. Creating a bundle is local; transmitting it is a separate
user-authorized action.

## Accepted response observations

An accepted observation is a detached view of an already committed station,
not another state owner or a new physics evaluation. Named material variables
retain their registered schema and cell identity. Contact resultants retain
their force sign, moment reference, integration measure and declared coverage;
equal-and-opposite total forces alone do not prove moment or energy closure.
Adaptive subincrements may update the physical work ledger, but user history
callbacks observe only successfully accepted macro stations.

Imported mesh input-node identity is distinct from source-file node labels,
coordinates and finite-element DOF numbering. Coincident interface nodes may
have independent identities; matching coordinates would incorrectly tie them.

## Incremental UFL adoption

`operators.from_ufl(form, name=...)` retains an integrated UFL form unchanged
while giving it an AgentFEM name and role. It does not infer the physics or
rewrite a solver. Arity distinguishes scalar, vector, and matrix forms; a
nonlinear residual must be identified explicitly with `role="residual"`.

A standalone mixed component retains its finite-element meaning, but need not
retain the parent coefficient numbering. `spaces.independent_subspace` creates
an independent space; field interpolation is the transfer contract.

## Native material transport is not a constitutive formulation

Project execution is operational orchestration around an already constructed
Step, not another Procedure. It owns delivery status and journal/artifact
publication; the Step remains the state, integration and checkpoint authority.
A native source build owns immutable input snapshots, compiler identity and
cached binaries. It does not infer an ABI, a material law or its scientific
compatibility. Keep material-specific state mapping and domain limits external.

A compiled user-subroutine bridge owns ABI validation, batch array transport
and build identity, not objective kinematics, history acceptance, stable
stepping or numerical verification. The restricted legacy VUMAT bridge returns
uncommitted corotational stress/state and optional energy per mass. Conversion
to spatial stress and reference-volume work belongs to a verified adapter;
Procedure and State ownership remain unchanged. Missing energy or tangent is
unavailable, not a manufactured zero.
