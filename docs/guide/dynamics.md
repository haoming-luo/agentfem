---
title: "Structural dynamics, modal analysis and wave simulation"
description: "Explore modal, Newmark, generalized-alpha, explicit and harmonic finite-element procedures, with consistent materials, loads and result histories."
---

# Dynamics and waves

AgentFEM separates the physical study from the solution procedure. Structural
dynamics can use an implicit Standard-like route or an explicit
central-difference route without changing the meaning of materials, regions,
loads, fields, and results.

## Current routes

| Procedure | Character | Typical use |
| --- | --- | --- |
| Modal analysis | Generalized Hermitian eigensolve | Natural frequencies and mass-normalized mode shapes |
| Newmark | Implicit | Structural response with controllable numerical parameters |
| Generalized-alpha | Implicit | Dynamics with high-frequency numerical dissipation |
| Central difference | Explicit | Wave propagation and short transient events |
| Direct harmonic | Real-block complex | Steady-state response of linear solids and generalized-Maxwell materials |

## At release

For linear implicit dynamics, `model.step` uses the field's initial
displacement. Without an explicit dynamics state it computes acceleration
from `M a(0) = F(0) − C v(0) − K u(0)` on the free degrees of freedom.
A force present at release and one ramped up over the first step give
different velocities. A free release needs no dummy zero load.

Define the load at time zero as well as subsequent evaluation times.
For a supplied dynamics state, set displacement, velocity **and**
acceleration. The step keeps this acceleration. Fixed supports require
compatible displacement, zero velocity and zero acceleration. Resuming
an accepted increment keeps the saved motion.

## End at a physical time

For a linear solid with a supported lumped mass, use
`model.step(target=u, mass=mass, dt="auto", duration=50e-6)`.
This uses equal increments and rounds their count **up** to stay within
the selected stability bound. Inspect `step.steps`, `step.dt` and
`step.stability`. Use either `duration` or `steps`, never both.
The same time grid is available for a [flat explicit shell](../reference/plastic_shell_development.md#explicit-shell-dynamics)
with Hill48 or logarithmic J2. With a numeric step size, an expert
residual or a finite-strain solid, specify the increment count. An initial
stability estimate is not a time-refinement check.

## Heterogeneous explicit solids

Both small-strain and Total-Lagrangian hyperelastic central difference lower a
complete material partition. Register every material on one region partition
and omit `material=` from the Step so mass, internal force, bulk energy, and
the conservative wave-speed screen consume every region:

```python
regions = mesh.partition_cells(
    domain,
    matrix=~inclusion_selector,
    inclusion=inclusion_selector,
)
model.material(matrix_material, region=regions.matrix)
model.material(inclusion_material, region=regions.inclusion)

model.body_force(force_a, measure=regions.matrix.measure)
model.body_force(force_b, measure=regions.inclusion.measure)
result = model.step(target=u, dt=dt, steps=steps).solve_result()
```

The regions must form one complete, nonoverlapping cell partition. Selecting a
single `material=` from a multi-material model is rejected because it would
leave the other cells without mass and internal force. Small-strain and
finite-strain constitutive laws also cannot be mixed inside one automatic
residual; an expert residual and mass must state the intended linearization
explicitly. Cohesive forces remain an additional interface contribution and
use the same global partitioned mass for stability screening and energy
accounting.

## Rigid contact in finite-strain Explicit

A `RigidContactPair` may be registered as a Model boundary asset. The ordinary
finite-strain Explicit provider then builds its boundary trace, adds its
penalty stiffness to the whole-system stability estimate, and carries its
accepted State and evidence through the same progress, checkpoint, and result
lifecycle:

```python
tool = boundary_models.rigid_body(
    boundary_models.rigid_plane(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)),
    motion_schedule=tool_motion,
)
model.add_boundary_model(
    boundary_models.rigid_contact_pair(
        slave_boundary,
        tool,
        penalty=normal_penalty,
        friction_coefficient=friction_coefficient,
        tangential_penalty=tangential_penalty,
        name="tool_sheet_contact",
    )
)

result = model.step(target=u, steps=steps, dt="auto").solve_result()
```

Pass `contact_pairs=(pair_a, pair_b)` when the pairs should be explicit rather
than discovered from the Model. Pair names and scientific identities must be
unique. `contact_projection_options` is an optional mapping keyed by pair name;
unknown names fail before the solve.

For staged protocols, first solve and accept the normal preload, then build
the moving/frictional Explicit step and call `initialize_from_preload(...)`.
The destination Procedure seeds its contact projection, friction reference,
and prescribed-tool work station at that accepted configuration before it
checks free-force equilibrium. The transfer is atomic: a failed projection or
equilibrium check restores both the second-order fields and residual-owned
State. Use `mode="release"` only when the reported imbalance is the intended
impact/release event, not to bypass an unbalanced preload.

This public lowering is intentionally bounded to reviewed 3D tetrahedral CG1
and hexahedral Q1/Q2 slave traces with rigid analytical or triangulated
surfaces. It supports multiple rigid pairs, prescribed rigid motion, finite
sliding over reviewed triangle search, and optional penalty-Coulomb friction.
Standard P2 tetrahedral interpolation can be traced, including curved
coordinate geometry, but is rejected by the Explicit mass gate because its
row-sum lumping is non-positive. This route does not imply
deformable-to-deformable contact, self-contact, a consistent implicit tangent,
or arbitrary high-order Explicit elements. For a flat plastic blank use
the separate [explicit shell step](../reference/plastic_shell_development.md#explicit-shell-dynamics).

Higher-order tetrahedral Explicit support therefore requires a dedicated
positive mass-lumped element, not a tolerance around the standard P2 row sum.
Geevers, Mulder, and van der Vegt construct and verify enriched degree-2 and
higher tetrahedra for this purpose in
[SIAM J. Sci. Comput. 40 (2018)](https://doi.org/10.1137/18M1175549).

## Modal analysis

Modal analysis uses the same material, region, field, and constraint language
as a static solid. Strongly constrained degrees of freedom are removed from
the assembled matrices before SLEPc solves

\[
\mathbf K\boldsymbol\phi_j
=\omega_j^2\mathbf M\boldsymbol\phi_j.
\]

```python
study = studies.modal_solid(dimension=2, assumption="plane_stress")
model = models.create(study=study, mesh=domain)
u = model.field(fields.displacement(domain, degree=2))
model.material(steel)
model.clamp(u, on=fixed_end)

result = model.step(target=u, modes=6).solve_result()
frequencies = result.quantity("frequencies")
mode_1 = result.field("Mode_1")
```

This modal route is deliberately linearized about a stationary reference
configuration. Its supports must be homogeneous, time independent, strong
Dirichlet constraints. A nonzero support displacement, a prescribed history,
or remote motion is rejected before eigensolver assembly; it is not silently
reinterpreted as a fixed degree of freedom. Such problems require a separately
verified prestressed or base-state modal formulation.

The result retains eigenvalues, angular frequencies, frequencies, relative
eigenpair residuals, mass-orthogonality and stiffness-diagonalization errors,
eigenvalue clusters, and each mass-normalized live mode field. For an isolated
mode, AgentFEM resolves the arbitrary sign by making the largest global
component positive. Vectors spanning a repeated or numerically clustered
eigenvalue are not individually unique: solvers may return any rotated basis
of the same eigenspace. AgentFEM therefore compares that cluster through
canonical correlations, principal angles, and projection distance of the
whole invariant subspace. It also records when a requested mode count cuts a
cluster, so downstream comparison does not assign physical identity to an
incomplete basis. A mass-normalized mode shape has no physical displacement
amplitude until it is multiplied by a modal coordinate. `slepc4py` is an
optional execution dependency because a dense array eigensolver is not a
scalable replacement for distributed finite-element modal analysis.
Finite accepted eigenpair residuals are part of the solve-convergence gate.
Cluster completeness has a different meaning: it governs whether a selected
mode may be compared individually. A converged request that cuts a repeated
cluster must instead be enlarged or compared through its invariant subspace.
The finite-element provider checks the assembled free-DOF stiffness and mass
operators for symmetry before declaring the generalized Hermitian problem to
SLEPc. This also applies to a complete user-supplied `K/M` pair. An
unsymmetric operator is rejected rather than silently interpreted as
Hermitian.
When `target_frequency` is supplied, AgentFEM returns the requested modes
nearest that frequency and orders the selected set by increasing frequency.
The compact result writer preserves the field name (for example `Mode_1`) and
labels it as a mode shape rather than silently advertising it as displacement
`U`.
Every published modal result also binds a partition-neutral executable identity
of the mesh topology, lossless physical coordinates, active coordinate basis,
solution element, live stiffness and mass coefficients, and exact constrained-
DOF set. Missing identity or geometry/operator/constraint drift after the solve
fails closed. Identity schema changes are explicit; an older checkpoint is not
silently reinterpreted under a newer geometry or element contract.
Under MPI, rank-local identity, boundary-reduction and backend candidate errors
are exchanged before the next collective operation. Every rank therefore
reports the same failed stage instead of leaving healthy ranks waiting inside
PETSc or MPI. Result publication also compares the complete
`SimulationResult` record on every rank before retaining rank zero's canonical
manifest.
The accepted modal request is frozen with that identity. Changing the requested
mode count, target frequency, tolerances, study, or procedure after the solve
cannot publish the previous eigenpairs under a new scientific description.

## Frequency and decay post-processing

`agentfem.dynamics` provides solver-independent processing for uniformly
sampled histories:

```python
spectrum = dynamics.spectrum(time, displacement_history)
frf = dynamics.frequency_response(time, applied_force, displacement_history)
damping = dynamics.damping_from_free_decay(displacement_history)
```

The FFT reports a one-sided, amplitude-corrected spectrum. FRF bins without a
meaningful input signal are marked invalid instead of generating hidden large
ratios. Free-decay processing reports logarithmic decrement, damping ratio,
and quality factor. These operations consume arrays and return structured
objects that can be converted to `SimulationResult`; they do not require a
particular beam or excitation.

## Linear viscoelastic spectra

The first viscoelastic foundation is a generalized-Maxwell spectrum with a
standard-linear-solid convenience factory:

```python
material = constitutive.GeneralizedMaxwell.from_prony(
    instantaneous_modulus=3.0e9,
    ratios=(0.20, 0.15, 0.10),
    relaxation_times=(1.0e-3, 1.0, 1.0e3),
    shift=constitutive.WLFShift(
        reference_temperature=293.15,
        c1=17.44,
        c2=51.6,
    ),
)

E_relax = material.relaxation_modulus(time)
E_storage = material.storage_modulus(2.0 * np.pi * frequency)
E_loss = material.loss_modulus(2.0 * np.pi * frequency)
tan_delta = material.loss_factor(2.0 * np.pi * frequency)
```

The same object owns an exact generalized-Maxwell branch update for a linear
strain increment and a commit/restore state. A complete material history can
use the common Procedure/State/Result lifecycle:

```python
step = material.history(time, strain, temperature=temperature)
result = step.solve_result()

stress = result.histories["stress"]
energy_error = result.histories["energy_balance_error"]
restart_state = step.last_response.final_state
```

For a stress-relaxation test, initialize the physical history explicitly:

```python
initial = material.initial_state(strain[0], condition="instantaneous")
result = material.history(time, strain, initial_state=initial).solve_result()
```

`condition="equilibrated"` instead means the declared initial strain has been
held until every Maxwell branch has relaxed. This prevents a nonzero initial
strain from silently acquiring an unspecified past.

The result includes accepted stress and branch-overstress histories, the exact
algorithmic modulus, recoverable energy, independently integrated mechanical
work, nonnegative viscous dissipation, and their balance error. A restarted
history begins from the copied accepted `MaxwellState`; an incompatible first
strain or branch layout fails before advancement.

The scalar object above remains a material-point procedure. For a global 3D
solid, use the isotropic tensor material through the same public workflow:

```python
material = model.material(
    constitutive.IsotropicGeneralizedMaxwell.from_prony(
        instantaneous_young_modulus=1.0e6,
        instantaneous_poisson_ratio=0.30,
        shear_relaxation_ratios=(0.25, 0.15),
        bulk_relaxation_ratios=(0.25, 0.15),
        relaxation_times=(0.2, 2.0),
    )
)

step = model.step(
    target=u,
    material=material,
    duration=5.0,
    incrementation=steps.automatic(
        initial=0.1,
        minimum=1.0e-4,
        maximum=0.25,
    ),
    time_error_tolerance=1.0e-3,
    checkpoint=checkpointing.every(
        10,
        directory="outputs/viscoelastic/checkpoints",
        keep_last=2,
    ),
    amplitude=amplitudes.tabular(
        (0.0, 0.5, 5.0),
        (0.0, 1.0, 1.0),
    ),
)
result = step.solve_result(output="outputs/viscoelastic/fields.xdmf")
```

This route compares each proposed full time increment with two half increments.
The larger of the relative endpoint displacement and stress differences is the
recorded `time_error_estimate`. An excessive estimate or failed equilibrium
causes one atomic rollback of displacement and every Maxwell state variable,
followed by the declared cutback. Only the two-half-step solution is committed;
accepted and rejected attempts remain in the result evidence.

Use `steps=...` for a prescribed uniform time grid. Loading events and widely
separated relaxation times can instead be resolved explicitly without thousands
of empty increments:

```python
step = model.step(
    target=u,
    material=material,
    duration=50.0,
    time_points=(0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 50.0),
    amplitude=load_then_hold,
)
```

Adaptive `incrementation=steps.automatic(...)` is mutually exclusive with a
prescribed `steps`/`time_points` path. The prescribed routes are useful when
output must land on an experiment clock; the automatic route resolves the path
from a tolerance and records its decisions. A checkpoint preserves the accepted
adaptive path and next proposed increment so a resumed run does not silently
choose a different continuation. With `portable=True`, nodal displacement and
every committed Maxwell branch are stored by physical mesh identity and can be
resumed with a different MPI partition or rank count.

The common `checkpointing.every(...)` policy publishes only accepted physical-
time boundaries. Under MPI the viscoelastic Step automatically writes the
portable nodal and quadrature representation, even when the policy does not ask
the user to choose a storage backend. `keep_last` removes complete older
generations rather than leaving detached state payloads. A checkpoint write or
retention failure restores displacement, committed Maxwell state, time,
histories and result records to the preceding accepted boundary.

This first global provider solves small-strain quasi-static equilibrium on a
prescribed or automatically resolved physical-time path. Each accepted increment
commits the exact generalized-Maxwell quadrature state. Results expose `S`, `E`, `SENER`,
`VDENER`, `MISES`, their cell-recovered visualization fields, `RF`, and the
work--stored-energy--dissipation ledger. A WLF or Arrhenius material consumes
an explicitly supplied temperature scalar or field. Portable checkpoints reject
a changed material, amplitude, temperature, time grid, physical quadrature
identity or nodal field identity before restart. Response fields are rebuilt
from the accepted branch state without advancing relaxation time.

## Direct harmonic response

Direct harmonic response is owned by the solution procedure, not by a
particular material. The provider-neutral route consumes explicit, inspectable
`K`, `F`, and optional `M`, `C`, and `K_loss` operators. A constitutive model
may supply an operator, but it does not change the procedure's ownership or
verification contract.

Both the material-owned and provider-neutral routes accept only stationary,
homogeneous strong Dirichlet supports. Nonzero values, prescribed histories,
remote displacement, MPC and weak constraints are rejected before backend
preparation. Harmonic excitation belongs in `F` and `load_phase`; a moving
support requires a separately verified provider.

### Generalized-Maxwell material coupling

The same generalized-Maxwell material can be used directly in the frequency
domain. The public workflow remains an engineering model and one `model.step`:

```python
model = models.create(
    study=studies.harmonic_solid(dimension=3),
    mesh=domain,
)
u = model.field(fields.displacement(domain))
model.material(material)
model.fix(u, on=fixed_end)
model.traction((1000.0, 0.0, 0.0), on=loaded_end)

result = model.step(
    target=u,
    frequency=25.0,   # Hz
    density=1000.0,   # include inertia; omit for quasi-static harmonic response
).solve_result(output="outputs/harmonic/fields.xdmf")
```

For the declared \(\exp(+\mathrm{i}\omega t)\) convention, the constitutive
object evaluates independent complex bulk and shear moduli. AgentFEM lowers
the complex equilibrium equation exactly to a real two-by-two block system,

\[
\begin{bmatrix}
\mathbf K'-\omega^2\mathbf M & -\mathbf K''\\
\mathbf K'' & \mathbf K'-\omega^2\mathbf M
\end{bmatrix}
\begin{bmatrix}\mathbf u'\\\mathbf u''\end{bmatrix}
=
\begin{bmatrix}\mathbf f'\\\mathbf f''\end{bmatrix}.
\]

It therefore works with the normal real-valued DOLFINx/PETSc distribution;
no complex PETSc installation is hidden from the user. The result exposes
`U_REAL`, `U_IMAG`, component-wise `U_AMPLITUDE` and `U_PHASE`, the frequency,
solver evidence, cycle-mean stored energy, dissipated energy per cycle, and
mean dissipated power. A declared frequency array uses the same prepared
operator and returns synchronous response and solver-evidence histories for
each requested sample. The material-owned route presently accepts one
three-dimensional isotropic material, uniform temperature, homogeneous strong
constraints, and one common load phase. Multiple material regions, MPC/weak
constraints, and per-load phases remain promotion gates rather than being
silently approximated.

Single-frequency and sweep results bind the executable mesh, live
`K/M/C/K_loss/F` coefficients and exact constrained-DOF set. The material-loss
operator is undefined at zero frequency in this formulation, so every selected
sweep point is checked independently of the user's execution order.

### Provider-neutral operator sweeps

For a long sweep, named scalar responses, progress and checkpointing use the
same result lifecycle as transient procedures:

```python
import numpy as np

from agentfem import checkpointing, results

tip = results.harmonic_average_response(
    "tip_uy",
    lambda point: (point.solution_real[1], point.solution_imaginary[1]),
    on=loaded_end,
    unit="m",
)
sweep = model.step(
    target=u,
    K=K,
    M=M,
    C=C,
    F=F,
    frequencies=np.linspace(40.0, 45.0, 50),
    responses=(tip,),
    checkpoint=checkpointing.every(
        10,
        directory="outputs/checkpoints",
        keep_last=2,
    ),
    status_file="outputs/harmonic.status",
)
result = sweep.solve_result()
```

`harmonic_average_response` and `harmonic_probe_response` deliberately split
rank-local finite-element evaluation from framework-owned MPI reduction. A
plain `harmonic_response` remains convenient for serial work; under MPI it
requires an explicit rank-local `reduction=` contract and its callback must not
perform MPI collectives. This prevents one rank from failing before a hidden
callback collective while its peers wait indefinitely.

This generic sweep is **operator-invariant**: one real spatial `K/M/C/K_loss/F`
system is prepared for the complete frequency axis. Frequency changes only
the declared scalar coefficients, and the single real spatial force operator
is multiplied by one global complex phase. Arbitrary complex spatial load
patterns and frequency-dependent operator families require a different
provider and are not accepted by this route.

`U_AMPLITUDE` and `U_PHASE` are polar values of each scalar displacement
coefficient, component by component. They are not a vector magnitude and one
shared vector phase. The sweep quantity
`maximum_displacement_vector_amplitude` is the largest physical-cycle maximum
of a discrete vector-valued displacement coefficient (a node for the current
Lagrange fields), over all owned coefficients and MPI ranks. It is a discrete
coefficient statistic, not a supremum of the continuous finite-element field
inside the domain.

The checkpoint is an atomic scalar evidence ledger: it stores the canonical
frequency axis, completed points, response phasors, residuals, energy evidence,
solver records and a scientific-input fingerprint. It deliberately does not
store one full displacement field per frequency. Consequently it is portable
across MPI partitions and rank counts under the same frozen sweep request. The
frequency axis, response definitions, execution order, study, procedure, solver,
load phase and declared scientific assets are frozen before the first accepted
point; changing any of them requires a new sweep. The live FEM field is
explicitly identified as belonging only to the last frequency solved in the
current process. By default the terminal prints the first and last point,
about twenty intermediate milestones, and a wall-clock heartbeat; it does not
accumulate or print every point in a very large sweep.

A published point result copies its real, imaginary, amplitude and phase fields;
point and sweep results also retain a canonical snapshot of the scientific
inputs used for publication. Reusing the Step at another frequency or changing
a live load coefficient therefore cannot rewrite an earlier Result. Under MPI,
constraint lowering, homogeneity checks, identity drift and scientific-input
publication fail together before a peer can enter a mismatched collective.
Equivalent input records and complete result manifests retain rank zero's
canonical representation on every rank.
The prepared harmonic allocation has an explicit collective lifetime: call
`step.close()` on every participating rank (or use the Step as a context
manager). Repeated close is idempotent when every rank has reached the same
lifecycle state; rank-divergent close is rejected before PETSc teardown.

### External forced-vibration comparison

The automated
[NAFEMS R0016 Test 5H](https://www.nafems.org/publications/resource_center/r0016/)
comparison exercises the generic direct-frequency-domain `K/M/C/F` route. It
uses the public 10 m by 2 m by 2 m beam, solid-model supports, 0.5 MPa top-face
pressure amplitude, Rayleigh coefficients, and 50 frequencies from 40 to
45 Hz. The published reference peak is 42.65 Hz, with 13.45 mm midspan
vertical-displacement amplitude and 241.9 MPa longitudinal extreme-fibre
stress amplitude. The public problem statement and reference results are also
available in the
[Abaqus Test 5H documentation](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-forcedvibrationtest5h.htm).

AgentFEM's automated configuration is intentionally named: a 5 by 2 by 1 mesh
of complete quadratic hexahedra and continuous-P1 global L2 stress recovery
for the external scalar comparison. It is not element-identical to the public
Abaqus rows, and the recovered comparison stress is not relabelled as a raw
integration-point extreme. The 1% frequency, 2% displacement, and 3% stress
limits are AgentFEM release gates; NAFEMS does not publish those tolerances.
This first result is therefore an external single-mesh numerical comparison,
not mesh-convergence evidence or experimental validation. The retained
frequency axis, peak indices, unsmoothed cell-side stress trace, algebraic
residual, cycle-energy balance, load measure, source identities, and phasor
convention keep that boundary inspectable.

## Generalized-Maxwell validation and fitting

This is a bounded global FEM foundation, not a claim of nonlinear finite-strain
viscoelasticity, physical aging or prestressed small-on-large response.
The independent three-dimensional
[Abaqus viscoelastic-rod benchmark](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-viscorod.htm)
checks prescribed traction, near-incompressible lateral contraction and the
published 0.001 s and 50 s creep response.
WLF and Arrhenius shifts reject singular, non-finite, or non-positive shift
factors instead of allowing an invalid temperature range into a state update.

For reviewed relaxation data and user-declared relaxation times,
`constitutive.fit_relaxation_prony(...)` provides a deterministic positive
reference fit. Automatic spectrum selection, multi-experiment uncertainty,
and constitutive-model recommendation belong to the future identification
layer rather than to the finite-element material itself.

## Constraint compatibility

The solution procedure and the constraint enforcement are checked together
before assembly. Projection periodicity is a serial, non-strict nodal
projection supported by central difference. Newmark and generalized-alpha do
not silently reinterpret it as a Dirichlet condition: model validation emits
`AFM-CONSTRAINT-PROCEDURE-001` and directs the user to an exact affine/MPC
backend. A serial-only constraint requested under MPI similarly emits
`AFM-CONSTRAINT-PARALLEL-001` before the solver starts.

`constraint.summary()` exposes the same capability contract to humans, agents,
and future GUIs. `PeriodicProjectionConstraint.diagnostics(field)` adds the
pair count, coordinate pairing error, unmatched count, and live field
mismatch. Exact rectangular matching-face construction is shared through
`constraints.rectangular_periodic_mpc`. Linear consumers use
`solvers.prepare_mpc_linear_problem`, which shares solver policy, convergence
evidence, repeated-solve state transfer, and MPI behavior across procedures.
Strong boundary conditions must be supplied when the MPC is constructed; a
late Dirichlet condition that overlaps an owned slave is rejected before
assembly. Nonlinear consumers still select an MPC-aware provider explicitly
because ordinary DOLFINx and `dolfinx_mpc` assembly are not interchangeable.

## Engineering questions to make explicit

- mass representation and density;
- damping model and whether it is physical or numerical;
- stable time increment for explicit analysis;
- source amplitude and time support;
- absorbing, periodic, or reflective boundary behavior;
- field sampling cadence versus integration cadence;
- kinetic, strain, external-work, and balance histories.
- mode residuals, modal truncation, frequency resolution, windowing, and FRF
  input observability;
- instantaneous versus equilibrium modulus and the temperature-shift
  convention for viscoelastic spectra.

## Go deeper

- [Scientific operator contracts](../operator_contracts.md)
- [Stable steps and output](../step_and_output_architecture.md)
- [Wave packet with an inclusion](../examples/wave_packet_inclusion.md)
- [Generalized-Maxwell material contract](../reference/scientific_function_reference.md#generalized-maxwell-linear-viscoelastic-material)
