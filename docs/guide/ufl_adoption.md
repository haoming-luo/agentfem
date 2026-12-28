---
title: "Reuse FEniCSx and UFL formulations in AgentFEM"
description: "Adopt an existing FEniCSx formulation incrementally while preserving its physics and adding AgentFEM projects, output and verification."
---

# Reuse working FEniCSx formulations in AgentFEM

A working Python/UFL solver is a reusable numerical asset. Adopt it incrementally:
keep the same mesh, elements, boundary conditions, time scheme and solver first.
Do not replace a successful numerical method merely to use a named operator.

## Find an installed recipe

Run `agentfem capabilities --task "mixed fields" --json` or
`agentfem capabilities --task "nonlinear transient" --json`. The snippet
identifies the forms to supply. Inspect a parameter with
`agentfem capabilities --api problems.nonlinear_first_order_transient_run --json`.

For a stationary coupled scalar system, list the Lagrange degrees in field
order. Use the same order when splitting trial and test functions and setting
component boundaries. The linear solve returns named, independent snapshots.
Use the original fields for errors; display interpolation is not a reference.
This route does not infer a stable velocity–pressure pair or fix a nullspace.

For nonlinear coupling, request `agentfem capabilities --task mixed-transient`.
Split the live `w.value` for the equations, but pass the **bundle** as
`problems.nonlinear(R, w)` or `current=w` so the solver retains the field names.
Use `step.solve_result(output="exchange.xdmf")` for a serial time series
on compatible nodal spaces. Check each field separately: an exchange term
with the wrong sign can still conserve the sum. Keep component order fixed
on restart and use `time.input_update(..., identity=...)` for time-dependent
inputs. A matching layout does not prove that two weak forms are identical.
The nonlinear implicit Euler driver now records `nonlinear=True`. Finish
older runs whose checkpoints recorded a linear procedure with their original
installation. Do not edit the checkpoint to bypass the identity check.

For implicit Euler, set the initial condition before copying the previous
field. Include the storage term **once** in the residual, with the same time
step passed to the driver. A load callback sets coefficients at an absolute
time, including the last accepted time after a failed attempt. Do not advance
history in that callback.

For a known solution, compare each field separately with `results.l2_norm`.
When halving the mesh spacing or time step, the measured order is
`log2(error_coarse / error_fine)`. The three-level estimate from
`convergence_study` instead uses differences between successive observations.
Use `VerificationClaim.compare` and `result.verify("release", claims=[claim]).require()`
to enforce the tolerance. A solver can converge to the wrong model.

## Adopt a weak form

```python
from agentfem import operators

# a_ufl and L_ufl are the existing integrated UFL forms.
A = operators.from_ufl(a_ufl, name="A", family="my_physics")
F = operators.from_ufl(L_ufl, name="F", family="my_physics")
# A.expression is the original a_ufl object, not an approximation.
```

An integrated form with two arguments is a matrix; with one argument it is a
vector by default. For nonlinear equations explicitly declare a residual:

```python
R = operators.from_ufl(residual_ufl, name="R", role="residual")
Kt = operators.linearize(R, solution_function)
```

With essential boundary conditions in `bcs`, choose the corresponding problem:

```python
from agentfem import problems

linear = problems.linear_system(A, F, solution=solution_function, bcs=bcs)
nonlinear = problems.nonlinear(R, solution_function, jacobian=Kt, bcs=bcs)
# Call solve_result() on the selected problem. Omit jacobian for automatic differentiation.
```

The [manufactured examples](https://github.com/haoming-luo/agentfem/blob/main/examples/custom_weak_forms.py)
check both routes against an exact field on three meshes. They require a
JIT-enabled runtime. On a precompiled runtime, missing integral kernels are
reported, never compiled on demand.

The original DOLFINx solve can consume `R.expression` and `Kt.expression`.
This preserves the ordinary Python workflow and supports custom physics before
it has a named AgentFEM factory. It does not automatically translate arbitrary
Python programs, select a physical model or infer missing boundary conditions.

## Replace reusable terms

For a backward-Euler scalar diffusion step:

```python
M = operators.mass_operator(u, v, measure=dx)
K = operators.diffusion_operator(u, v, conductivity=kappa, measure=dx)
H = operators.from_ufl(previous * v * dx, name="history")
Q = operators.source_vector(source, v, measure=dx)
a = (M / dt + K).expression
L = (H / dt + Q).expression
```

Compose the named operators before lowering to UFL. A UFL integrand supports
ordinary division, but an integrated UFL Form does not support `form / dt`;
use `(1 / dt) * form` for raw forms. Do not globally monkey-patch UFL to change
this contract. Do not pass `current - previous` to `ufl.action` as if that sum
were a finite-element coefficient; build the residual from its integrand.

For a lagged Burgers term, preserve the original lagging/time choice and use
`operators.burgers_convection_operator(previous, previous, v, measure=dx)`.
For a nonlinear Burgers residual use the current unknown in the original
formulation. These are distinct numerical schemes, not interchangeable aliases.

### Reuse coupled mechanics and material state

For a saturated solid, choose a small-strain solid Study (plane strain,
axisymmetric or 3D) and a displacement/pressure pair. Supply **changes**
from uniform equilibrium. Positive pore pressure reduces total tensile stress.
For example, given the domain, Study, displacement constraints, drained
pressure boundary and mechanical load:

```python
pair = fields.mixed_unknown(domain, degrees={"U": 2, "P": 1}, vectors=("U",))
medium = operators.Biot(pair, study=study, young=E, poisson=nu,
                        biot_modulus=M, coefficient=alpha)
K, F = medium.consolidation(dt=dt, mobility=permeability / viscosity,
                            theta=1., loads=load)
problem = problems.linear_system(K, F, unknown=pair, constraints=bcs)
for _ in range(count):
    with medium.increment():
        result = problem.solve_result()
```

Build the constraints on this pair. Rebuild K and F when changing dt.
The drained path is isothermal and elastic with zero natural flux.
For sealed loading use a separate medium and its `undrained` residual,
optionally with a prescribed temperature change and
`constitutive.IsochoricDruckerPrager` (no dilation, hardening or apex).
Use ordinary nonlinear equilibrium; raise on a rejected solve inside
the increment. The context restores the primary fields on failure;
the caller controls prescribed inputs. These are serial PETSc forms.
`results.extrapolate_element_nodes(..., degree=2)` supports a 3 by 3
Gauss grid on quadrilaterals. Average nodes only within continuous regions.

For a serial physical-time small-strain user material, keep `model.step`
with `duration`, `time_unit` and optional `material_points`. Axisymmetry
uses a full 3D law in the (r, theta, z) basis with full-revolution loads
and reactions. Use only laws preserving meridional symmetry. A planar
provider declares the matching kinematics and tangent. For reflection
symmetry, `constitutive.SmallStrainPlaneStress` wraps a 3D update with
a declared `PlaneStressReduction` policy. Read `EPS_NORMAL` for the
condensed strain; E is the kinematic strain. The explicit embedded
normal option requires a constrained 3D mesh, not shell kinematics.
Use `elements.quad8_displacement_element()` for a vector serendipity
field on quadrilateral geometry.

`constitutive.FixedPlaneTension` is local tensile softening along a
given unit normal. Its failure strain is mesh dependent. It excludes
closure, propagation and post-rupture mechanics.
`constitutive.PressureScaledVoceJ2` uses shear-normalized initial and
saturation strengths and initial hardening slope, with optional
pressure-dependent modulus scaling. It has no thermal or rate terms.

### Reduced dynamics and verification

Use `dynamics.generalized_response` for independent inertias and optional
diagonal springs, with fixed contact directions from `dynamics.UnilateralStop`.
Supply a force callable in absolute time. A sequence of segment lengths
in `steps` retains velocity, friction and permanent set across segments.
Choose the explicit increment for the contacting system, not just the
free frequencies. This is not a geometric contact search or disk restart.
For a linear structure, `dynamics.project_modal_load` selects a band in
Hz and projects an assembled spatial load onto mass-normalized modes.
Use `boundary_models.TabulatedRotationalHinge` for one monotone support
envelope; unloading needs a cyclic law.

For automated runs use `agentfem run --require-verified --json`.
Use `--require-claim temperature --require-claim flux` when both observations
are required. Each name must match one scientific claim. This implies
`--require-verified`: a paused or failed result, missing run identity, duplicate
claim names or an incomplete or modified seal cannot pass. Use a fresh run
ID and output directory for each attempt; strict runs reject existing results
before executing the case (`AFM-RUN-REUSED`). A missing heat
load may leave the temperature inside tolerance; check the signed heat flow
independently. For a published strict error limit, use
`VerificationClaim.compare(..., strict=True)`; the default includes equality.
A completed calculation with a failed or absent scientific assessment
returns 3 and reports `verification_gate.code = AFM-RUN-UNVERIFIED`.
The saved execution status remains separate. Compare the accepted
trajectory or activation of a named state as well as the final value:
different loading paths can end at the same stress.

## Mesh input

```python
from agentfem import mesh

domain = mesh.from_arrays(
    cells=connectivity,
    coordinates=coordinates,
    coordinate_element=coordinate_element,
    comm=comm,
)
```

Explicit topology/geometry keywords avoid the positional order trap across
DOLFINx versions. Preserve the original cell ordering, coordinate element and
MPI ownership conventions. This helper does not manufacture geometry or
convert arbitrary external cell ordering.

## Numerical migration checks

1. Compare assembled residuals/matrices for the same mesh and fields.
2. Compare solution fields, finite-value masks and required observables.
3. For nonlinear/time-dependent cases, compare the consistent tangent and the
   state/time update; do not change tolerances or the time discretization.
4. Test a changed dimension, parameter or boundary condition before promoting
   a recurring formulation into a generic operator.

The regression tests in `tests/test_ufl_adoption.py` cover 2D/3D Burgers weak
forms, transient operator composition, residual/tangent preservation and mesh
geometry. Repository tests use the declared numerical environment; benchmarks
must also test the exact runtime version they freeze.

References: [DOLFINx 0.10 mesh API](https://docs.fenicsproject.org/dolfinx/v0.10.0/python/generated/dolfinx.mesh.html)
and [UFL form language](https://docs.fenicsproject.org/ufl/main/manual/form_language.html).

### First-use verification on an installed package

A fresh agent used the installed task and API help without reading the repository.
These checks used a unit square, triangular P1 elements and one macOS PETSc rank.
The agent supplied the weak forms, data and error checks; AgentFEM handled
assembly, solves, differentiation, time advancement and field output.

- Mixed: prescribe zero boundary values and choose the right-hand sides of
  `-Δu + u - v` and `-Δv + 2v - u` for `u = sin(πx) sin(πy)`, `v = 2u`.
  With 8, 16 and 32 subdivisions per side, both L² orders exceeded 1.9.
  Final errors were 0.001396 and 0.002552 (limits 0.0015 and 0.0027).
- Transient: solve `u_t - Δu + u³ = 2t + t⁶` with zero initial data and zero
  flux on an 8 × 8 grid. The exact solution `u = t²` isolates time error.
  At t = 1, doubling 10 through 160 implicit Euler steps gave L² orders
  0.896, 0.947, 0.973 and 0.986. The first pair fell short of 0.90;
  the final error was 0.003802 (limit 0.004).

These results do not establish arbitrary mixed-space stability or availability
of custom forms on precompiled runtimes.

### Combined check: two nonlinear transient fields

Run `python examples/coupled_weak_form.py` and repeat with `mpiexec -n 2`.
Zero initial data, insulated boundaries and uniform production give
`A(t) = 1 − 1/√(1+2rt)` and `B(t) = 2A(t)`. This isolates time integration
and coupling. The separate spatial regression uses nonzero normal derivatives
and checks both fields at all five output times.

| Rate r | A error at 80 steps | B error at 80 steps | Orders, 20→40→80 |
| --- | ---: | ---: | --- |
| 0.5 | 0.001142 | 0.002284 | 0.983, 0.991 |
| 1.0 | 0.001968 | 0.003935 | 0.980, 0.990 |

Mac PETSc, installed development wheel, one and two ranks. Acceptance:
orders above 0.94, final L² errors below 0.003 and 0.006 respectively.
This is a numerical regression, not a fresh-agent test.

### Blind test: three reacting fields

A new agent used installed help on macOS without reading the repository.
It supplied a residual, loads and independent checks. AgentFEM
handled the mixed space, tangent, nonlinear solve, time loop and output.
The [reproducible case](https://github.com/haoming-luo/agentfem/blob/4bd50245/validation/portability/coupled_fields.py)
uses three diffusing fields exchanging material through `R = k(u−v)³`
and `S = (v−w)³`. The reaction terms sum to zero. Manufactured fields
are linear in time, so four backward Euler steps isolate spatial error.
The two-field test above checks time accuracy separately.

| k | Final L² errors (u, v, w) | Minimum order over 8 → 16 → 32 |
| --- | --- | ---: |
| 1 | 0.000117, 0.000157, 0.000110 | 1.960 |
| 2 | 0.000114, 0.000152, 0.000110 | 1.960 |

Limits: each final error below 0.0008, every order above 1.8 and final
integral of the sum within 1e-7 of 3. Removing R while keeping the k=1
sources still produced convergence and the correct total. The u and v
errors rose to 0.002865 and 0.004680. Independent field claims rejected
the run. File integrity and convergence alone would have missed it.

For nonzero prescribed values, choose a compatible Newton guess without
overwriting the previous physical state. For example, start a resistive
strip with the cold voltage profile between its electrodes. Check that
resistivity stays positive throughout the strip and compare current with
an independent reference. A power balance alone cannot exclude a
nonphysical solution.

On macOS, repeating all seven solves on two PETSc ranks changed the
reported errors and totals by at most 1.83e-14. This comparison concerns
global quantities, not distributed output files.

[Installed CI, 4bd50245](https://github.com/haoming-luo/agentfem/actions/runs/51968306090)
used the same case on macOS and Linux (PETSc) and Windows (serial,
precompiled). Against macOS, both targets differed by at most 2.22e-16
over five frames × three fields × 1,089 nodes at k=1 (limit 1e-9).
Check the lattice coordinates before matching nodes: sorting unrounded
coordinates can shift an entire row. Windows also rejected an absent
signature before changing either state. The builder and the no-JIT
consumer ran in separate processes on one Windows runner.

With the branch wheel and PyVista installed, run
`python /path/to/validation/portability/check_coupled.py` in an empty
directory. For Windows, the [acceptance workflow](https://github.com/haoming-luo/agentfem/blob/feat/general-pde/.github/workflows/coupled-pde.yml)
prepares the standard pack and the reviewed supplement on a separate host.
The consumer cannot compile missing forms. This test does not extend
the standard Windows catalog to arbitrary equations.

### Mixed fields, pressure references and fourth-order equations

Use `agentfem capabilities --task TASK --json` to get a runnable pattern
and its required inputs. All three tasks use `problems.linear_system`.

| TASK | Choose when | Independent check |
| --- | --- | --- |
| `vector-scalar` | Continuous vector and scalar blocks with separate degrees. Split with `ufl.split`; name vectors explicitly. | Remove gradient/divergence coupling but keep the same sources. Both errors must increase. |
| `mixed-flow` | A closed Stokes domain with a single free pressure constant. Use Taylor–Hood and an explicit pressure node. | Shift the gauge by 3: velocity stays fixed and pressure rises by 3. Reverse the pressure sign: velocity alone misses this error. |
| `split-biharmonic` | Navier boundary data for u and w = −Δu. | Changing the auxiliary boundary from 0 to 1 must fail the original reference. This is not a clamped plate. |

Check the pressure reference matches exactly one global degree of freedom.
Do not add this pin when traction already fixes the pressure. Check the
continuity residual **including the row removed by the pin**. Taylor–Hood
imposes weak incompressibility; zero net flux is not zero pointwise divergence.
Retain native field names when exporting. A vector can be velocity or flux;
its components alone do not justify a displacement warp.

[Numerical checks](https://github.com/haoming-luo/agentfem/blob/27a51ad9/validation/portability/mixed_equations.py):
unit square, triangular grids with 8, 16 and 32 subdivisions per side,
Mac PETSc on one and two ranks. The fine-grid values are absolute L² errors.

| Fields | Fine-grid errors | Required limits | Minimum observed orders |
| --- | --- | --- | --- |
| Coupled A, b (P2/P1) | 9.46e-5, 1.28e-3 | 1.2e-4, 1.5e-3 | 2.02, 1.98 |
| Velocity, pressure (P2/P1) | 5.32e-5, 1.18e-4 | 6e-5, 1.5e-4 | 2.98, 2.79 |
| Biharmonic u, w (P1/P1) | 2.50e-3, 2.67e-2 | 3e-3, 3e-2 | 1.95, 1.97 |

The velocity divergence norm fell from 0.130 to 0.00869 (limit 0.01);
absolute integrated divergence and every weak continuity row were below
1e-11. With the pressure sign reversed, the velocity still passed while
pressure error reached 0.843. The Stokes check explicitly requests MUMPS.
The other two use the default direct solver.

The local flux regression prescribes (x, −y) or (x, y) on the unit square
boundary. Both pinned systems converge. The second has net outward flux 2,
which also appears as the magnitude of the omitted pressure equation's
residual. A zero-flux verification claim rejects it.

[Installed targets, 27a51ad9](https://github.com/haoming-luo/agentfem/actions/runs/51975338436):
the Windows and Linux artifacts were also compared locally to a fresh
macOS wheel using the same normalized case hashes. For 21,256 fine-grid
values including P2 edge nodes, maximum absolute differences were
8.35e-13 (Windows) and 6.82e-13 (Linux), below the 1e-9 limit with zero
relative tolerance. The five-frame transient check remained within
2.23e-16. The Windows consumer used the reviewed pack with JIT disabled.
This checks installed numerical paths, not installation on a clean PC.

#### Adding reviewed weak forms on Windows

**Before solving**, ask `agentfem capabilities --task missing-forms --json`.
Inspect any listed function with `agentfem capabilities --api backends.precompiled.plan --json`
or its corresponding path. Neither lookup runs the case.
On the precompiled target, use the linear or nonlinear problem
(`step.problem` for the transient above). Include the actual integrands
used for L² errors and scalar balances, or empty tuples for unused checks.

```python
from agentfem.backends import precompiled as pc

terms = pc.problem_integrals(problem, measure=dx, norms=errors, totals=balances)
request = pc.plan(terms)
```

This includes both linear forms or the residual and its explicit or automatic
tangent. An empty `request["missing"]` means no additional kernels are
needed for these integrals. It does not verify solver options or physics.
Otherwise stop. The JSON request contains signatures and target information,
not the mesh, Python code or field data.

**On a trusted builder** with the same Windows runtime, reconstruct the
reviewed terms. A small mesh suffices; retain element orders, quadrature,
loads and diagnostics. Do not execute a submitted project. Use a private
cache and a new output directory:

```python
pin = pc.build(request, reviewed_terms, "delta", cache="private-cache")
```

The builder checks the complete signature set but compiles only missing
integrals. Prefer live constants when parameters change. Treat the output
as executable code: approve the build and obtain its manifest SHA-256
separately from the transferred directory. A checksum supplied by the
directory itself does not establish trust.

**Install once**, outside `case.py`, in the writable target environment:

```python
pc.install(request, "delta", manifest_sha256=approved_pin)
```

Recreate the terms and repeat `pc.plan`, then run the unchanged case and
its independent checks. The original pack is immutable. Changing its
manifest invalidates the supplement; plan again after an upgrade. This
path covers UFL integrals, not arbitrary expression kernels, new element
implementations or solver packages.

[Acceptance, a5bbe10d](https://github.com/haoming-luo/agentfem/actions/runs/51981153496):
a Windows builder produced 27 supplemental integrals in four libraries.
A separate Windows runner rejected the original missing form before
advancing, installed 27 additions to the 529 standard kernels, reused
all 27 on repetition and ran a fresh process with JIT forbidden. The
Chinese task query and all four API lookups passed, including JSON over
a redirected Windows pipe. Against the same commit installed on a local
Mac (PETSc), the absolute differences over 21,256 mixed
field values were below 1.19e-12 (Windows) and 9.43e-13 (Linux); over 16,335
transient values the maximum was below 2.23e-16. The limits were unchanged:
absolute 1e-9 and zero relative tolerance. These are operator and
numerical checks, not a clean Windows desktop installation test.

## Second-order transients

Use `agentfem capabilities --task newmark` for linear scalar or vector
problems of the form **M u″ + C u′ + K u = F(t)**. Use an existing dynamics
Study when it already represents the physics. Otherwise, wrap just the
missing integrated forms with `operators.from_ufl`.

```python
w.value.interpolate(u0)
system = operators.second_order_system(M, K, C=C, F=F)
step = problems.second_order_transient_run(
    system, current=w, initial_velocity=v0, update_load=load_at,
    dt=dt, steps=steps, save_every=1,
)
result = step.solve_result(output="wave.xdmf")
```

On a precompiled target, plan `pc.problem_integrals(system, ...)` **before**
constructing the step. Include the error norms. One live reference amplitude
can serve every time and every derivative on the same space.

The driver calls `load_at(0.)`, solves **M a₀ = F(0) − C v₀ − K u₀**,
and samples the load at each Newmark endpoint. For free vibration omit F
and the callback. The mass must be invertible on the free degrees of
freedom. Keep M, C, K and prescribed boundary values fixed. Set initial
values to match the supports and zero their velocities. Moving supports
and nonlinear restoring forces are outside this route.

Without a file, `solve_result()` registers the primary field. Use
`step.state.v.value` and `step.state.a.value` for the derivatives.
With the time series above all three fields are saved. Check them
separately: the displacement can pass while acceleration is wrong.
Check energy conservation only for the appropriate unforced, undamped
system with symmetric operators.

**Independent first use.** A fresh agent used the installed task cards,
API signatures and public docstrings to derive a load and run a variable
coefficient wave problem. This tests discoverability; reading the source
is always an option. Run `python validation/portability/second_order.py`.
On the unit square with zero normal flux the reference field is
`(1 + 0.2 cos(πx) cos(πy)) (cos(2t) + 0.3 sin(2t))`.
The mass density is `1+x²`, diffusion coefficient `1+x`, damping 0.35
and restoring coefficient 2.

Refine Q1 meshes (4, 8, 16 cells per side) at Δt = 0.005, then time
(2, 4, 8 steps to t = 0.5) on 64 × 64 cells. Require order 2 ± 0.25
for each field on both refinements, and relative L² errors ≤ 0.5% at
both endpoints of the finest runs. With the same load but damping 0.70,
the solve converges and final displacement still passes (0.435%).
Initial acceleration (4.19%), final velocity (4.20%) and final acceleration
(10.61%) must fail. This tests a modeling error, not solver failure.

For MPI use rank-local initial velocity and load callbacks. Before
assembly, a bad input on one rank stops all ranks at the last accepted
state. Checkpoint readback and repeatability of a parallel solve are
separate checks; see the restart test below.

[Installed acceptance, 1b71f519](https://github.com/haoming-luo/agentfem/actions/runs/51985921144).
The Windows consumer used 529 standard kernels plus 32 reviewed integrals
(five for this problem), reused all 32 on reinstall, then ran without
JIT. Compare `wave.npy` by frame, field and lattice position:
101 frames × 3 fields × 289 nodes. Relative tolerance is zero and
absolute tolerance is 1e-9. Against local Apple silicon PETSc, the
largest absolute differences were 8.61e-12 for Windows and 9.12e-12 for
Linux. The independent [Intel Mac comparison](https://github.com/haoming-luo/agentfem/actions/runs/51985921144/job/160738002581)
measured 9.57e-12 and 1.15e-11 respectively. All five jobs passed.
Ubuntu also tests restart, collective input failure and retry,
and the temperature-dependent heat history used by a creep calculation.
For that last route, method selection and execution must agree on whether
the selected thermal law needs nonlinear enthalpy integration.

### Resume a second-order problem

For a changing load, pass a declared update instead of a bare callback:

```python
from agentfem import time

forcing = time.input_update(load_at, effects="rhs", identity={
    "law": "pulse-v1", "amplitude": amplitude, "damping": damping,
})
```

Pass `update_load=forcing` to the same factory above. Include all parameters
that must match. For several loads, combine declared updates in order with
`time.compose_inputs`. An unnamed change to Python code cannot be inferred.
Set the load from absolute time. Only modify coefficients of F, not the
solution, supports or operator coefficients. A rejected load or failed
corrector restores those load coefficients, not external side effects.

Save `path = step.save_checkpoint(...)` after an accepted step. For periodic
saves, use `checkpoint_policy=policy` in the weak-form factory
(`checkpoint=policy` on a supported `model.step`):

```python
from agentfem import checkpointing

policy = checkpointing.every(8, directory="checkpoints", final=False)
step = problems.second_order_transient_run(
    system, current=w, initial_velocity=v0, update_load=forcing,
    dt=0.6 / 48, steps=48, checkpoint_policy=policy,
)
step.run(until_step=24)
path = step.checkpoints[-1].path  # actual manifest, ending in .checkpoint.json
```

In a new process, rebuild the same problem and call
`step.load_checkpoint(path)` before advancing. If only the schedule is
known, `policy.path(step_name=step.name, increment=24)` returns a **prefix**
also accepted by `load_checkpoint`. The prefix itself is not a file.
Keep the manifest and its data files together. Reuse the same step name
and time grid. The checkpoint compares `dt` exactly: replacing `0.6 / 48`
with the decimal literal `0.0125` changes the last bit on this grid.

A new output series starts at the restored time. Use the run directory
returned by `agentfem run --json` with
`agentfem show RUN --summary --json` and `agentfem verify RUN --evidence --json`.
Check the run ID, file integrity and recorded scientific claims separately.
Do not assume the latest run succeeded or transfer a checkpoint between
different backends.

**Two distinct tests.** On the 16 × 16 wave grid, restoring step 37 on
one Apple silicon PETSc rank reproduced all three fields exactly, yet
the relative velocity error against the analytic solution was 0.637%,
above the 0.5% limit. At 32 × 32 it fell to 0.160% with the same time
step. The original 16 × 16 refinement test remains in place. The
[installed project check](https://github.com/haoming-luo/agentfem/blob/bf6dcc0d/validation/portability/check_wave_project.py)
uses 32 × 32 for the extra checkpoint check. It compares 64 saved frames
including the restart station and rejects a change in declared damping
from 0.35 to 0.70 before selecting the successful run again.

[Three-platform run, bf6dcc0d](https://github.com/haoming-luo/agentfem/actions/runs/52027821157).
On each target, all 209,088 continuation values (64 × 3 × 1,089) matched
the uninterrupted run exactly. Maximum absolute differences against Intel
Mac PETSc were 5.33e-11 for native Windows without JIT and 5.99e-11 for
Linux PETSc. Against Apple silicon PETSc they were 5.73e-11 and 6.62e-11,
respectively (absolute limit 1e-9, zero relative tolerance).
The [installed guidance and MPI rerun, d3e39daf](https://github.com/haoming-luo/agentfem/actions/runs/52029384930)
passed all five jobs. Including the local Apple silicon run, the largest
absolute difference over all six pairs was 7.19e-11 (Linux vs Windows,
acceleration).

**Parallel control (Apple silicon, 32 × 32).** With the default PETSc LU
route (MUMPS), all three fields matched exactly at checkpoint readback
on two and four ranks. In one repeat, maximum final acceleration differences
were 1.45e-11 and 1.53e-11 respectively. Even two uninterrupted runs
differed by 1.03e-11 and 2.72e-11. These runs did **not** establish
1e-12 reproducibility for parallel LU. The discrepancy was absent at readback.

For this symmetric positive definite system only, a separate control explicitly
selects CG with Jacobi (relative tolerance 1e-14, absolute 1e-16).
Run `mpiexec -n 2 python -m pytest -q tests/test_parallel_transient.py -k distributed_wave_restart`
and repeat with four ranks. Each test checks exact checkpoint readback and
six relative errors against the analytic solution (limit 0.5%). It also
compares the three final fields and 101 energy records to an uninterrupted
run (absolute tolerance 1e-12, zero relative tolerance).
It does not change the default solver or compare checkpoint files across ranks.

For a different rank count on the **same backend**, check the step's
portability capability first. On the same Mac with portable nodal checkpoints
(`save_checkpoint(..., portable=True)`), the 1 → 2 → 4 → 1 sequence at steps
37, 60 and 85 restored all three fields exactly at the corresponding mesh
nodes. The largest final difference from uninterrupted serial execution was
2.83e-11 with the direct solver and 2.22e-11 with the specified CG control.
Node order changes with repartitioning. Match by lattice location, not row
number. This check covers the wave fields, not arbitrary material history.

**Another first-use check (Mac, serial).** A fresh agent used only installed
help and public signatures to solve a fixed-edge membrane on the unit square.
It prescribed `u = 16x(1−x)y(1−y)[cos(3t) + 0.5 sin(3t)]` and derived the
force independently from `ρ u″ + b u′ − div(k grad u)`, with
`ρ = 1+x²+y`, `b = 0.4+0.2xy` and `k = 1+x+2y`.
Q2 represents the spatial polynomial. With 12, 24 and 48 steps to 0.6,
the last two grids gave time orders 1.9995, 1.9934 and 2.0005 for the
field, velocity and acceleration. After restart at step 24, all 24 remaining
states matched the continuous solve. A separate Mac control disabled PETSc
and JIT, installed four missing integrals and reused all four on reinstall.
The largest difference from PETSc over 49 frames was 1.37e-12 or less.
This extra exercise was not run on a Windows host.

## Time-dependent residuals across abstraction levels

For a transient nonlinear problem, construct the time derivative before
integration whenever possible:

```python
residual_ufl = ((current - previous) / dt) * v * dx + spatial_residual_ufl
R = operators.from_ufl(residual_ufl, name="transient_residual", role="residual")
J = operators.linearize(R, current)
```

Here `current` and `previous` are Functions in the same space, `v` is the test
function, `dt` is the positive time increment, and `spatial_residual_ufl` is
an integrated spatial residual with the same test argument. Retain the original
initialization, boundary conditions and accepted-step state transfer.

When an existing solver already holds integrated forms, preserve them:

```python
residual_ufl = (1.0 / dt) * (current_mass_form - previous_mass_form) + spatial_residual_ufl
```

Do not divide an integrated form by `dt`; do not alter a correct time scheme
to work around this Python interface difference. For a matrix `mass_form`,
`ufl.action(mass_form, current) - ufl.action(mass_form, previous)` is valid
when both operands are Functions. Passing `current - previous` as the
coefficient to `ufl.action` is a different operation and is not interchangeable.

Compatibility fixes and formulation migrations should carry a runnable
original case, a minimal source diff, a comparison of fields and observables,
and a changed-input regression. Repaired cases remain development examples;
they do not retroactively change previously frozen benchmark results.

For a complete public thermal workflow, including initial fields, boundary
conditions, time advancement, sampling and output, see
[transient heat workflow](transient_heat_workflow.md). Use raw-form adoption
when the physical or numerical method requires it, rather than reproducing
standard time loops unnecessarily.
