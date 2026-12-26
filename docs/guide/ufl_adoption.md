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
directory. A Windows builder must first prepare the reviewed
supplement with `build_coupled_check.py CACHE` in a fresh environment.
The consumer cannot compile missing forms. This test does not extend
the standard Windows catalog to arbitrary equations.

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
