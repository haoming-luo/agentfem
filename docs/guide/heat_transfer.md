---
title: "Steady and transient heat transfer with AgentFEM"
description: "Set up conduction, convection and temperature histories in Python, then transfer accepted thermal fields to mechanical analyses with AgentFEM."
---

# Heat transfer

AgentFEM supports steady conduction and implicit transient heat transfer through
the same study/model/step/result lifecycle used by solid mechanics.

### Check the support of a heat source

A constant integrated over selected cells stops at their boundary. A
continuous nodal coefficient integrated over the whole model can also heat
adjacent cells sharing the selected nodes. Verify signed heat removal as
well as temperature. A small temperature rise alone can hide a missing load.

For mixed linear cell families on one rank, use
`problems.solve_nodal_blocks` with one common coordinate table, stable
vertex IDs and matching traces. It returns values, reactions and the
scaled equilibrium residual. The same coordinates with different IDs
remain separate. A quadrilateral face against two triangles is rejected
by default: sharing corner values does not enforce a matching trace.
Prefer matching faces. If the two linear triangles and the bilinear
quadrilateral share the same four corners on a convex planar face,
`interface="affine"` constrains both traces to the same plane. This also
checks load skins. It changes the field space: it can suppress real
variation, so compare with a matching mesh. Constraints must be independent
after prescribing values. It does not tie hanging nodes or curved faces.
Reserve `"vertices_only"` for deliberately nonconforming comparisons.
See `validation/cast3m/conduction` for both source and interface controls.

For straight, quadratic cells on one rank, pass the volume and boundary
corners **together**, in VTK order, to `mesh.quadratic_nodes`. Shared edges
then have the same midpoint ID. For example, with a known heat flux:

```python
xyz, cells = mesh.quadratic_nodes(points, {"hexahedron20": bricks,
                                          "pyramid13": pyramids, "quad8": heated_faces})
terms = [operators.scalar_nodal_block(kind, cells[kind], coordinates=xyz, conductivity=k)
         for kind in ("hexahedron20", "pyramid13")]
terms.append(operators.scalar_nodal_block("quad8", cells["quad8"],
                                         coordinates=xyz, source=inward_flux))
base = {i: base_temperature for i, p in enumerate(xyz) if abs(p[2]) < tolerance}
T, reactions, residual = problems.solve_nodal_blocks(terms, coordinates=xyz, prescribed=base)
```

Include the base edge nodes in the temperature condition. For convection,
replace the flux by `reaction=h, source=h*ambient`. Volume sources can be
scalar or nodal. Do not mix linear and quadratic blocks. Use
`interface="shared_nodes"` only to reproduce an explicitly nonconforming
assembly, as in `validation/cast3m/mixed_heat`. It does not tie a hanging node.

## Current routes

- steady heat transfer with conductivity and thermal boundary conditions;
- implicit Euler transient heat transfer with structured increments;
- conservative nonlinear implicit heat transfer with tabulated (k(T)) and
  (c_p(T)), automatic residual linearization, and atomic failed-step rollback;
- accepted-time temperature-field capture with explicit interpolation,
  out-of-range policy, partition-portable persistence, and content identity;
- thermal-field handoff to thermoelastic stress workflows;
- common result, progress, checkpoint, and verification concepts.

Steady and constant-property implicit transient conduction on a rectangular periodic cell accept
`constraints.rectangular_periodic_mpc(temperature)` through the ordinary
`model.step(...)` call. It uses the same exact-MPC lowering as linear solids,
including serial/MPI diagnostics and pre-assembly rejection of overlapping or
ambiguous constraint providers. The constant operator lifecycle is prepared
once per transient run and reused while the history/source vector changes.
The same provider-owned dual recovery is available after a converged linear
solve; in a thermal problem the nodal distribution is the algebraic flux dual
to the homogeneous periodic temperature relation rather than a mechanical
force. Structural force/work quantities are therefore attached only by solid
analysis Steps.
General master/slave geometry still requires a dedicated reviewed construction
provider.

## Typical workflow

```text
thermal study → mesh/regions → temperature field → conductivity/capacity
              → temperature/flux/convection conditions → transient or steady step
              → temperature/flux histories → verification → optional stress handoff
```

## Transient operator overrides

For constant thermal properties, `model.step(target=T, dt=dt, steps=n)` builds
the capacity `C` and conduction `K` from the registered material regions. You
can override either matrix with a compatible operator on the temperature
space. The same `C` acts on both the new and the last accepted temperature:

\[
(C/\Delta t + K) T_{n+1} = C T_n/\Delta t + Q.
\]

Use `Q=` for an explicit heat-source vector. The common `model.step` keyword
`F=` is an alias for `Q=` here; supplying both is an error. Either replaces
the source assembled from registered loads. Convection still contributes its
own matrix and source. Without an explicit source, registered loads apply
as usual. For the compatibility method `model.heat_transfer_step`, use `Q=`.

For example, on an insulated domain with uniform initial temperature, a
volumetric source of 8 and volumetric heat capacity of 4 give a uniform
temperature rise of 1.5 over three increments of 0.25:

```python
from agentfem import operators

step = model.step(
    target=T, dt=0.25, steps=3,
    C=operators.capacity_operator(T, 4.0),
    Q=operators.heat_source_vector(8.0, T),
)
```

When conductivity or specific heat depends on temperature, the enthalpy
formulation below owns both terms. Capability inspection and Step construction
reject `C=` and `K=` on that route.

## Temperature history handoff

The transient step can retain the solved field as a physical-time object:

```python
step = thermal_model.step(target=temperature, dt=10.0, steps=100)
temperature_history = step.capture_history(
    name="temperature",
    unit="K",
    interpolation="linear",
)
step.solve_result(output="temperature.xdmf")

creep_step = mechanical_model.step(
    target=displacement,
    material=creep_material,
    duration=1000.0,
    temperature=temperature_history,
)
```

`temperature_history` is not an output-frame index. It is sampled using the
physical time requested by the receiving step. Creep cutback therefore
restores both material state and temperature to the attempted increment's
starting time. The default rejects requests beyond the recorded interval;
endpoint holding requires `outside="clamp"` explicitly.

Saved nodal histories use coordinate-keyed physical DOF identities rather
than MPI-local array numbering. The same archive can therefore be written with
one partition count and restored with another, provided the mesh and function
space are scientifically identical. The first format is deliberately
root-gathered and compact; it is a reproducible transfer/checkpoint artifact,
not yet an extreme-scale parallel field database.

Temperature-dependent sequential material data use inspectable property
tables rather than anonymous interpolation functions:

```python
young = materials.temperature_property(
    [300.0, 500.0, 700.0],
    [210e9, 190e9, 160e9],
    name="young",
    unit="Pa",
    extrapolation="constant",
)
material = constitutive.temperature_dependent_thermoelastic(
    young=young,
    poisson=0.3,
    density=7800.0,
    thermal_expansion=12e-6,
    conductivity=45.0,
    specific_heat=500.0,
)
K = mechanical_model.stiffness(
    displacement, material=material, temperature=temperature
)
```

The explicit `constant` extrapolation is required for a bounded UFL
coefficient; scalar evaluation defaults to an error outside the supplied
temperature range.

When conductivity or specific heat is a `TemperaturePropertyTable`, the same
top-level call automatically uses

\[
\frac{h(T_{n+1})-h(T_n)}{\Delta t}
-\nabla\!\cdot\!\left(k(T_{n+1})\nabla T_{n+1}\right)=Q,
\qquad
\frac{dh}{dT}=\rho c_p(T).
\]

Using the enthalpy difference rather than
\(\rho c_p(T_{n+1})(T_{n+1}-T_n)\) keeps the discrete heat content consistent
with the property table. Nonlinear convergence evidence, heat-balance history,
checkpoint/restart, output, and MPI execution remain attached to the ordinary
transient Step. A failed nonlinear increment restores both current and accepted
temperature fields. Explicit `C=` or `K=` overrides are rejected on this route
because they would mix two incompatible descriptions of the same physics.

The next depth is heat generated by inelastic dissipation, a larger external
power-component thermal-to-creep benchmark, adaptive nonlinear thermal
increments, and monolithic coupling where two-way feedback is physically
necessary.

## Sequential thermoelasticity and eigenstrain

Temperature does not become stress because of a field name. Declare the
stress-free strain source explicitly, then let the ordinary static-solid Step
lower it over the registered material regions:

```python
from agentfem import eigenstrains

model.eigenstrain(eigenstrains.thermal(temperature))
result = model.step(target=displacement).solve_result()
```

For several materials, every material owns a disjoint `CellRegion` and the
regions cover the mesh exactly once. AgentFEM assembles regional stiffness and
thermal virtual work without user-written UFL measure concatenation.

The scientific result contains one physical stress `S` and the strain
decomposition `E_TOTAL`, `E_EIGEN`, `E_MECH`. `E` remains the compatibility
spelling of total infinitesimal strain. These are discontinuous projections
and are not averaged across material interfaces.

When the model declares a consistent unit system, the result manifest records
displacement, stress/energy-density, temperature and dimensionless-strain
units explicitly. AgentFEM never infers a unit system from coefficient
magnitudes.

## Go deeper

- [Thermal stress and creep procedures](../solution_procedures_and_thermal_creep.md)
- [Results and post-processing](results.md)
- [Transient-heat example](../examples/index.md#transient-heat-transfer)

## Reference

- [Abaqus thermal expansion: reference temperature, total thermal strain and
  constrained thermal stress](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEMATRefMap/simamat-c-thermalexpan.htm)
