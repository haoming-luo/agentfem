# Opt-in finite element and verification extensions

These are source-checkout capabilities. They add no project format and make no claim about availability in a released binary or a no-JIT kernel pack. Use the existing model, study, field, operator, step and result lifecycle.

## Choose the physics before choosing the solver

| Requirement | Public selection | Scope |
|---|---|---|
| Flat triangular thin shell facets in 3D | `fields.shell(domain, interpolation="DKT")` then `operators.linear_shell_operator` | Linear isotropic, CST membrane + discrete Kirchhoff bending. No transverse shear. Numerical drilling regularization defaults to 1e-6 for DKT only. Verify mesh orientation, diagonal pattern and sensitivity. |
| Elasto-plastic thin plate | `operators.plastic_shell(model, interpolation="DKT", thickness=h, layers=7)`, then `model.step(target=shell, ...)` | Serial, flat XY triangles, small rotations, CST membrane, discrete Kirchhoff bending, independent through-thickness J2 states. Simpson by default. Use a common amplitude for displacement and dead loads. No contact or drilling stiffness. |
| Prescribed generalized strain | `from agentfem.mechanics import generalized_section as section`; `section.Section(parts=...).step(stations=..., controls=...)` | Serial Q8 solid, transversely restrained line membrane and uniaxial fibers. Named control groups share extension and curvature, not in-plane DOFs. |
| Conforming quadratic continuum | `mesh.PlanarPatch(...).quadratic()` and `mechanics.ConformingElasticity(study=..., mesh=..., material=...)` | Serial, plane stress or strain, unit thickness, one linear material, TRI6 and/or QUAD8. Join by vertex and edge identities. Separate faces can occupy coincident coordinates. |
| Almost incompressible displacement element | `operators.elastic_stiffness(u, mat, study=model.study, mean_dilatation=True)` | Plane-strain Q4 or 3D Hex8. Q4 condenses a constant cell pressure. Use cell means for hydrostatic stress. Not a mixed field or a guarantee at the incompressible limit. |
| J2 | 2D nonlinear static solid; `assumption="plane_strain"` or `"plane_stress"` | Use the existing J2 provider for admitted laws. The plane-stress update solves the thickness condition with a condensed tangent. Do not truncate an arbitrary 3D stress. |
| Pressure-sensitive yielding | `constitutive.PlaneStressDruckerPrager` | One associated perfect-plastic cone. No evolving cap or non-associated flow. |
| Time hardening | `time_integration="integrated"` on the supported creep law | Integrates the explicit power of time on the active interval. Endpoint evaluation remains the default. Check convergence under changing stress or temperature. 2D plane strain is per unit depth. |
| Thermal | `studies.steady_heat_transfer(dimension=2, assumption="axisymmetric")`; for a temperature table use `nonlinear=True` | Axisymmetric model weights physical terms once over a full revolution. Do not add manual radial factors. |
| Spectral beams | See [beam reference](elastic_beam_foundation.md) | Straight, prismatic beams. Component reduction needs supported local components, a matching interface and small dense matrices. |
| Fracture | `fracture.dolfinx_j_integral_paths`, `fracture.dolfinx_front_j_integral` | Linear-elastic virtual extension. Specify traction work on loaded lips, material source terms for eigenstrains, and the correct symmetry. 3D is a front-weighted projection with prescribed extension, not a crack-growth solver. |

## Plane strain close to incompressibility

Use a finite bulk modulus and an isotropic material. On **straight triangles**,
choose a mixed interpolation explicitly. The existing DG pressure default
and all displacement-only models remain unchanged.

```python
up = model.field(fields.displacement_pressure(
    domain, displacement_degree=2, pressure_degree=1, pressure_family="CG"))
u = up.displacement
# Apply model.fix(u, ...) and surface or body loads before solving.
K = operators.mixed_elastic_stiffness(up, material, study=model.study)
problem = problems.linear_system(K, model.external_force(u), unknown=up,
                                 constraints=model.constraints)
result = problem.solve_result()
U, P = result.field("U"), result.field("P")
results.write_result_fields(result, "fields.xdmf")
```

Pressure is positive in compression: signed 3D mean stress is `-P`, including
the thickness component. With bulk modulus B, the pressure row integrates
`-q div(u) - p q/B`. No pressure pin. Use an indefinite-capable solver.
For P1/P1 subtract the product of pressure fluctuations divided by 2G,
where each fluctuation is measured from the element mean. The consistent
and centroid mass rules give this difference exactly. This is local pressure
projection stabilization (see [Dohrmann & Bochev](https://doi.org/10.1002/fld.752)).
For P2/P1 use Taylor–Hood without this correction. Do not recover mixed
pressure by differentiating displacement.

Start with P2/P1 when accuracy near incompressibility matters. To keep linear
displacements, change only `displacement_degree` to 1. In either case, the
default direct solve balances the displacement and pressure units by scaling
the rows and columns together, then checks the residual in both systems.
This scaling changes neither the weak form nor the material. It cannot cure
locking in a displacement-only triangle. For a specific solver, pass e.g.
`solver_options=solvers.direct_solver(package="mumps")`; the requested
backend must be available. The finite-bulk formulation does not cover
exact incompressibility (ν = 0.5).

For displacement-only **straight T6** and **affine nodal Q8**, select
`operators.elastic_stiffness(u, material, study=model.study, mean_dilatation="in_plane")`.
The same projection supplies the stress observable:
`d = operators.projected_dilatation(u)`, `P = -B*d`. T6 retains the cell mean.
Q8 retains all linear modes on a parallelogram; it rejects distorted cells.
Use `results.sample_quadrature(P, degree=4)` for raw Q8 samples and
`results.project(P, name="P_CELL")` for a separate cell-average display.
Standard stress postprocessing of the raw gradient does not apply this
projection. A constant-strain triangle cannot benefit from averaging its
own constant divergence. Compare both pressure and displacement under refinement.

## Laminates, frames and pressure

For small-rotation analysis on affine triangular facets, use existing ply and
section definitions. For example, on a sheet normal to positive z:

```python
shell = model.field(fields.shell(panel, interpolation="DKT"))
section = materials.laminate([materials.ply(lamina, t/2, angle=-30.),
                              materials.ply(lamina, t/2, angle=30.)])
K = operators.laminated_shell_operator(
    shell.trial, shell.test, section=section, direction=(1., 0., 0.),
    normal=(0., 0., 1.))
F = operators.dkt_pressure(shell.test, pressure=p, normal=(0., 0., 1.))
# Apply the physical supports to shell.displacement and shell.rotation.
result = model.step(target=shell, K=K, F=F).solve_result()
```

Order plies bottom to top along the selected normal. The projected
`direction` defines zero degrees. For a cylinder, for example, replace
`normal` in both calls with `outward_from=center` and use the axis for
`direction`. The point must identify a side on every facet. Stiffness and
section resultants SF/SM use the same membrane, coupling and bending matrices.
The load is a uniform **dead** pressure, positive along that normal. Its
virtual work includes the moments associated with edge rotations. It can
also load a homogeneous DKT shell. No transverse shear deformation, follower
load or ply failure is implied.

A planar frame uses continuous P1 on affine line segments embedded in 2D.
On a supported model with a named end region, use:

```python
q = model.field(fields.vector_unknown(domain, dim=3, name="Ux_Uy_Rz"))
model.fix(q, on=clamp)
K = operators.planar_frame_operator(q.trial, q.test, rigidities=(EA, GA_s, EI))
F = operators.planar_frame_load(q.test, on=end, force=(Fx, Fy), moment=Mz)
result = model.step(target=q, K=K, F=F).solve_result(moment_reference=(x0, y0))
```

Use the effective shear area in GA_s; only shear uses midpoint quadrature.
For slender frames, `theory="euler_bernoulli", rigidities=(EA, EI)`
replaces shear deformation by cubic Hermite bending. Use
`mesh.circular_arc(start, end, center=o, divisions=n)` for ordered
minor-arc vertices, then `mesh.polyline(points)` for straight chords.
Rounded dimensions require an explicit length bound on the center shift.
A joint load takes `at=joint` instead of `on=end`; the point must identify
a unique vertex. Read `results.nodal_actions(K, q, at=nodes, load=F)`
in global DOF order. Omit F for internal forces; at a joint these sum all
incident elements. Only constrained components of Kq-F are support reactions.

On spatial lines, `operators.axial_member_operator(u.trial, u.test,
axial_rigidity=EA)` uses three translations. Supplying `offset=(x,y,z)`
in global coordinates selects six DOFs, with displacement at the member
equal to reference translation plus rotation cross offset. It contributes
no bending stiffness. Restrain or couple the remaining mechanisms.

For a closed circular pipe, use `pipe = operators.PlanarPipe(young=E,
poisson=nu, outer_radius=ro, thickness=h, pressure=p, bends=((elbow, R),))`.
Supply disjoint cell regions and centerline radii for elbows. Omit bends
for simple chords. Pair `pipe.stiffness(q.trial, q.test)` with
`pipe.pressure_load(q.test)`. Bend stiffness accounts for pressure-dependent
flexibility; the thrust on each marked chord of length L is multiplied by
`1/sqrt(1-(L/(2R))**2)` unless `chord_correction=False`. This is a linear
centerline model, not local pipe-wall stress recovery or large rotations.

A declared planar frame publishes U = (Ux, Uy, 0) and Rz in radians, without
changing the generalized solution. Compare force and moment residuals
separately. Positive moments are counterclockwise. Loads and reactions include
both nodal couples and force arms about the same point (default: origin).
The optional reference also accepts three coordinates for spatial beams.
An untyped three-component custom line field does not establish these roles.

## Optional refinements

- A two-node strip or meridian uses a 3-component P1 `fields.vector_unknown` on straight segments embedded in 2D: two translations and one rotation. Pair `operators.line_shell_operator` with `operators.line_shell_load`. Use plane stress (unit width) or pass `axisymmetric=True` to both on an axisymmetric study. The latter includes the circumference. Keep end loads in global resultants. Prescribe radial regularity at the axis. Only straight planar strips support buckling under uniform `reference_axial_force` (compression negative). Output separates U and UR.
- For a plane-strain quadrilateral, `mean_dilatation="in_plane"` changes the mean-strain projection to the two in-plane directions. Boolean True retains the three-direction decomposition. Specify the convention in comparisons.
- `operators.elastic_joint` models independent, matching displacement traces with a fixed local frame and optional normal thermal free opening. It does not couple arbitrary nonmatching meshes. For non-isothermal J2 prescribe `eigenstrains.thermal(T, thermal_expansion=alpha, reference_temperature=T0)`; this supplies thermal strain, not a heat solve.
- `PlaneStressDruckerPrager(initial_intercept=..., ...)` can switch irreversibly from peak to residual strength on first yield; same slope and flow direction. No softening length or objective fracture energy.
- `dynamics.search_modes` is an opt-in serial reference solver for small symmetric problems with independent homogeneous constraints (default cap 2048 free DOFs). Keep the distributed solver for large problems. Euler–Bernoulli mass accepts optional `bending_inertias` per unit length.
- `fracture.opening_mode_intensity` uses **full** opening jumps in the elastic K-dominant region. `fracture.dolfinx_patch_weight` builds a topological virtual extension. For discrete single-mode auxiliaries, `fracture.discrete_mode_intensity` requires the measured self J and consistent signed residual work. Do not mix recovery conventions or substitute a continuous unit-field normalization silently.

## Load, result and verification semantics

- Custom boundary forms use `ds = top.measure` (no subsequent call). Check the actual measure using `top.audit(measure=ds, traction=(0.,0.,p), strict=True)`. The resultant applies to constant Cartesian traction only. For distributed line meshes needing shared exterior connectivity use `mesh.from_arrays(..., ghost_mode="shared_facet")`.
- For a fixed linear backing, mark its stiffness using `operators.from_ufl(k, name="foundation", kind="elastic_support")`; its reaction is minus that stiffness applied to the solved displacement. Do not mark an internal two-sided joint as an external support. A standalone projection matrix may use `kind="projection"` to avoid claiming mechanical equilibrium.
- Axisymmetric global equilibrium checks translation along z. A uniform radial test has hoop strain. Both generalized resultants remain available. Choose components by name via `results.component` or `results.sample_points(..., component="ZZ")`.
- `results.extrapolate_element_nodes` keeps traces separate. This is extrapolation, not averaging. Direct serial nodal DG1 export uses cell-local points; verify an interface opening from corresponding coincident points, not from a global extreme.
- `result.add_verification(report)` accumulates evidence. Duplicate conflicting labels fail. Use `replace=True` only for intentional replacement. A completed solve can still fail a scientific claim.
- Distinguish model error, mesh error and the comparison definition. Preserve failures on alternate meshes, tolerances and solver choices alongside the accepted result.

## State and comparison contracts

- For a plastic DKT shell, pass the actual single-component support used by the step to `step.reaction(support)`. A name labels the history; it does not identify the support. Two supports can share a node but not the same constrained degree of freedom. Assign a shared corner component to one support only, even for zero displacement.

- `J2LinearIsotropicHardening.plane_stress_batch(eps, pe, peeq)` uses engineering shear for strains and physical shear for stresses. It returns stress, consistent tangent, trial PE and trial PEEQ. Commit both state arrays only after equilibrium. The original `perfect_plane_stress_batch` remains an H=0 adapter. At any one point the norm of current PE can fall on reversal; accumulated PEEQ cannot. DKT output publishes their cellwise maxima separately.
- For a section, prescribe `epsilon_zz = extension + y * curvature` per control using `section.StrainPath`. Declare supports on the core and strip separately. Call `step.solve_result(checkpoint=(station, path))` and `step.solve_result(restart_from=path)` for a compatible prefix. Compare all component and control resultants, not just the total. A strip carries no transverse bending DOF.
- For a stitched patch, use `step.fix` and `step.traction` on the whole assembly and `step.solve_result(output=...)`. The two cell families have distinct result grids. To evaluate a crack wholly within the triangular block, pass `step.displacement("triangle").value` and the same quadrature metadata to `fracture.discrete_tip_integrals`. For an ordinary mesh pass the vector displacement function directly. Use an equilibrated, unloaded elastic tip patch. The extension support cannot cross into a separate block. Check the two signed modes, direct J, mode-based J, and sensitivity to patch size.
- To check a range of crack patches on that same solution, call `fracture.discrete_tip_study(..., layers=range(1, 7))` with the other single-patch arguments unchanged. `.at(n)` returns the original result, `.summary()` includes signed modes and direct versus mode-based energy mismatch. Layer counts denote topology, not distance. Spread is a sensitivity diagnostic, not reference error; choose the comparison layer before inspecting results.
- For DKT, `thickness_rule="simpson"` uses an odd count >= 3, `"split_lobatto"` an odd count >= 5 (two half sections, one shared middle point), and `"gauss_legendre"` >= 2 interior points. Finite rotation shells retain Gauss-Legendre. Compare at fixed mesh and increments. A centered plastic hinge can have a kink in its moment integrand at the midsurface. Splitting there resolves this kink but does not track moving elastic-plastic boundaries. Changing points requires a new solve from the virgin state. `elements.thickness_quadrature(h, layers=n, rule=...)` returns positions and weights in physical length units.
- Use DKT `local_gradients=True` for small bending corrections lost to rounding. It differences translations locally and retains the low part of Newton updates during each attempt, without relaxing acceptance. After convergence `shell.section_response()` returns copies of `z, weights, strain, stress, N, M`. The first indices are cell and edge midpoint; layer fields also index the thickness point, with components xx, yy, xy. N and M are force and moment per unit width.
- `elements.simplex_cubic_quadrature` supplies an opt-in signed rule. Do not use it for positive-weight averaging or mass lumping. For an undersampled quadratic triangle, recover the directional derivative by a weighted projection with weak midpoint consistency. If a null mode remains use a local affine reconstruction. Integrate the work correction with the same rule; no additional global stiffness matrix is required.

- For a loaded crack, pass the original paths to `fracture.j_integral_summary(paths, material=elastic, units=units.si())`. Check `bulk + correction - face_work` and every radius. `K_equivalent` is unsigned, not a mode split. For unloaded mixed-mode patches use `study.summary(diagnostics=True, units=units.n_mm_mpa())` to retain signed KI and KII, local balance, work corrections and normalization. Supply the model's own units: the report labels values, it never converts them.

- For brick displacement at corners and edge midpoints, pass `element=elements.hex20_displacement_element()` to `fields.displacement`. This changes neither the geometry nor the mass rule. For a modal search, keep physical stiffness and mass. Inspect each projected residual and match the requested mode by its shape, not just its frequency.

These are source-checkout paths, not a statement about release binary coverage.
## Force-controlled elastic sections

On a linear plane-strain model with one uniform isotropic material,
homogeneous rigid-mode restraints and no other loads, use:

```python
section = mechanics.generalized_section.elastic_response(
    model, target=u, axial_force=N, moments=(Mx, My), about=(x0, y0)
)
```

The three axial strain modes are 1, y-y0 and x0-x. Each drives a transverse
elasticity solve through Poisson coupling. The condensed matrix maps axial
strain and two curvatures to the three section loads. Check `section.resultants`
against the inputs. `section.stress_zz` references the live reconstructed
displacement. Use the strain-controlled path for inelastic histories.

For native small-strain J2 or free section Newton, an optional
`solvers.newton(line_search="directional_work")` requires a decrease in
absolute residual work along the correction, with residual norm fallback
at zero initial work. Only the full residual determines convergence.
This does not change default backtracking or add support to SNES.

Regression entry points: `test_member_workflows.py`, `test_dkt_shell_step.py`, `test_plane_stress_hardening_batch.py`, `test_generalized_section.py`, `test_conforming_planar.py`, `test_discrete_tip.py`, `test_thickness_rules.py`, `test_independent_j2_paths.py`.

## Numerical references

- [Batoz, Bathe & Ho: three-node triangular plate bending elements](https://web.mit.edu/kjb/Desktop/kjb/www/Publications_Prior_to_1998/A_Study_of_Three-Node_Triangular_Plate_Bending_Elements.pdf)
- [Volumetric locking and strain averaging](https://mooseframework.inl.gov/modules/solid_mechanics/VolumetricLocking.html)
- [Domain integrals and front weighting](https://mooseframework.inl.gov/modules/solid_mechanics/FractureIntegrals.html)
- [Simo & Taylor: return mapping for plane stress elastoplasticity](https://doi.org/10.1002/nme.1620220310)
