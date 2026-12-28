# Opt-in finite element and verification extensions

These are source-checkout capabilities. They add no project format and make no claim about availability in a released binary or a no-JIT kernel pack. Use the existing model, study, field, operator, step and result lifecycle.

## Choose the physics before choosing the solver

| Requirement | Public selection | Scope |
|---|---|---|
| Flat triangular thin shell facets in 3D | `fields.shell(domain, interpolation="DKT")` then `operators.linear_shell_operator` | Linear isotropic, CST membrane + discrete Kirchhoff bending. No transverse shear or plastic DKT. Numerical drilling regularization defaults to 1e-6 for DKT only. Verify mesh orientation, diagonal pattern and sensitivity. |
| Almost incompressible displacement element | `operators.elastic_stiffness(u, mat, study=model.study, mean_dilatation=True)` | Plane-strain Q4 or 3D Hex8. Q4 condenses a constant cell pressure. Use cell means for hydrostatic stress. Not a mixed field or a guarantee at the incompressible limit. |
| J2 | 2D nonlinear static solid; `assumption="plane_strain"` or `"plane_stress"` | Use the existing J2 provider for admitted laws. The plane-stress update solves the thickness condition with a condensed tangent. Do not truncate an arbitrary 3D stress. |
| Pressure-sensitive yielding | `constitutive.PlaneStressDruckerPrager` | One associated perfect-plastic cone. No evolving cap or non-associated flow. |
| Time hardening | `time_integration="integrated"` on the supported creep law | Integrates the explicit power of time on the active interval. Endpoint evaluation remains the default. Check convergence under changing stress or temperature. 2D plane strain is per unit depth. |
| Thermal | `studies.steady_heat_transfer(dimension=2, assumption="axisymmetric")`; for a temperature table use `nonlinear=True` | Axisymmetric model weights physical terms once over a full revolution. Do not add manual radial factors. |
| Spectral beams | See [beam reference](elastic_beam_foundation.md) | Straight, prismatic beams. Component reduction needs supported local components, a matching interface and small dense matrices. |
| Fracture | `fracture.dolfinx_j_integral_paths`, `fracture.dolfinx_front_j_integral` | Linear-elastic virtual extension. Specify traction work on loaded lips, material source terms for eigenstrains, and the correct symmetry. 3D is a front-weighted projection with prescribed extension, not a crack-growth solver. |

## Optional refinements

- A two-node strip or meridian uses a 3-component P1 `fields.vector_unknown` on straight segments embedded in 2D: two translations and one rotation. Pair `operators.line_shell_operator` with `operators.line_shell_load`. Use plane stress (unit width) or pass `axisymmetric=True` to both on an axisymmetric study. The latter includes the circumference. Keep end loads in global resultants. Prescribe radial regularity at the axis. Only straight planar strips support buckling under uniform `reference_axial_force` (compression negative). Output separates U and UR.
- For a plane-strain quadrilateral, `mean_dilatation="in_plane"` changes the mean-strain projection to the two in-plane directions. Boolean True retains the three-direction decomposition. Specify the convention in comparisons.
- `operators.elastic_joint` models independent, matching displacement traces with a fixed local frame and optional normal thermal free opening. It does not couple arbitrary nonmatching meshes. For non-isothermal J2 prescribe `eigenstrains.thermal(T, thermal_expansion=alpha, reference_temperature=T0)`; this supplies thermal strain, not a heat solve.
- `PlaneStressDruckerPrager(initial_intercept=..., ...)` can switch irreversibly from peak to residual strength on first yield; same slope and flow direction. No softening length or objective fracture energy. `operators.dkt_curvature` and the perfect-plastic plane-stress batch update are assembly primitives; they do not supply a full plastic DKT step.
- `dynamics.search_modes` is an opt-in serial reference solver for small symmetric problems with independent homogeneous constraints (default cap 2048 free DOFs). Keep the distributed solver for large problems. Euler–Bernoulli mass accepts optional `bending_inertias` per unit length.
- `fracture.opening_mode_intensity` uses **full** opening jumps in the elastic K-dominant region. `fracture.dolfinx_patch_weight` builds a topological virtual extension. For discrete single-mode auxiliaries, `fracture.discrete_mode_intensity` requires the measured self J and consistent signed residual work. Do not mix recovery conventions or substitute a continuous unit-field normalization silently.

## Load, result and verification semantics

- Custom boundary forms use `ds = top.measure` (no subsequent call). Check the actual measure using `top.audit(measure=ds, traction=(0.,0.,p), strict=True)`. The resultant applies to constant Cartesian traction only. For distributed line meshes needing shared exterior connectivity use `mesh.from_arrays(..., ghost_mode="shared_facet")`.
- For a fixed linear backing, mark its stiffness using `operators.from_ufl(k, name="foundation", kind="elastic_support")`; its reaction is minus that stiffness applied to the solved displacement. Do not mark an internal two-sided joint as an external support. A standalone projection matrix may use `kind="projection"` to avoid claiming mechanical equilibrium.
- Axisymmetric global equilibrium checks translation along z. A uniform radial test has hoop strain. Both generalized resultants remain available. Choose components by name via `results.component` or `results.sample_points(..., component="ZZ")`.
- `results.extrapolate_element_nodes` keeps traces separate. This is extrapolation, not averaging. Direct serial nodal DG1 export uses cell-local points; verify an interface opening from corresponding coincident points, not from a global extreme.
- `result.add_verification(report)` accumulates evidence. Duplicate conflicting labels fail. Use `replace=True` only for intentional replacement. A completed solve can still fail a scientific claim.
- Distinguish model error, mesh error and the comparison definition. Preserve failures on alternate meshes, tolerances and solver choices alongside the accepted result.

## Numerical references

- [Batoz, Bathe & Ho: three-node triangular plate bending elements](https://web.mit.edu/kjb/Desktop/kjb/www/Publications_Prior_to_1998/A_Study_of_Three-Node_Triangular_Plate_Bending_Elements.pdf)
- [Volumetric locking and strain averaging](https://mooseframework.inl.gov/modules/solid_mechanics/VolumetricLocking.html)
- [Domain integrals and front weighting](https://mooseframework.inl.gov/modules/solid_mechanics/FractureIntegrals.html)
- [Simo & Taylor: return mapping for plane stress elastoplasticity](https://doi.org/10.1002/nme.1620220310)
