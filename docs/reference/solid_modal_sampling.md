# Nodal solids, modal intervals and trace sampling

Use a displacement field with
`element=elements.hex20_displacement_element()` for a three-dimensional
nodal serendipity brick. It shares the Quad8 construction, with 12 edge
midpoints and 8 corners. This does not upgrade the geometry or select a
mass rule. On affine bricks degree-four tensor quadrature integrates
constant-density consistent mass and homogeneous linear stiffness exactly.
For mixed Q1 translation/rotation quadrilateral shells use
`operators.linear_shell_mass_operator(q.trial, q.test, density=rho, thickness=t)`.
It assigns rho*t³/12 to all rotations, including numerical drilling inertia.
Check that the modes of interest are not dominated by numerical rotations.

```python
step = model.step(target=u, K=stiffness, M=mass, modes=2)
roots = dynamics.search_modes(step, method="interval", frequencies_hz=(50., 100.),
                              interval_selection="lowest")
print(roots.frequencies, roots.metadata["available"], roots.metadata["omitted_hz"])
```

The serial dense search counts the interval (low, high]. Default
`exact` rejects a count mismatch. Explicit `lowest` or `highest` only
permits surplus modes, never missing ones. Ordinals within a band are not
global mode IDs. Check mode shapes, residuals and frequency drift together.
Changing units should not require manual matrix rescaling.

`roots.metadata["selected_positions"]` indexes the sorted candidates
**within this band**, starting at zero. If `selected_clusters_complete`
is false, the selection cuts a repeated or nearly repeated eigenvalue
(relative gap 1e−8). Retain the whole cluster before comparing mode shapes.
A true flag cannot rule out a partner outside the band. Check the mode
shape as well as the index: the second mode of one band need not be
followed by the first mode of the next.

- A linear system with an explicitly integrated zero RHS uses its test
  space for loads and reactions. Essential values still contribute lifting.
  Do not use a missing load or a rank-zero nonzero integral as a zero RHS.
- `model.rigid_obstacle_contact(..., surface=plane, gap_sampling="edge_average")`
  evaluates the penalty on the mean signed gap of each straight linear 2D
  edge. Unlike pointwise sampling, an open end can offset a closed end.
  This is a rigid-plane penalty, not a mesh-pair multiplier or friction law.
  Read the signed force with `results.contact_resultant(result, name=...)`.
- `x, v = results.sample_quadrature(expression, degree=2)` gives owned
  cells × points × components at the default Basix rule, without averaging.
  Choose the degree deliberately; assembly may use a different rule.
- `results.sample_cell_vertices(expr, at=point, extrapolate_degree=2)` recovers
  each incident trace from 3 Gauss sites per axis on a quad or brick. Omit
  the argument for direct evaluation. Use `reduction="all"` across interfaces.
  For a stored quadrature field use `results.extrapolate_element_nodes`:
  both paths use the same reference-cell inverse. Q2 recovery returns all
  tensor-product sites including face and cell centres; it is not clipping
  or projection to the displacement space. Curved Q2 geometry is supported.
- `fracture.dolfinx_opening_samples(..., vertices_only=True)` excludes
  midside nodes by topology. The default still includes all nodal samples.
  Retain the physical sampling distances and check refinement separately.

## Free bodies and flat plates

For **one completely free nodal displacement solid** request
`dynamics.search_modes(step, method="lanczos", frequencies_hz=shift, remove_rigid=True)`.
The serial search checks the geometric rigid basis against the assembled
stiffness, imposes mass orthogonality through the existing relation reduction,
and counts only elastic modes. Inspect `rigid_count` (plane: 3, space: 6,
axisymmetric meridian: 1) and `rigid_residual` in the returned metadata.
Use `model.mass(u)` for the axisymmetric measure. Supports, existing relations,
disconnected bodies and additional mechanisms are outside this option.

For a flat, isotropic, small-rotation plate on a planar quadrilateral mesh:

```python
q = model.field(fields.vector_unknown(grid, element=elements.quad8_plate_element()))
K = operators.reissner_mindlin_plate_operator(
    q.trial, q.test, bending_rigidity=E*h**3/(12*(1-nu**2)),
    shear_rigidity=kappa*G*h, poisson=nu, integration="selective")
M = operators.plate_mass_operator(q.trial, q.test, density=rho, thickness=h)
```

The unknowns are deflection and two slopes, not three translations. Use
full integration (default) or 3×3 bending with 2×2 shear. Mass includes
rotary inertia. Check mesh and thickness sensitivity. The existing P2/CR1
triangle retains full integration. Neither is a curved membrane shell.

## Polygonal planar elasticity

Use `mesh.PolygonPatch(coordinates, cells)` with matching, strictly convex
perimeter cycles (3–14 vertices), or `mesh.PolygonPatch.from_grid(axes=(x,y))`.
The grid constructor clips internal corners before the optional coordinate map.
Use `mechanics.ConformingElasticity(study=study, mesh=grid, material=mat)`,
then `fix`, `traction` or `pressure`, and `solve_result()`. Scope: single rank,
unit thickness, static isotropic plane stress or plane strain. Compression is
positive pressure. The linear fan is for boundary loads and visualization;
do not differentiate the display field to recover stresses.

The stiffness uses rational Wachspress coordinates on a regular parent,
isoparametric mapping and sector quadrature (default degree 6). Physical
weights sum to polygon area; a constant gradient correction enforces each
basis function's exact boundary flux for the affine patch test. Use
`polygon_stress()` for physical sites and (xx, yy, xy) stress. With
`at=(x,y)` it returns the mean of incident, locally fitted linear traces.
Refine facets as well as the interior at curved boundaries. No implication
of reproducing another code's automatic mesher or stress smoothing.
See the [isoparametric polygon construction](https://paulino.princeton.edu/posters_page/09talischi_topologyoptimization.pdf)
and [Cast3M shape functions](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/shpoly.eso).
