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
- `fracture.dolfinx_opening_samples(..., vertices_only=True)` excludes
  midside nodes by topology. The default still includes all nodal samples.
  Retain the physical sampling distances and check refinement separately.
