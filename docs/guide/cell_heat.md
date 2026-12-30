# Cell heat balances

Use `from agentfem import finite_volume` for steady scalar balances on
**cell centres**. If the reference uses nodal Galerkin elements, keep
the heat operators instead. A fitted temperature does not establish flux balance.

All three methods use the same sign: `source = div(K grad T)`.
A positive heat generator therefore has a **negative** source. On a boundary,
`flux = -n · K grad T` is positive **out**. Supply flux per unit area (per
unit length in 2D). Returned `outward_heat` is already integrated per cell
face. Adjacent cells use opposite signs.

| Operation | Cells | Data |
| --- | --- | --- |
| `solve_diamond` | TRI3, QUAD4, TET4, planar-faced HEX8 | Constant scalar conductivity. Face temperatures or fluxes. An attached face may use a prescribed vertex temperature. |
| `solve_symmetric` | TRI3, TET4 | Scalar or symmetric positive definite tensor per cell. Symmetric multipoint flux; temperature or flux. |
| `solve_mpfa` | TRI3, convex QUAD4, TET4 | Tensor or scalar; also Robin exchange and optional centred transport. Use this when the continuity points must be face centres. |

Coordinates have shape `(points, dimension)`. Use zero-based connectivity
in cyclic order for quads and VTK order for bricks. Keep components separate:
if two regions touch only at a point, use separate vertex indices. These are
serial real-valued solves, with no JIT, PETSc, or new dependency. Each
connected component needs a temperature or a well-posed Robin condition.

## Check the sign before refining

A two-cell strip has left temperature 3, outward heat flux 2 on its right
and insulated sides. With conductivity 2 and no generation, the exact
temperature is `3 - x`. Change a boundary value, not a matrix entry.

```python
import numpy as np
from agentfem import finite_volume

points = np.array([[0., 0.], [.5, 0.], [1., 0.],
                   [0., 1.], [.5, 1.], [1., 1.]])
cells = [[0, 1, 4, 3], [1, 2, 5, 4]]

def wall(x, n):
    left = n[:, 0] < 0
    return np.where(left, "temperature", "flux"), np.where(left, 3., 2*n[:, 0])

r = finite_volume.solve_diamond(
    points, cells, conductivity=2., source=0., boundary=wall,
)
np.testing.assert_allclose(r.values, [2.75, 2.25], atol=1e-12, rtol=0)
np.testing.assert_allclose(r.residual, 0., atol=1e-12)
```

`wall` receives exterior face centres and outward unit normals. For TRI3
symmetric temperature data it is also called at endpoints; distinguish
corners by face normal. For `solve_mpfa`, return three arrays: kind, value
and coefficient. A `"robin"` condition means
`outward_conductive_flux = coefficient*T - value`; supply zero coefficient
on other faces. With `velocity`, the equation is
`div(K grad T - velocity*T) = source`: check `outward_transport` separately.
Centred transport does not enforce a maximum principle.

For prescribed vertices in `solve_diamond`, set `vertex_temperatures={id: T}`
and return `("vertex", 0.)` on the attached faces. Do not also apply a flux
there. Use face temperatures or vertex temperatures within each connected
body, never both. Separate bodies may use different modes. A vertex-only
prescription needs enough neighbours for an affine fit.

**Check the result in two ways.** The local balance and unapplied second
linear correction check arithmetic. Independently compare temperatures or
signed fluxes against a known solution. Changing the outlet flux from +2 to
−2 still produces a balanced solution, but reverses the temperature gradient.
For evidence and the unresolved mixed boundary, see the
[ten controls](https://github.com/haoming-luo/agentfem/blob/058711e87d9ebfd36219dd77d0fbc8d957dd1d06/validation/portability/verify_volume_heat.py).
