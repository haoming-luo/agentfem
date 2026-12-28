# Steady orthotropic conduction and thermal shells

For a scalar solid temperature, pass
`K=operators.orthotropic_conduction(T, conductivity=(k1,k2,k3), frame=frame)`
to the usual steady heat Step. A two-dimensional solid needs two conductivities.
The columns of a fixed `materials.MaterialFrame` are the principal axes. The
conductivity in world coordinates is R diag(k) Rᵀ. Use the normal temperature,
flux, source and convection APIs on a full-dimensional mesh.

## Through-thickness temperature on a midsurface

The shell uses a flat triangle or quadrilateral mesh embedded in 3D. A
quadratic through-thickness profile has three unknown temperatures at
z = −t/2, 0 and +t/2. The third material axis points towards the top face.
Face loads act on the midsurface area; apply them on all cells or restrict
them with a cell region's `measure`. A boundary measure would load the rim.

```python
import numpy as np
from agentfem import fields, materials, mesh, models, operators, studies, units

d = mesh.mapped_grid(axes=([0., 1., 2.], [0., 1.]), cell_type="quadrilateral",
                     mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))))
m = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=d, units=units.si())
T = m.field(fields.mixed_scalar_unknown(d, degrees={"low": 2, "mid": 2, "high": 2}))
frame = materials.material_frame([1., 0., 0.], [0., 1., 0.])
wall = operators.ThermalShell(T, thickness=.4, conductivity=(5., 4., 2.), frame=frame)
film, air = wall.convection(face="bottom", coefficient=8., ambient_temperature=100.)
step = m.step(target=T, K=wall.conduction()+film, F=wall.flux(20., face="top")+air)
result = step.solve_result()
np.testing.assert_allclose(result.fields["high"].field.x.array, 106.5)
```

The bottom is 20/8 = 2.5 K above ambient. The top is another
20 × 0.4 / 2 = 4 K hotter. The middle is at 104.5 K. Switching the two faces
interchanges the top and bottom values. Save scalar layers with
`step.solve_result(output=..., strict_output=True)`.

Conductivity is constant across thickness. For each pair of temperature
components, the in-plane gradient product is weighted by the integral of
their through-thickness basis functions' product. Normal conduction uses
the integral of their derivative product. These matrices are, respectively,

```text
(t/30) [ 4  2 -1 ]       (1/(3t)) [ 7 -8  1 ]
       [ 2 16  2 ]                [-8 16 -8 ]
       [-1  2  4 ]                [ 1 -8  7 ]
```

Use `wall.source(q)` for a density in W/m³ uniform through thickness. The
three layer loads are integrated with weights t(1,4,1)/6. Supply all shell
terms in K and F, and use `m.fix(T, on=edge, components=(0,1,2), value=...)`
for an isothermal edge. This route covers flat, steady, linear shells only.
It does not implement curvature, contact, transient capacity or mixed cell
families in one mesh.

## Check the support and total power

For a constant source on selected cells, use `wall.source(q, measure=zone.measure)`
or `m.heat_source(q, target=T, measure=zone.measure)` for a solid. To represent
a nodal distribution varying along a unit axis, supply signed positions,
including the interior node of each quadratic span:

```python
q = operators.nodal_heat_source(d, direction=[1., 0., 0.], degree=2,
                               stations=[0., .5, 1., 1.5, 2.], values=[0., 0., 6., 6., 6.])
load = wall.source(q)
```

On the first span this is 6x(2x−1), with integral 1. It is negative for
0 < x < 0.5, even though the nodal values are nonnegative. The second span
contributes 6. A cell-restricted density of 6 on the second span alone would
integrate to 6, not 7. Align span boundaries with mesh facets. The profile
interpolates at nodes; it is not a conservative transfer between meshes.

`operators.heat_power(step)` returns the negative sum of owned algebraic
reactions after a steady solve. This is the **net** power absorbed by all
fixed-temperature boundaries. With only prescribed flux and convection it
should be zero at equilibrium; it does not count gross incoming power.

The public tests in `tests/test_orthotropic_thermal_shell.py` check analytic
temperatures, power and frame orientation. The portability factory enumerates
standard unmarked forms; regional cell integration requires a runtime that
supports it. Source registration alone does not install a compiled pack.
