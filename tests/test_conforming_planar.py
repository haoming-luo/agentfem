# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Conforming assembly tests independent of any fracture solution."""

from itertools import product
from math import factorial, prod

import numpy as np
import pytest

from agentfem import constitutive, elements, mechanics, mesh, results, studies


def patch(length=2., height=1., fraction=.4, *, curved=False):
    x = length*fraction
    pts = [[0., 0.], [x, 0.], [length, 0.], [0., height], [x, height], [length, height]]
    # Intentionally mix winding. The curved interface is interior to the body.
    mids = {(1, 4): [x+.07*length, .5*height]} if curved else {}
    return mesh.PlanarPatch(pts, [[1, 2, 4], [4, 5, 2]], [[0, 1, 4, 3]], mids).quadratic()


def problem(grid, young, nu, assumption):
    return mechanics.ConformingElasticity(
        study=studies.static_solid(dimension=2, assumption=assumption),
        mesh=grid,
        material=constitutive.isotropic_elastic(young=young, poisson=nu, density=1.),
    )


@pytest.mark.parametrize("E,nu,stress,length,height,ratio,assumption,curved", [
    (21., .23, 1., 2., 1., .4, "plane_stress", False),
    (253., .34, -4., 3., .8, .7, "plane_strain", False),
    (71., .12, .85, .9, 1.2, .3, "plane_stress", True),
])
def test_affine_solution_and_balanced_load_across_blocks(
        E, nu, stress, length, height, ratio, assumption, curved, tmp_path):
    grid = patch(length, height, ratio, curved=curved)
    step = problem(grid, E, nu, assumption)
    bottom = mesh.plane("y", 0.)
    step.fix(on=bottom, components=1)
    step.fix(on=bottom & mesh.plane("x", 0.), components=0)
    with pytest.raises(ValueError, match="no exterior edge"):
        step.traction((1., 0.), on=mesh.plane("x", length*ratio))
    step.traction((0., stress), on=mesh.plane("y", height))
    output = tmp_path/"solution.xdmf" if curved else None
    result = step.solve_result(output=output)
    sx, sy = (-nu, 1.) if assumption == "plane_stress" else (-nu*(1+nu), 1-nu**2)
    assert result.quantity("shared_dofs") == 6
    assert result.quantity("free_residual") < 1.e-11
    assert result.quantity("strain_energy") == pytest.approx(.5*stress**2*sy*length*height/E)
    assert result.quantity("applied_force") == pytest.approx([0., stress*length])
    np.testing.assert_allclose(result.quantity("reaction_force"), [0., -stress*length], atol=1.e-10)
    for kind in ("triangle", "quadrilateral"):
        u = step.displacement(kind)
        x = u.space.tabulate_dof_coordinates()[:, :2]
        np.testing.assert_allclose(u.value.x.array.reshape(-1, 2), x*[sx, sy]*stress/E, atol=1.e-12)
        if output:
            view = results.read_visualization_frame(tmp_path/f"solution_{kind}.xdmf")
            np.testing.assert_allclose(view.point_data["U"][:, :2],
                                       view.points[:, :2]*[sx, sy]*stress/E, atol=1.e-12)


def test_prescribed_displacement_and_rejections():
    grid = patch()
    step = problem(grid, 100., 0., "plane_stress")
    step.fix(on=mesh.plane("y", 0.))
    step.fix(on=mesh.plane("y", 1.), components=1, value=.03)
    with pytest.raises(ValueError, match="Conflicting"):
        step.fix(on=mesh.plane("y", 1.), components=1)
    with pytest.raises(ValueError, match="Select nodes"):
        step.fix(on=mesh.plane("x", 3.))
    assert step.solve_result().quantity("strain_energy") == pytest.approx(.09)
    with pytest.raises(ValueError, match="planar"):
        problem(grid, 100., 0., "axisymmetric")
    with pytest.raises(ValueError, match="supports"):
        problem(grid, 100., .17, "plane_strain").solve_result()


def test_sector_h_transition_and_geometric_conformity():
    angles = np.linspace(0., np.pi/2, 5)
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    exterior = mesh.PlanarPatch(np.vstack((ring, 1.5*ring)), quadrilaterals=[
        [i, i+5, i+6, i+1] for i in range(4)])
    kw = dict(center=(0., 0.), rays=[(1., 0.), (0., 1.)], tolerance=1.e-10)
    fan = exterior.stitch_fan(**kw, radii=(.25, .60, 1.), divisions=(2, 3, 4))
    assert len(fan.triangles) == 2+5+7
    grid = fan.quadratic()
    common = np.intersect1d(*(ids for _, ids in grid.blocks.values()))
    assert len(common) == 9
    np.testing.assert_allclose(np.linalg.norm(grid.coordinates[common], axis=1), 1., atol=1.e-13)
    with pytest.raises(ValueError, match="match a unique"):
        exterior.stitch_fan(**kw, radii=(1.,), divisions=(3,))
    with pytest.raises(ValueError, match="increasing"):
        exterior.stitch_fan(**kw, radii=(1., .5), divisions=(1, 4))


def test_preserve_unconnected_coincident_faces_and_reject_bad_geometry():
    vertices = [[0., 0.], [1., 0.], [0., 1.], [1., 0.], [1., 1.], [0., 1.]]
    grid = mesh.PlanarPatch(vertices, triangles=[[0, 1, 2], [3, 4, 5]]).quadratic()
    assert len(grid.exterior) == 6
    assert len(grid.coordinates) == 12
    with pytest.raises(ValueError, match="Inverted"):
        mesh.PlanarPatch(vertices[:3], triangles=[[0, 1, 2]],
                         edge_midpoints={(1, 2): [-1., 0.]}).quadratic()
    with pytest.raises(ValueError, match="Non-manifold"):
        mesh.PlanarPatch(vertices[:3], triangles=[[0, 1, 2], [0, 2, 1]])


@pytest.mark.parametrize("cell,d", [("triangle", 2), ("tetrahedron", 3)])
def test_cubic_simplex_integrates_every_monomial_through_degree_three(cell, d):
    rule = elements.simplex_cubic_quadrature(cell)
    points, weights = elements.reference_quadrature(cell, rule)
    assert points.shape == (d+2, d)
    assert np.sum(weights < 0) == 1
    for powers in product(range(4), repeat=d):
        if sum(powers) <= 3:
            exact = prod(map(factorial, powers))/factorial(d+sum(powers))
            approx = weights @ np.prod(points**powers, axis=1)
            assert abs(approx-exact) < 1.e-15
    with pytest.raises(ValueError, match="triangle or tetrahedron"):
        elements.simplex_cubic_quadrature("quadrilateral")


@pytest.mark.parametrize("cell,area", [("triangle", .5), ("quadrilateral", 1.)])
def test_rule_validation_and_default_points(cell, area):
    x, w = elements.reference_quadrature(cell, {"quadrature_degree": 4})
    assert w.sum() == pytest.approx(area)
    rule = {"quadrature_rule": "custom", "quadrature_points": x, "quadrature_weights": w}
    xx, ww = elements.reference_quadrature(cell, rule)
    np.testing.assert_allclose(xx, x)
    np.testing.assert_allclose(ww, w)
    for invalid in ({"quadrature_weights": w*2}, {"quadrature_weights": w[:-1]},
                    {"quadrature_points": x+2}, {"quadrature_weights": w*np.nan}):
        with pytest.raises(ValueError, match="integration rule"):
            elements.reference_quadrature(cell, {**rule, **invalid})
    with pytest.raises(ValueError, match="quadrature_degree"):
        elements.reference_quadrature(cell, {"quadrature_degree": -1})


def test_invalid_quadrature_fails_before_assembly():
    rule = elements.simplex_cubic_quadrature("triangle")
    rule["quadrature_points"][0] = (.9, .8)
    with pytest.raises(ValueError, match="integration rule"):
        mechanics.ConformingElasticity(
            study=studies.static_solid(dimension=2, assumption="plane_stress"),
            mesh=patch(),
            material=constitutive.isotropic_elastic(young=100., poisson=.2, density=1.),
            quadrature={"triangle": rule})
