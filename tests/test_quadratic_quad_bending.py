# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Abaqus linear bending, Tables 1–3; common end loading for S2 and Q2."""

import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, results, studies
from agentfem.constitutive.elasticity import isotropic_elastic
from agentfem.elements._quad8 import quad8_displacement_element


def strip(length, skew, angle):
    # Preserve straight end faces. Interior sections lean together or alternate.
    xs = np.linspace(0, 6, 2*length+1)
    shifts = np.zeros_like(xs)
    shifts[2:-1:2] = np.tan(np.deg2rad(angle))
    if skew == "trap":
        shifts[4::4] *= -1
    shifts[1::2] = .5*(shifts[:-1:2]+shifts[2::2])

    def mapping(xy):
        x, y = xy
        dx = (y-.1)*np.interp(x, xs, shifts)
        if skew == "trap" and angle == 15:
            # The published deck has x15=x815=5.276795. NGEN moves the
            # odd lower vertices and their edge midpoints; row 401 stays
            # straight. Complete the Q2 geometry with the S2 centre value.
            offsets = np.zeros_like(xs)
            offsets[2::4] = np.linspace(0., .05359, 4)
            offsets[1::2] = .5*(offsets[2::2]+offsets[:-1:2])
            dx += np.where(y == 0., np.interp(x, xs, offsets), 0.)
        return np.array([x+dx, y])

    return mesh.mapped_grid(axes=(xs, [0., .1, .2]), mapping=mapping, geometry_degree=2,
                            cell_type="quadrilateral", comm=MPI.COMM_SELF)


@pytest.mark.parametrize("length,skew,angle,expected", [
    (4, "straight", 0, .987), (8, "straight", 0, .998),
    (8, "parallel", 15, .998), (8, "parallel", 30, .996), (8, "parallel", 45, .988),
    (8, "trap", 15, .959), (8, "trap", 30, .985), (8, "trap", 45, .915),
])
@pytest.mark.parametrize("nodes", [8, 9])
def test_quadratic_bending(length, skew, angle, expected, nodes, record_property, tmp_path):
    grid = strip(length, skew, angle)
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    model = models.create(mesh=grid, study=study)
    opts = {"element": quad8_displacement_element()} if nodes == 8 else {"degree": 2}
    u = model.field(fields.displacement(grid, **opts))
    assert u.space.dofmap.index_map.size_global == 3+(nodes-3)*length
    material = isotropic_elastic(young=1.e8, poisson=0., density=1.)
    model.material(material)
    model.clamp(u, on=mesh.boundary(grid, lambda x: np.isclose(x[0], 0.)))
    # Consistent end traction gives 1:4:1 corner/midpoint/corner forces.
    model.traction((0., -500.), on=mesh.boundary(grid, lambda x: np.isclose(x[0], 6.)))
    K = operators.stiffness_operator(u, material, study=study, measure=ufl.dx(degree=4))
    step = model.step(target=u, K=K)
    path = tmp_path/"results.xdmf" if angle == 45 and skew == "trap" else None
    result = step.solve_result(output=path, strict_output=True)
    uy = results.sample_points(u, [(6., y) for y in (0., .1, .2)])[:, 1]
    tip = -np.dot(uy, [1., 4., 1.])/6
    record_property("tip_ratio", tip/.108)
    assert result.quantity("strain_energy") == pytest.approx(50*tip, rel=1.e-7)
    if nodes == 8:
        assert tip/.108 == pytest.approx(expected, abs=.0005)
    else:
        assert abs(tip/.108-1) < .02
    if path:
        pv = pytest.importorskip("pyvista")
        saved = results.read_visualization_frame(path)
        assert np.all(saved.celltypes == pv.CellType.BIQUADRATIC_QUAD)
        np.testing.assert_allclose(saved.point_data["U"][:, :2],
                                   results.sample_points(u, saved.points)[:, :2], atol=1.e-10)
        assert "S" in saved.cell_data
        warped = saved.warp_by_vector("U", factor=1.)
        np.testing.assert_allclose(warped.points, saved.points + saved.point_data["U"], atol=1.e-10)
        np.testing.assert_array_equal(warped.cell_data["S"], saved.cell_data["S"])
