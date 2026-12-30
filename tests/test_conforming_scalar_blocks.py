# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Continuous temperature and flux across a material and cell-family interface."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, mesh, operators, problems, spaces


def patch(points, cells, kind):
    domain = mesh.from_arrays(coordinates=points, cells=cells, cell_type=kind, comm=MPI.COMM_SELF)
    return fields.temperature(domain)


def test_zero_residual_does_not_anchor_a_pure_neumann_block():
    points = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    t = patch(points, [[0, 1, 2, 3]], "quadrilateral")
    terms = [(t, operators.conduction_operator(t, 1.), None)]
    with pytest.raises(ValueError, match="Each diffusion component"):
        problems.solve_nodal_blocks(terms, coordinates=points, prescribed={})


def test_thermal_resistance_in_series():
    points = np.array([[x, y] for x in (0., 1., 2.) for y in (0., 1.)])
    left = patch(points, [[0, 2, 1, 3]], "quadrilateral")
    right = patch(points, [[2, 4, 5], [2, 5, 3]], "triangle")
    face = patch(points, [[4, 5]], "interval")
    terms = [(left, operators.conduction_operator(left, 2.), None),
             (right, operators.conduction_operator(right, 4.), None),
             (face, None, operators.source_vector(8., face))]
    T, R, error = problems.solve_nodal_blocks(terms, coordinates=points, prescribed={0: 10., 1: 10.})
    assert error < 1.e-12
    np.testing.assert_allclose(T, [10., 10., 14., 14., 16., 16.], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(R, [-4., -4., 0., 0., 0., 0.], rtol=0., atol=1.e-12)
    for t in (left, right):
        dofs = spaces.locate_input_nodes(t.space, [2, 3])
        np.testing.assert_allclose(t.value.x.array[dofs], 14., rtol=0., atol=1.e-12)
    with pytest.raises(ValueError, match="stiffness contribution"):
        problems.solve_nodal_blocks([terms[0], terms[2]], coordinates=points, prescribed={})
    with pytest.raises(ValueError, match="declared field"):
        problems.solve_nodal_blocks([(left, terms[1][1], None)], coordinates=points, prescribed={})
    with pytest.raises(ValueError, match="coordinate table"):
        problems.solve_nodal_blocks(terms, coordinates=points[::-1], prescribed={})
    with pytest.raises(ValueError, match="prescribed node"):
        problems.solve_nodal_blocks(terms, coordinates=points, prescribed={-1: 10.})
    np.testing.assert_allclose(face.value.x.array, 16., rtol=0., atol=1.e-12)


def test_disjoint_identical_coordinates_remain_independent():
    pts = np.tile([[0., 0.], [1., 0.], [0., 1.]], (2, 1))
    fields_ = [patch(pts, [ids], "triangle") for ids in ([0, 1, 2], [3, 4, 5])]
    terms = [(t, operators.conduction_operator(t, 1.), None) for t in fields_]
    T, _, _ = problems.solve_nodal_blocks(terms, coordinates=pts, prescribed={0: 1., 3: 2.})
    np.testing.assert_allclose(T, [1., 1., 1., 2., 2., 2.], rtol=0., atol=1.e-13)


@pytest.mark.parametrize("triangles", [
    [[4, 5, 7, 8], [4, 7, 6, 8]],
    [[4, 5, 6, 8], [5, 7, 6, 8]],
])
def test_split_quad_face_cannot_silently_pass_as_matching(triangles):
    pts = [[x, y, z] for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)]
    pts.append([.5, .5, 2.])
    unknowns = [patch(pts, [list(range(8))], "hexahedron"),
                patch(pts, triangles, "tetrahedron")]
    blocks = [(t, operators.conduction_operator(t, 1.), None) for t in unknowns]
    with pytest.raises(ValueError, match="AFM-BLOCK-TRACE: 1 "):
        problems.solve_nodal_blocks(blocks, coordinates=pts, prescribed={0: 1.})
    assert all(not np.any(t.value.x.array) for t in unknowns)


def test_only_matching_traces_recover_linear_temperature_on_hybrid_solid():
    from validation.cast3m.conduction.case import mixed
    for split in (False, True):
        points, values, _, power, solve = mixed("ther3", "flux", 20., 2., True, split)
        assert solve["converged"]
        assert power == pytest.approx(60., abs=1.e-9)
        gap = np.max(np.abs(values - (10. + .2 * points[:, 2])))
        if split:
            assert gap < 1.e-9
        else:
            assert gap > 1.e-3
        _, _, _, power, _ = mixed("ther3", "source", 20., 2., True, split)
        assert power == pytest.approx(17.25, abs=1.e-9)


def test_ther3_separate_convection_skin_keeps_flux_on_volume_faces():
    from validation.cast3m.conduction.case import solid
    from validation.portability.thermal_reference import probe, surface

    # In perimeter order A B E C D F, F carries more of the Robin load
    # when the south quad is replaced by a pair of surface triangles.
    ids = [18, 19, 21, 23, 22, 20]
    convection = [.25, .5, .5, .5, .25, 1.]
    flux = [.375, .375, .625, .5, .25, .875]
    np.testing.assert_allclose(surface(surf=True).sum(1)[ids], convection, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(surface().sum(1)[ids], flux, atol=1.e-14, rtol=0.)
    points, _, _, _ = solid(False)
    rows = {load: row for load, _, row in probe(points, "full", surf=True)}
    for load, power in [("convection", 4500.), ("flux", 60.)]:
        assert rows[load]["max_profile_K"] > 1.e-3
        assert rows[load]["affine_max_profile_K"] < 1.e-9
        assert rows[load]["affine_power_W"] == pytest.approx(power, rel=0., abs=1.e-9)
