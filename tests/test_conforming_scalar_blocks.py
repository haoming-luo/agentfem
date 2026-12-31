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


@pytest.mark.parametrize("skin", [[[4, 5, 7], [4, 7, 6]], [[4, 5, 6], [5, 7, 6]]])
@pytest.mark.parametrize("film", [False, True])
def test_skin_must_share_the_trace_not_just_the_four_corner_ids(skin, film):
    import ufl

    xyz = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)])
    solid = patch(xyz, [list(range(8))], "hexahedron")
    top = patch(xyz, skin, "triangle")
    terms = [(solid, operators.conduction_operator(solid, 1.), None)]
    if film:
        terms.append((top, operators.robin_operator(top, 1., measure=ufl.dx),
                      operators.robin_source_vector(top, 1., 2., measure=ufl.dx)))
    else:
        terms.append((top, None, operators.source_vector(1., top)))
    data = dict(coordinates=xyz, prescribed=dict.fromkeys(range(4), 0.))
    with pytest.raises(ValueError, match="AFM-BLOCK-TRACE"):
        problems.solve_nodal_blocks(terms, **data)
    assert not any(np.any(t.value.x.array) for t in (solid, top))
    old, _, residual = problems.solve_nodal_blocks(terms, **data, interface="vertices_only")
    assert residual < 1.e-12  # A converged, nonconforming negative control.
    low, high = (16/23, 28/23) if film else (2/3, 4/3)
    np.testing.assert_allclose(sorted(old[4:]), [low, low, high, high], atol=1.e-12, rtol=0.)
    # Two load blocks on the same face must not duplicate the constraint.
    values, reactions, error = problems.solve_nodal_blocks(terms, **data, interface="affine")
    np.testing.assert_allclose(values, xyz[:, 2], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(reactions[:4], -.25, rtol=0., atol=1.e-12)
    assert error < 1.e-12
    values, _, _ = problems.solve_nodal_blocks(terms + terms[-1:], **data, interface="affine")
    np.testing.assert_allclose(values[4:], 4/3 if film else 2., rtol=0., atol=1.e-12)


def test_constrained_zero_and_incompatible_shifted_face():
    pts = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)])
    vol = patch(pts, [list(range(8))], "hexahedron")
    skin = patch(pts, [[4, 5, 7], [4, 7, 6]], "triangle")
    terms = [(vol, operators.conduction_operator(vol, 1.), None),
             (skin, None, operators.source_vector(1., skin))]
    fixed = {i: 0. for i in range(8) if i != 4}
    t, r, error = problems.solve_nodal_blocks(
        terms, coordinates=pts, prescribed=fixed, interface="affine")
    np.testing.assert_allclose(t, 0., rtol=0., atol=1.e-14)
    assert r.sum() == pytest.approx(-1., abs=1.e-13)
    assert error < 1.e-13
    for offset in (0., 1.e8):
        fixed = dict.fromkeys(range(8), offset)
        fixed[7] += .1
        with pytest.raises(ValueError, match="AFM-BLOCK-TRACE"):
            problems.solve_nodal_blocks(terms, coordinates=pts, prescribed=fixed, interface="affine")


def test_affine_trace_lifts_values_and_accounts_for_support_force():
    # Non-parallelogram: diagonal averages differ for T = 1 + x.
    pts = np.array([[x, y, z] for z in (0., 1.) for x, y in
                    ((0., 0.), (2., 0.), (0., 1.), (1., 1.))])
    vol = patch(pts, [list(range(8))], "hexahedron")
    skin = patch(pts, [[4, 5, 7], [4, 7, 6]], "triangle")
    terms = [(vol, operators.conduction_operator(vol, 1.), None),
             (skin, None, operators.source_vector(1., skin))]
    target = 1 + pts[:, 0]
    fixed = dict(enumerate(target))
    del fixed[7]
    values, reactions, error = problems.solve_nodal_blocks(
        terms, coordinates=pts, prescribed=fixed, interface="affine")
    np.testing.assert_allclose(values, target, atol=1.e-12, rtol=0.)
    assert -sum(reactions) == pytest.approx(1.5, abs=1.e-12)
    assert error < 1.e-12
    fixed[7] = target[7] + 1.
    with pytest.raises(ValueError, match="AFM-BLOCK-TRACE"):
        problems.solve_nodal_blocks(terms, coordinates=pts, prescribed=fixed, interface="affine")
    fixed[7] = target[7]
    values, _, _ = problems.solve_nodal_blocks(
        terms, coordinates=pts, prescribed=fixed, interface="affine")
    np.testing.assert_array_equal(values, target)


@pytest.mark.parametrize("corner", [(1., 1., 1.01), (.5, .5, 1.), (.1, .9, 1.)])
def test_warped_or_degenerate_trace_does_not_become_a_planar_tie(corner):
    pts = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)])
    pts[-1] = corner
    vol = patch(pts, [list(range(8))], "hexahedron")
    top = patch(pts, [[4, 5, 7], [4, 7, 6]], "triangle")
    terms = [(vol, operators.conduction_operator(vol, 1.), None),
             (top, None, operators.source_vector(1., top))]
    with pytest.raises(ValueError, match="planar convex"):
        problems.solve_nodal_blocks(terms, coordinates=pts, prescribed={0: 1.}, interface="affine")


def test_quadrilateral_skin_over_tetrahedra_requires_explicit_transfer():
    # Unit square split into two triangles, pyramid tip below the loaded area.
    points = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.], [.5, .5, 0.]])
    solid = patch(points, [[0, 1, 2, 4], [1, 3, 2, 4]], "tetrahedron")
    face = patch(points, [[0, 1, 2, 3]], "quadrilateral")
    data = dict(coordinates=points, prescribed={4: 0.})
    terms = [(solid, operators.conduction_operator(solid, 1.), None),
             (face, None, operators.source_vector(2., face))]
    with pytest.raises(ValueError, match="AFM-BLOCK-TRACE"):
        problems.solve_nodal_blocks(terms, **data)
    values, reaction, _ = problems.solve_nodal_blocks(terms, **data, interface="affine")
    assert reaction[4] == pytest.approx(-2., abs=1.e-12)
    assert values[0] + values[3] == pytest.approx(values[1] + values[2], abs=1.e-12)


@pytest.mark.parametrize("load", ["flux", "convection", "source"])
def test_common_trace_keeps_the_original_solid_and_recovers_independent_balance(load):
    from validation.cast3m.conduction.case import mixed
    from validation.portability.thermal_reference import probe

    xyz, t, top, power, solve = mixed("ther3", load, 20., 2., True, False, affine=True)
    ref = {k: row for k, _, row in probe(xyz, "full")}[load]
    assert solve["converged"]
    assert top == pytest.approx(ref["affine_F4_C"], rel=0., abs=1.e-9)
    assert power == pytest.approx(ref["affine_power_W"], rel=0., abs=1.e-9)
    if load != "source":
        slope = .2 if load == "flux" else 15.
        np.testing.assert_allclose(t, 10. + slope*xyz[:, 2], atol=1.e-9, rtol=0.)
