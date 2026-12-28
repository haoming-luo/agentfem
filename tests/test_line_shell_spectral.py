# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytic strip, cylinder and buckling checks independent of benchmark inputs."""

import numpy as np
import pytest
import ufl
from basix.ufl import element
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, results, studies


E, NU, H, L = 720., .27, .3, 2.5
EI = E * H**3 / 12


def _line(points, *, reverse=False, buckling=False, axisymmetric=False, dim=3):
    indices = np.arange(len(points) - 1)
    cells = np.column_stack((indices, indices + 1))
    if reverse:
        cells[::2] = cells[::2, ::-1]
    d = mesh.from_arrays(
        cells=cells, coordinates=np.asarray(points, dtype=float),
        coordinate_element=ufl.Mesh(element("Lagrange", "interval", 1, shape=(2,))),
        comm=MPI.COMM_SELF,
    )
    study = studies.buckling_solid if buckling else studies.static_solid
    model = models.create(mesh=d, study=study(
        dimension=2, assumption="axisymmetric" if axisymmetric else "plane_stress"))
    return model, model.field(fields.vector_unknown(d, name="Section", dim=dim))


def _stiffness(u, **overrides):
    properties = {"young": E, "poisson": NU, "thickness": H}
    return operators.line_shell_operator(u.trial, u.test, **{**properties, **overrides})


def _matrix(op):
    mat = op.assemble_matrix(bcs=None)
    if hasattr(mat, "toarray"):
        return mat.toarray()
    try:
        ids = np.arange(mat.getSize()[0], dtype=np.int32)
        return mat.getValues(ids, ids)
    finally:
        mat.destroy()


def _load(u, traction, **options):
    vector = operators.line_shell_load(u.test, traction=traction, **options).assemble_vector()
    if isinstance(vector, np.ndarray):
        return vector
    try:
        return vector.array.copy()
    finally:
        vector.destroy()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("along", [(1., 0.), (.6, .8)])
def test_planar_hermite_stiffness_and_consistent_nodal_moments(reverse, along):
    """Analytical two-node beam: axial traction, uniform shear load and end couples."""
    tangent = np.array(along)
    transverse = np.array([-tangent[1], tangent[0]])
    origin = np.array([1.5, -.7])
    _, u = _line([origin, origin + L*tangent], reverse=reverse)
    nodes = np.argsort(u.space.tabulate_dof_coordinates()[:, :2] @ tangent)
    ids = (3*nodes[:, None] + np.arange(3)).ravel()
    rot = np.eye(3)
    rot[:2, :2] = [tangent, transverse]
    R = np.kron(np.eye(2), rot)
    K = R @ _matrix(_stiffness(u))[np.ix_(ids, ids)] @ R.T
    exact = np.zeros((6, 6))
    exact[np.ix_([0, 3], [0, 3])] = E*H/L * np.array([[1., -1.], [-1., 1.]])
    bending = [1, 2, 4, 5]
    exact[np.ix_(bending, bending)] = EI/L**3 * np.array([
        [12., 6*L, -12., 6*L], [6*L, 4*L**2, -6*L, 2*L**2],
        [-12., -6*L, 12., -6*L], [6*L, 2*L**2, -6*L, 4*L**2]])
    np.testing.assert_allclose(K, exact, atol=1.e-11, rtol=1.e-12)
    assert np.linalg.matrix_rank(K, tol=1.e-10) == 3
    q, p = -4., 3.
    F = R @ _load(u, q*transverse + p*tangent)[ids]
    np.testing.assert_allclose(F, [p*L/2, q*L/2, q*L**2/12, p*L/2, q*L/2, -q*L**2/12],
                               atol=1.e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_cylinder_membrane_volume_and_pressure_work(reverse):
    """Constant radius and affine axial extension give a uniform membrane state."""
    radius, er, ez, pressure = 1.4, .02, -.03, 3.5
    _, u = _line([[radius, 0.], [radius, L]], reverse=reverse, axisymmetric=True)
    K = _matrix(_stiffness(u, axisymmetric=True))
    F = _load(u, [pressure, 0.], axisymmetric=True)
    z = u.space.tabulate_dof_coordinates()[:, 1]
    disp = np.column_stack((np.full_like(z, er*radius), ez*z, np.zeros_like(z))).ravel()
    area = 2*np.pi*radius*L
    assert disp @ K @ disp == pytest.approx(
        area*E*H/(1-NU**2)*(er**2 + ez**2 + 2*NU*er*ez), rel=1.e-12)
    assert F @ disp == pytest.approx(area*pressure*er*radius, rel=1.e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_revolved_annulus_quadratic_bending_and_weight_work(reverse):
    """z = k r²/2 has equal radial/hoop curvature and zero membrane strain."""
    a, b, k, weight = .8, 1.9, .025, -2.6
    _, u = _line([[a, 0.], [b, 0.]], reverse=reverse, axisymmetric=True)
    K = _matrix(_stiffness(u, axisymmetric=True))
    F = _load(u, [0., weight], axisymmetric=True)
    r = u.space.tabulate_dof_coordinates()[:, 0]
    nodal = np.column_stack((np.zeros_like(r), .5*k*r**2, k*r)).ravel()
    area = np.pi*(b**2 - a**2)
    assert nodal @ K @ nodal == pytest.approx(area*2*EI*k**2/(1-NU), rel=1.e-12)
    assert F @ nodal == pytest.approx(np.pi*weight*k*(b**4-a**4)/4, rel=1.e-12)


def test_uniform_cantilever_tip_rotation_and_section_outputs():
    model, u = _line(np.column_stack((np.linspace(0., L, 5), np.zeros(5))), reverse=True)
    model.fix(u, location=lambda x: np.isclose(x[0], 0.), components=(0, 1, 2))
    q = -.01
    load = operators.line_shell_load(u.test, traction=[0., q])
    result = model.step(target=u, K=_stiffness(u), F=load).solve_result()
    disp, rot = [result.fields[name].field for name in ("U", "UR")]
    tip = np.argmax(disp.function_space.tabulate_dof_coordinates()[:, 0])
    np.testing.assert_allclose(disp.x.array.reshape(-1, 3)[tip],
                               [0., q*L**4/(8*EI), 0.], atol=1.e-12)
    np.testing.assert_allclose(rot.x.array.reshape(-1, 3)[tip],
                               [0., 0., q*L**3/(6*EI)], atol=1.e-12)
    assert result.fields["UR"].unit == "rad"
    assert result.fields["SM"].processing["per_unit_width"]
    np.testing.assert_allclose(result.fields["SF"].field.x.array, 0., atol=1.e-12)


@pytest.mark.parametrize("along", [(0., 1.), (.6, .8)])
def test_planar_column_buckling_two_modes_and_split_fields(along):
    tangent = np.array(along)
    points = np.linspace(0., L, 17)[:, None]*tangent
    model, u = _line(points, reverse=True, buckling=True)
    model.fix(u, location=lambda x: np.isclose(x[1], 0.), components=(0, 1, 2))
    compression = 2.3
    result = model.step(target=u, K=_stiffness(u), reference_axial_force=-compression,
                        reference_name="compression", modes=2).solve_result()
    exact = np.array([1., 9.])*np.pi**2*EI/(4*L**2*compression)
    np.testing.assert_allclose(result.quantity("load_factors"), exact, rtol=1.2e-5)
    assert max(result.quantity("relative_residuals")) < 1.e-8
    for i in (1, 2):
        disp = result.fields[f"Buckling_mode_{i}"].field.x.array.reshape(-1, 3)
        rot = result.fields[f"Buckling_mode_{i}_UR"].field.x.array.reshape(-1, 3)
        np.testing.assert_allclose(disp[:, 2], 0., atol=1.e-12)
        np.testing.assert_allclose(disp[:, :2] @ tangent, 0., atol=1.e-9)
        np.testing.assert_allclose(rot[:, :2], 0., atol=1.e-12)
        assert np.max(np.abs(rot[:, 2])) > 0.


def test_line_shell_rejects_incompatible_geometry_material_and_load():
    _, u = _line([[0., 0.], [0., L]])
    for invalid in ({"young": np.nan}, {"poisson": .5}, {"thickness": 0.},
                    {"axisymmetric": True}, {"axisymmetric": 1}):
        with pytest.raises(ValueError):
            _stiffness(u, **invalid)
    with pytest.raises(ValueError):
        operators.line_shell_load(u.test, traction=[1., 2., 3.])
    _, v = _line([[0., 0.], [L, 0.]], dim=2)
    with pytest.raises(ValueError):
        _stiffness(v)
    _, w = _line([[-1., 0.], [0., L]])
    with pytest.raises(ValueError):
        _stiffness(w, axisymmetric=True)
    for field in (u, w):
        with pytest.raises(ValueError, match="radius"):
            operators.line_shell_load(field.test, traction=[1., 2.], axisymmetric=True)
    for invalid in ((np.inf, 0.), [1., np.nan], np.array([1., -np.inf])):
        with pytest.raises(ValueError, match="finite"):
            operators.line_shell_load(u.test, traction=invalid)


@pytest.mark.parametrize("axisymmetric", [True, False])
def test_static_strip_study_and_load_weighting_must_match(axisymmetric):
    points = [[1., 0.], [1., L]]
    model, u = _line(points, axisymmetric=axisymmetric)
    _, other = _line(points, axisymmetric=axisymmetric)
    K = _stiffness(u, axisymmetric=axisymmetric)
    F = operators.line_shell_load(u.test, traction=[1., 2.], axisymmetric=axisymmetric)
    wrong = operators.line_shell_load(u.test, traction=[3., 1.], axisymmetric=not axisymmetric)
    foreign = operators.line_shell_load(other.test, traction=[1., 1.], axisymmetric=axisymmetric)
    for invalid_K, invalid_F in (
            (_stiffness(u, axisymmetric=not axisymmetric), wrong),
            (_stiffness(other, axisymmetric=axisymmetric), F),
            (K, foreign), (K, wrong), (K, F + 2*wrong), (2*K, F)):
        with pytest.raises((ValueError, NotImplementedError)):
            model.step(target=u, K=invalid_K, F=invalid_F)
    # Scaling a valid load should preserve its weighting and test space.
    assert model.step(target=u, K=K, F=2*F) is not None


def test_planar_buckling_rejects_axisymmetric_operator_and_zero_reference():
    model, u = _line([[1., 0.], [1., L]], buckling=True)
    for ax, force in ((True, -1.), (False, 0.), (False, np.nan)):
        with pytest.raises(ValueError):
            model.step(target=u, K=_stiffness(u, axisymmetric=ax), reference_axial_force=force,
                       reference_name="compression", modes=1)
    with pytest.raises((ValueError, NotImplementedError)):
        model.step(target=u, K=2*_stiffness(u), reference_axial_force=-1.,
                   reference_name="compression", modes=1)


def test_uniform_compression_requires_collinear_strip():
    model, u = _line([[1., 0.], [1.01, L/2], [1., L]], buckling=True)
    with pytest.raises(ValueError, match="straight strip"):
        model.step(target=u, K=_stiffness(u), reference_axial_force=-1.,
                   reference_name="compression", modes=1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("along", [(1., 0.), (.6, .8)])
def test_signed_fibre_recovery_is_independent_of_cell_numbering(reverse, along):
    t = np.asarray(along)
    n = np.array([t[1], -t[0]])
    origin = np.array([2., -.5])
    _, u = _line([origin, origin+L*t], reverse=reverse)
    K = _stiffness(u)
    F = operators.line_shell_load(u.test, traction=[0., 0.])
    # Manufactured pure bending plus extension. Constant curvature in the chosen frame.
    x = u.space.tabulate_dof_coordinates()[:, :2]
    s = (x-origin)@t
    eps, kappa = .002, .013
    a = u.value.x.array.reshape(-1, 3)
    a[:, :2] = eps*s[:, None]*t + .5*kappa*s[:, None]**2*n
    a[:, 2] = -s*kappa
    for layer in (-1., 0., .4, 1.):
        end = results.line_shell_section(K, u, at=origin, toward=origin+2*t, layer=layer, load=F)
        expected = E*(eps-layer*H*kappa/2)
        np.testing.assert_allclose(end.normal, n, atol=1.e-13)
        np.testing.assert_allclose(end.stress, [expected, 0.])
        np.testing.assert_allclose(end.direct_stress, end.stress)
        np.testing.assert_allclose(end.axial_force, E*H*eps)
        np.testing.assert_allclose(end.bending_moment, EI*kappa)
        np.testing.assert_allclose(end.equilibrated_stress, expected)
        opposite = results.line_shell_section(K, u, at=origin+L*t, toward=origin, layer=-layer)
        np.testing.assert_allclose(opposite.stress, end.stress)
        assert opposite.axial_force is None


def test_branch_probe_never_smooths_across_a_junction():
    # Independent axial strains on the three incident cells, two cell orientations.
    xy = np.array([[2., 1.], [2., 3.], [2., 0.], [3., 1.]])
    d = mesh.from_arrays(cells=np.array([[0, 3], [1, 0], [0, 2]]), coordinates=xy,
                         cell_type="interval", comm=MPI.COMM_SELF)
    u = fields.vector_unknown(d, name="U", dim=3)
    K = _stiffness(u)
    points = u.space.tabulate_dof_coordinates()[:, :2]
    a = u.value.x.array.reshape(-1, 3)
    strains = (.001, -.003, .007)
    for point, strain in zip(xy[1:], strains):
        match = np.linalg.norm(points-point, axis=1) < 1.e-12
        assert match.sum() == 1
        a[match, :2] = strain*(point-xy[0])
    for point, strain in zip(xy[1:], strains):
        end = results.line_shell_section(K, u, at=xy[0], toward=point, layer=0.)
        assert end.stress[0] == pytest.approx(E*strain)
    with pytest.raises(ValueError, match="incident"):
        results.line_shell_section(K, u, at=xy[0], toward=(0., 1.), layer=1.)
    with pytest.raises(ValueError, match="Layer"):
        results.line_shell_section(K, u, at=xy[0], toward=xy[1], layer=1.1)
    with pytest.raises(ValueError, match="axisymmetry"):
        results.line_shell_section(K, u, at=xy[0], toward=xy[1], layer=.5,
            load=operators.line_shell_load(u.test, traction=[0., 0.], axisymmetric=True))


def test_cylinder_projection_differs_from_endpoint_for_a_quadratic_radial_profile():
    radius = 1.8
    _, u = _line([(radius, 0.), (radius, L)], axisymmetric=True, reverse=True)
    z = u.space.tabulate_dof_coordinates()[:, 1]
    a = u.value.x.array.reshape(-1, 3)
    a[:, 0] = .002*z**2
    a[:, 2] = -.004*z
    K = _stiffness(u, axisymmetric=True)
    section = results.line_shell_section(K, u, at=(radius, 0.), toward=(radius, L), layer=0.)
    np.testing.assert_allclose(section.direct_stress, 0., atol=1.e-12)
    # The L2 projection of z^2 onto [1,z] is L*z - L^2/6.
    ref = -.002*L**2/(6*radius)*E/(1-NU**2)
    np.testing.assert_allclose(section.stress, [NU*ref, ref])
    np.testing.assert_allclose(np.array(section.gauss_stresses)[:, 1],
                               -6*ref*np.square(section.gauss_fractions))
    zero = results.line_shell_section(K, u, at=(radius, 0.), toward=(radius, L), layer=1.)
    assert zero.curvature == pytest.approx(.004)


@pytest.mark.skipif(MPI.COMM_WORLD.size != 2, reason="requires two ranks")
def test_parallel_section_on_both_sides_of_a_partition():
    comm = MPI.COMM_WORLD
    x = np.linspace(0., 2., 5)
    d = mesh.from_arrays(
        cells=np.column_stack((np.arange(4), np.arange(1, 5)))
        if comm.rank == 0 else np.empty((0, 2), np.int64),
        coordinates=np.column_stack((x, 0.*x)) if comm.rank == 0 else np.empty((0, 2)),
        cell_type="interval", comm=comm, ghost_mode="shared_facet")
    u = fields.vector_unknown(d, name="U", dim=3)
    K = _stiffness(u)
    F = operators.line_shell_load(u.test, traction=[0., 0.])
    x = u.space.tabulate_dof_coordinates()[:, 0]
    u.value.x.array[::3] = np.where(x > 1., .002, -.001)*(x-1.)
    for dst, strain in [(0., -.001), (2., .002)]:
        section = results.line_shell_section(K, u, at=(1., 0.), toward=(dst, 0.), layer=0., load=F)
        assert section.stress[0] == pytest.approx(E*strain)
        assert section.equilibrated_stress == pytest.approx(E*strain)
