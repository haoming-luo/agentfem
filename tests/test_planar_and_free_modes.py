# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks for planar elements, recovery and free spectra."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import (constitutive, dynamics, elements, fields, mechanics, mesh,
                      models, operators, results, studies)


def material():
    return constitutive.isotropic_elastic(young=300., poisson=.25, density=2.)


@pytest.mark.parametrize("mode", ["plane_stress", "plane_strain"])
def test_polygon_affine_patch(mode):
    grid = mesh.PolygonPatch.from_grid(
        axes=([0., .7, 2.], [0., .6, 1.]), cut=.28)
    test = mechanics.ConformingElasticity(study=studies.static_solid(
        dimension=2, assumption=mode), mesh=grid, material=material())
    test.fix(on=lambda x: np.isclose(x[0], 0.), components=(0,))
    test.fix(on=lambda x: np.isclose(x[1], 0.), components=(1,))
    test.pressure(-3., on=lambda x: np.isclose(x[0], 2.))
    result = test.solve_result()
    ux = .01 if mode == "plane_stress" else .01*(1-.25**2)
    uy = -.0025 if mode == "plane_stress" else -.0025*1.25
    u = test.displacement("polygon")
    expected = u.space.tabulate_dof_coordinates()[:, :2]*[ux, uy]
    np.testing.assert_allclose(u.value.x.array.reshape(-1, 2), expected, atol=1.e-13)
    np.testing.assert_allclose(result.quantity("reaction_force"), [-3., 0.], atol=1.e-12)
    assert result.quantity("strain_energy") == pytest.approx(3.*ux)
    np.testing.assert_allclose(test.polygon_stress(at=(2., 0.)), [3., 0., 0.], atol=1.e-12)
    pts, stress = test.polygon_stress()
    assert len(pts) == len(stress)
    assert np.max(abs(stress-[3., 0., 0.])) < 1.e-11


@pytest.mark.parametrize("n", [3, 4, 5, 7, 14])
def test_polygon_stiffness_has_only_rigid_nullspace(n):
    from agentfem.operators._polygon import _kinematics

    angle = 2*np.pi*np.arange(n)/n
    xy = np.column_stack((2*np.cos(angle)+.4*np.sin(angle), np.sin(angle)))
    _, area, B = _kinematics(xy, 6)
    K = np.einsum("q,qji,qjk->ik", area, B, B)
    assert area.sum() == pytest.approx(n*np.sin(2*np.pi/n))
    assert np.linalg.matrix_rank(K) == 2*n-3
    spin = np.column_stack((-xy[:, 1], xy[:, 0]))
    np.testing.assert_allclose(B@spin.ravel(), 0., atol=1.e-12)


def test_polygon_rejects_bad_topology_and_loads():
    a = np.arange(5)*2*np.pi/5
    p = np.column_stack((np.cos(a), np.sin(a)))
    for rows in [[[0, 2, 4, 1, 3]], [[0, 1, 2]], [[0, 1, 2, 3, 4]]*2]:
        with pytest.raises(ValueError):
            mesh.PolygonPatch(p, rows)
    gp = mesh.PolygonPatch(p, [[4, 3, 2, 1, 0]])
    test = mechanics.ConformingElasticity(study=studies.static_solid(
        dimension=2, assumption="plane_stress"), mesh=gp, material=material())
    with pytest.raises(ValueError, match="exterior"):
        test.pressure(1., on=lambda x: x[0] > 10.)


@pytest.mark.parametrize("integration", ["full", "selective"])
def test_plate_rigid_motion_and_rotary_inertia(integration):
    grid = mesh.rectangle((0., 0.), (2., 1.), (2, 2), cell_type="quadrilateral",
                          comm=MPI.COMM_SELF)
    q = fields.vector_unknown(grid, element=elements.quad8_plate_element())
    K = operators.reissner_mindlin_plate_operator(q.trial, q.test, bending_rigidity=4.,
        shear_rigidity=30., poisson=.28, integration=integration)
    M = operators.plate_mass_operator(q.trial, q.test, density=3., thickness=.5)
    from agentfem.backends._conforming import _matrix
    k, m = (_matrix(op).toarray() for op in (K, M))
    assert np.linalg.matrix_rank(k) == len(k)-3
    assert np.linalg.eigvalsh(m).min() > 0
    x = q.space.tabulate_dof_coordinates()
    r = np.column_stack((x[:, 0]+2*x[:, 1], np.ones(len(x)), np.full(len(x), 2.)))
    np.testing.assert_allclose(k@r.ravel(), 0., atol=1.e-11)
    from types import SimpleNamespace
    from agentfem.results._thin_structure import primary_fields
    q.value.x.array[:] = r.ravel()
    step = SimpleNamespace(system=SimpleNamespace(stiffness=K))
    disp, slopes = primary_fields(step, q.value)
    np.testing.assert_allclose(disp.x.array.reshape(-1, 3)[:, :2], 0.)
    np.testing.assert_allclose(slopes.x.array[1::2], 2.)
    for i, mass in enumerate([3., 3.*.5**2/12, 3.*.5**2/12]):
        assert m[i::3, i::3].sum() == pytest.approx(mass)


@pytest.mark.parametrize("dim", [2, 3])
def test_curved_gauss_recovery(dim):
    def mapping(x):
        y = x.copy()
        y[0] += .2*x[0]**2
        return y
    grid = mesh.mapped_grid(axes=([0., .5, 1.],)*dim, mapping=mapping,
        cell_type="hexahedron" if dim == 3 else "quadrilateral",
        geometry_degree=2, comm=MPI.COMM_SELF)
    X = ufl.SpatialCoordinate(grid)
    at = (1.2,)+(0.,)*(dim-1)
    y = results.sample_cell_vertices(X, at=at, extrapolate_degree=2)
    np.testing.assert_allclose(y, at, atol=1.e-12)
    f = constitutive.QuadratureField.create(grid, degree=4, name="x", value_shape=(dim,))
    f.assign(f.owned_physical_points.reshape(-1, dim))
    recovered = results.extrapolate_element_nodes(f, degree=2)
    np.testing.assert_allclose(recovered.owned_values, recovered.owned_coordinates, atol=1.e-12)
    direct = results.sample_cell_vertices(X[0]**3, at=at)
    a = results.sample_cell_vertices(X[0]**3, at=at, extrapolate_degree=2)
    assert abs(a-direct) > .01


@pytest.mark.parametrize("kind,count", [("plane_stress", 3), ("axisymmetric", 1), (None, 6)])
def test_free_modes(kind, count):
    dim = 2 if kind else 3
    grid = mesh.mapped_grid(axes=([1., 1.5, 2.],)*dim, comm=MPI.COMM_SELF,
        cell_type="quadrilateral" if kind else "hexahedron")
    study = studies.modal_solid(dimension=dim, assumption=kind)
    model = models.create(study=study, mesh=grid)
    u = model.field(fields.displacement(grid))
    mat = model.material(material())
    K = operators.elastic_stiffness(u, mat, study=study)
    M = model.mass(u)
    step = model.step(target=u, K=K, M=M, modes=3)
    opt = dict(method="interval", frequencies_hz=(0., 1000.), interval_selection="lowest",
               remove_rigid=True)
    modes = dynamics.search_modes(step, **opt)
    assert modes.metadata["rigid_count"] == count
    assert modes.frequencies.min() > 0
    from agentfem.backends._conforming import _matrix
    k, m = (_matrix(op).toarray() for op in (K, M))
    from scipy.linalg import eigh
    vals = eigh(k, m, eigvals_only=True)
    assert np.max(abs(vals[:count])) < 1.e-8
    np.testing.assert_allclose((2*np.pi*modes.frequencies)**2, vals[count:count+3])
    model.fix(u, location=lambda x: np.isclose(x[0], 1.))
    with pytest.raises(ValueError, match="free solid"):
        dynamics.search_modes(model.step(target=u, K=K, M=M, modes=3), **opt)


def test_plate_rejects_other_spaces_and_invalid_inertia():
    grid = mesh.rectangle((0., 0.), (1., 1.), (1, 1), cell_type="quadrilateral",
                          comm=MPI.COMM_SELF)
    q = fields.vector_unknown(grid, dim=3, degree=2)
    with pytest.raises(ValueError, match="quad8"):
        operators.plate_mass_operator(q.trial, q.test, density=2., thickness=.1)
    field = fields.vector_unknown(grid, element=elements.quad8_plate_element())
    with pytest.raises(ValueError, match="positive"):
        operators.plate_mass_operator(field.trial, field.test, density=2., thickness=0.)
    with pytest.raises(ValueError, match="selective"):
        operators.reissner_mindlin_plate_operator(field.trial, field.test, bending_rigidity=1.,
            shear_rigidity=3., poisson=.3, integration="reduced")
