# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent integration, orientation and stability controls for resident solids."""

from itertools import product

import numpy as np
import pytest

from agentfem.elements._local_assembly import NodalSum
from agentfem.elements._resident_elements import _geometry, bind_elements


def _box(nx=1):
    return np.array([(i, j, k) for k, j, i in product(range(2), range(2), range(nx+1))],
                    dtype=float)


def _patch(width):
    if width == 4:
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                        [0., 0., 1.], [1., 1., 1.]])
        cells = [[0, 1, 2, 3], [1, 2, 3, 4]]
    else:
        xyz = _box(2)
        cells = [[0, 1, 3, 4, 6, 7, 9, 10], [1, 2, 4, 5, 7, 8, 10, 11]]
    xyz += np.random.default_rng(27).uniform(-.09, .09, xyz.shape)
    return xyz, np.array(cells, dtype=np.int32)


def _rule(x):
    """Independent scalar integration in physical coordinates or [-1,1]^3."""
    if len(x) == 4:
        matrix = np.column_stack((np.ones(4), x))
        yield np.full(4, .25), np.linalg.inv(matrix)[1:].T, np.linalg.det(matrix) / 6.
        return
    signs = 2 * _box() - 1
    for p in product((-1 / np.sqrt(3.), 1 / np.sqrt(3.)), repeat=3):
        terms = 1 + signs * p
        shape = terms.prod(axis=1) / 8
        derivative = shape[:, None] * signs / terms
        jac = derivative.T @ x
        yield shape, np.linalg.solve(jac, derivative.T).T, np.linalg.det(jac)


def _reference(xyz, cells, rho, u, stress):
    mass = np.zeros(len(xyz))
    strains, local, weights = [], [], []
    for nodes, density in zip(cells, rho, strict=True):
        force = np.zeros((len(nodes), 3))
        for shape, gradient, weight in _rule(xyz[nodes]):
            assert weight > 0.
            mass[nodes] += density * weight * shape
            du = gradient.T @ u[nodes]
            force += weight * (stress[len(strains)] @ gradient.T).T
            strains.append(.5 * (du + du.T))
            weights.append(weight)
        local.extend(force)
    return mass, np.array(strains), np.array(local), np.array(weights)


@pytest.fixture(params=["numpy", "torch-cpu", "cuda"])
def backend(request):
    if request.param == "numpy":
        return np, np.copy, np.asarray
    torch = pytest.importorskip("torch")
    device = "cpu" if request.param == "torch-cpu" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    return torch, lambda x: torch.tensor(x, device=device), lambda x: x.cpu().numpy()


@pytest.mark.parametrize("width", [4, 8])
def test_distorted_patch_against_scalar_quadrature(backend, width):
    xp, upload, host = backend
    xyz, cells = _patch(width)
    rho = np.array([3.5, .75])
    op = bind_elements(xyz, cells, rho, xp, upload)
    assert op.npoints == (2 if width == 4 else 16)
    np.testing.assert_array_equal(op.incidence, cells.ravel())
    assert op.incidence.dtype == np.int64
    assert not op.mass.flags.writeable and not op.incidence.flags.writeable
    rng = np.random.default_rng(102)
    u = rng.normal(scale=.01, size=xyz.shape)
    raw = rng.normal(size=(op.npoints, 3, 3))
    stress = raw + raw.swapaxes(1, 2)
    mass, strain, local, weights = _reference(xyz, cells, rho, u, stress)
    actual, ok = op.strain(upload(u))
    force = op.force(upload(stress))
    assert ok.ndim == 0 and ok.dtype == (bool if xp is np else xp.bool) and bool(ok)
    if xp is not np:
        assert ok.device == actual.device == force.device == op.gradient.device
    np.testing.assert_allclose(op.mass, mass, rtol=5.e-14)
    np.testing.assert_allclose(host(op.volume).ravel(), weights, rtol=5.e-14)
    np.testing.assert_allclose(host(actual), strain, rtol=5.e-13, atol=2.e-14)
    np.testing.assert_allclose(host(force), local, rtol=5.e-13, atol=2.e-14)

    reference = np.zeros_like(xyz)
    np.add.at(reference, cells.ravel(), local)
    assembled = host(NodalSum(xp, upload, op.incidence, len(xyz))(force))
    np.testing.assert_allclose(assembled, reference, rtol=5.e-13, atol=2.e-14)
    np.testing.assert_allclose(assembled.sum(axis=0), 0., atol=2.e-14)
    np.testing.assert_allclose(np.cross(xyz, assembled).sum(axis=0), 0., atol=2.e-14)
    work = weights @ (stress * strain).sum(axis=(1, 2))
    np.testing.assert_allclose((assembled * u).sum(), work, atol=2.e-14)

    # Invalid candidates stay on the same device and cannot poison the plan.
    for invalid in (-1.1 * xyz, np.full_like(xyz, np.nan)):
        _, ok = op.strain(upload(invalid))
        assert not bool(ok)
    np.testing.assert_array_equal(host(op.strain(upload(u))[0]), host(actual))


@pytest.mark.parametrize("width", [4, 8])
def test_affine_rigid_and_frozen_inputs(width):
    xyz, cells = _patch(width)
    rho = np.array([1., 2.])
    op = bind_elements(xyz, cells, rho, np, np.copy)
    original = xyz.copy()
    incidence = cells.ravel().copy()
    xyz.fill(np.nan)
    cells.fill(-1)
    rho.fill(-1.)
    np.testing.assert_array_equal(op.incidence, incidence)
    spin = np.array([[0., .02, .01], [-.02, 0., -.005], [-.01, .005, 0.]])
    for gradient in (np.zeros((3, 3)), spin, spin + np.diag([.01, -.02, .025])):
        u = original @ gradient.T + [2., -3., 4.]
        strain, ok = op.strain(u)
        assert ok
        expected = np.broadcast_to(.5 * (gradient + gradient.T), strain.shape)
        np.testing.assert_allclose(strain, expected, atol=5.e-15)


@pytest.mark.parametrize("width", [4, 8])
def test_energy_gradient_six_rigid_modes_and_mass_scaled_bound(width):
    xyz, cells = _patch(width)
    rho = np.array([.7, 2.3])
    op = bind_elements(xyz, cells, rho, np, np.copy)
    scatter = NodalSum(np, np.copy, op.incidence, len(xyz))
    lame, mu = 31., 13.

    def evaluate(u):
        e, ok = op.strain(u)
        assert ok
        stress = lame * np.trace(e, axis1=1, axis2=2)[:, None, None] * np.eye(3) + 2 * mu * e
        force = scatter(op.force(stress))
        energy = .5 * np.sum(op.volume * stress * e)
        return force, energy

    rng = np.random.default_rng(28)
    u, direction = rng.normal(scale=.006, size=(2, *xyz.shape))
    f, energy = evaluate(u)
    assert 0 < energy == pytest.approx(.5 * np.sum(f * u), rel=1.e-13, abs=0.)
    diff = (evaluate(u + direction)[1] - evaluate(u - direction)[1]) / 2.
    np.testing.assert_allclose(diff, np.sum(f * direction), atol=1.e-14)

    # Six rigid modes only. Extra zero-energy modes would expose a reduced
    # integration or packing error. Bound the actual assembled eigenproblem.
    h = .001
    k = np.column_stack([evaluate(h * col.reshape(xyz.shape))[0].ravel() / h
                         for col in np.eye(xyz.size)])
    np.testing.assert_allclose(k, k.T, atol=2.e-13)
    roots = np.sqrt(np.repeat(op.mass, 3))
    spectrum = np.linalg.eigvalsh(k / np.outer(roots, roots))
    assert np.max(np.abs(spectrum[:6])) < 1.e-12 * spectrum[-1]
    assert spectrum[6] > 1.e-6 * spectrum[-1]
    assert spectrum[-1] <= op.stiffness_factor * (3 * lame + 2 * mu)
    scaled = bind_elements(3 * xyz, cells, 2 * rho, np, np.copy)
    np.testing.assert_allclose(scaled.mass, 54 * op.mass, rtol=2.e-14)
    assert scaled.stiffness_factor == pytest.approx(op.stiffness_factor / 18, rel=2.e-14)


def test_tet4_matches_original_contraction_and_time_bound():
    xyz, cells = _patch(4)
    rho = 7.2
    op = bind_elements(xyz, cells, rho, np, np.copy)
    gradient, volume, mass = _geometry(xyz, cells, rho)
    u = np.random.default_rng(12).normal(scale=.01, size=xyz.shape)
    du = u[cells].swapaxes(1, 2) @ gradient
    expected = .5 * (du + du.swapaxes(1, 2))
    np.testing.assert_array_equal(op.mass, mass)
    np.testing.assert_array_equal(op.strain(u)[0], expected)
    stress = 21. * expected
    force = volume[:, None, None] * (gradient @ stress.swapaxes(1, 2))
    np.testing.assert_array_equal(op.force(stress), force.reshape(-1, 3))
    assert op.stiffness_factor == 4 * (gradient**2).sum(axis=(1, 2)).max() / rho


def test_hex_corner_inversion_is_invisible_at_all_eight_gauss_points(backend):
    xp, upload, _ = backend
    xyz = _box()
    cells = np.arange(8)[None]
    u = np.zeros_like(xyz)
    u[-1] = -.34
    # Displacement is -.34 xyz in every component. det F at (1,1,1) is -.02.
    assert min(w for _, _, w in _rule(xyz + u)) > 0.
    assert max(np.linalg.norm(g.T @ u) for _, g, _ in _rule(xyz)) < 1.
    with pytest.raises(ValueError, match="inverted"):
        bind_elements(xyz + u, cells, 1., xp, upload)
    op = bind_elements(xyz, cells, 1., xp, upload)
    assert not bool(op.strain(upload(u))[1])
    assert bool(op.strain(upload(.01 * u))[1])


@pytest.mark.parametrize("width", [4, 8])
def test_reject_invalid_geometry_density_and_fields_before_use(width):
    xyz, cells = _patch(width)
    invalid = [(xyz.astype(complex), cells), (xyz[:, :2], cells),
               (xyz, cells.astype(float)), (xyz, cells[:0]), (xyz, cells[:, :-1]),
               (xyz, cells - 1), (xyz, cells + 1), (xyz, np.zeros_like(cells)),
               (xyz * [-1., 1., 1.], cells), (xyz * [1., 1., 0.], cells),
               (np.vstack((xyz, [0., 0., 0.])), cells), (np.full_like(xyz, np.inf), cells)]
    for x, c in invalid:
        with pytest.raises(ValueError):
            bind_elements(x, c, 1., np, np.copy)
    for rho in (True, 1.j, 0., 1.e-315, -1., np.nan, np.inf, [1., 0.], [1.], [[1.], [1.]]):
        with pytest.raises(ValueError):
            bind_elements(xyz, cells, rho, np, np.copy)
    op = bind_elements(xyz, cells, 1., np, np.copy)
    with pytest.raises(ValueError, match="FP64"):
        op.strain(xyz.astype(np.float32))
    with pytest.raises(ValueError, match="shape"):
        op.force(np.ones((op.npoints - 1, 3, 3)))


def test_dolfinx_hex8_order_matches_analytic_tractions_and_lumped_mass():
    from dolfinx import fem, mesh
    from mpi4py import MPI
    from agentfem.elements._hex_dolfinx_layout import prepare_layout

    # An asymmetric cuboid with interior, face, edge and corner nodes.
    lengths = np.array([3., .5, 1.])
    divisions = np.array([3, 2, 2])
    domain = mesh.create_box(MPI.COMM_SELF, [np.zeros(3), lengths], divisions,
                             cell_type=mesh.CellType.hexahedron)
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    cells, _, _ = prepare_layout(fem.Function(space), chunk_size=3)
    xyz = space.tabulate_dof_coordinates()
    op = bind_elements(xyz, cells, 2.7, np, np.copy)
    sigma = np.array([[2., .7, -.8], [.7, 3., .9], [-.8, .9, 5.]])
    local = op.force(np.broadcast_to(sigma, (op.npoints, 3, 3)))
    actual = NodalSum(np, np.copy, op.incidence, len(xyz))(local)

    normals = np.isclose(xyz, lengths).astype(float) - np.isclose(xyz, 0.)
    span = lengths / divisions * (1. - .5 * abs(normals))
    weights = span.prod(axis=1)
    expected = (normals * (weights[:, None] / span)) @ sigma.T
    np.testing.assert_allclose(op.mass, 2.7 * weights, rtol=5.e-14)
    np.testing.assert_allclose(actual, expected, atol=5.e-14, rtol=5.e-14)


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e6])
def test_hex_scale_covariance_and_near_singular_reference_rejection(scale):
    xyz = _box()
    cells = np.arange(8)[None]
    mapping = np.array([[1., .17, .1], [.02, 2., .03], [.05, .07, .01]])
    mapped = scale * (xyz @ mapping.T + [1., -2., 3.])
    op = bind_elements(mapped, cells, 1., np, np.copy)
    strain, ok = op.strain(.01 * mapped)
    assert ok
    np.testing.assert_allclose(strain, np.broadcast_to(.01 * np.eye(3), strain.shape),
                               atol=2.e-14)
    singular = np.array([[1., 1., 0.], [1., 1. + 1.e-14, 0.], [0., 0., 1.]])
    with pytest.raises(ValueError, match="near-singular"):
        bind_elements(scale * (xyz @ singular), cells, 1., np, np.copy)
