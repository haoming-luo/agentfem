# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Parallel arithmetic is byte-identical; transport is detached and bounded."""
import ctypes
from types import SimpleNamespace
import numpy as np
import pytest

from agentfem.elements.body_auxiliary import auxiliary_callbacks, gather_callback
from agentfem.elements._hex_validity import _coordinate_edges


@pytest.mark.parametrize("workers", [1, 4])
def test_node_gather_preserves_order_and_rejects_bad_force_or_incidence(workers):
    body = pytest.importorskip("agentfem._body_pipeline")
    scatter = pytest.importorskip("agentfem._hex_native").scatter
    from agentfem.elements._hex_dolfinx_layout import _node_incidence

    pool = body.create_pool(workers)
    try:
        if not hasattr(pool, "_node_gather"):
            pytest.skip("Installed binary predates parallel node sums")
        rng = np.random.default_rng(1701)
        nodes = rng.integers(0, 2027, (8201, 8), dtype=np.int32)
        count = 2030  # includes isolated nodes
        forces = rng.normal(size=(*nodes.shape, 3))
        offsets, entries = _node_incidence(nodes, count)
        for extra in (None, rng.normal(size=forces.shape)):
            actual = pool._node_gather(forces, extra, offsets, entries)
            assert actual == scatter(forces, nodes, extra, count)
        bad = np.frombuffer(entries, dtype=np.int32).copy()
        bad[-1] = nodes.size
        with pytest.raises(ValueError):
            pool._node_gather(forces, None, offsets, bad.tobytes())
        # The final three nodes are empty. Removing one complete row still
        # describes a valid smaller output; a partial index must be rejected.
        assert pool._node_gather(forces, None, offsets[:-4], entries) == scatter(forces, nodes, None, count-1)
        with pytest.raises(ValueError):
            pool._node_gather(forces, None, offsets[:-1], entries)
        forces[-1, -1, 0] = np.nan
        with pytest.raises(ValueError, match="nonfinite"):
            pool._node_gather(forces, None, offsets, entries)
        forces[-1, -1, 0] = 1.
        assert pool._node_gather(forces, None, offsets, entries) == scatter(forces, nodes, None, count)
    finally:
        pool.close()


def test_kinetic_products_keep_owned_sums_and_fallback():
    body = pytest.importorskip("agentfem._body_pipeline")
    from agentfem import diagnostics
    from mpi4py import MPI

    rng = np.random.default_rng(75)
    n = 8193
    v = rng.normal(size=n + 3)
    v[n:] = np.nan  # ghost entries are never part of the reduction
    velocity = SimpleNamespace(x=SimpleNamespace(array=v), function_space=SimpleNamespace(
        mesh=SimpleNamespace(comm=MPI.COMM_SELF),
        dofmap=SimpleNamespace(index_map=SimpleNamespace(size_local=n), index_map_bs=1)))
    mass = rng.uniform(.5, 2., size=(2, n))
    pool = body.create_pool(3)
    try:
        if not hasattr(pool, "_kinetic_products"):
            pytest.skip("Installed binary predates kinetic products")
        for count in (1, 2):
            expected = tuple(.5 * float(np.sum(m * v[:n]**2)) for m in mass[:count])
            result = pool._kinetic_products(v[:n], *mass[:count])
            for item, m in zip(result, mass[:count], strict=True):
                assert item == (m * v[:n]**2).tobytes()
            assert diagnostics._kinetic_energies(velocity, *mass[:count], _executor=pool) == expected
        with pytest.raises(ValueError, match="matching"):
            pool._kinetic_products(v, mass[0])
        assert pool._kinetic_products(v, v) is None
        with np.errstate(over="raise"), pytest.raises(FloatingPointError):
            v[1] = 1e260
            diagnostics._kinetic_energies(velocity, *mass, _executor=pool)
        v[1] = 1.
    finally:
        pool.close()
    assert diagnostics._kinetic_energies(velocity, *mass, _executor=pool) == (
        diagnostics._kinetic_energies(velocity, *mass))


def inputs(n):
    rng = np.random.default_rng(703)
    geometry = SimpleNamespace(coordinates=rng.normal(size=(n,8,3)),
        average_gradient=rng.normal(scale=.05, size=(n,8,3)),
        reference_perturbation_radius=np.full(n, .7),
        lumped_mass=rng.uniform(.5, 2, (n,8)), volume=rng.uniform(.3, 1, n))
    return geometry, rng.normal(scale=.01, size=(n,8,3))


@pytest.mark.parametrize("n", [7, 8201])
def test_nodal_gradient_reuses_cell_admission(n):
    pytest.importorskip('agentfem._body_pipeline')
    geom, local = inputs(n)
    geom.reference_perturbation_radius[::2] = 0.
    geom.cell_nodes = np.arange(8*n, dtype=np.int32).reshape(n, 8) % 41
    nodal = local.reshape(-1, 3)[:41]
    kin, _ = auxiliary_callbacks(workers=3)
    expected = kin(geom, nodal[geom.cell_nodes])
    actual = kin(geom, nodal)
    for x, y in zip(actual, expected, strict=True):
        assert x.tobytes() == y.tobytes()
    geom.cell_nodes[-1, 5] = len(nodal)
    with pytest.raises(ValueError, match="outside nodal"):
        kin(geom, nodal)


@pytest.mark.parametrize("nodal", [False, True])
@pytest.mark.parametrize("n", [0, 13, 8201])
def test_joined_volume_reuses_gradient_and_exact_screen(n, nodal):
    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_GRADIENT_WITH_J"):
        pytest.skip("requires native gradient with volume")
    from agentfem._small_matrix import determinants_3x3
    geom, u = inputs(n)
    if n:
        # Two almost equal rows cause cancellation. The joined path has
        # to defer to exactly the same LU fallback as the standalone one.
        geom.average_gradient[-1] = 0.
        geom.average_gradient[-1, :3] = np.eye(3)
        u[-1] = 0.
        u[-1, :3] = [[0., 1., 0.], [1., 1.e-10, 0.], [0., 0., 0.]]
    if nodal:
        geom.cell_nodes = np.arange(8*n, dtype=np.int32).reshape(n, 8)
        u = u.reshape(8*n, 3)
    kin, _ = auxiliary_callbacks(workers=3)
    ref, screen = kin(geom, u)
    (f, mask), jacobian = kin._with_jacobian(geom, u)
    assert f.tobytes() == ref.tobytes()
    np.testing.assert_array_equal(mask, screen)
    np.testing.assert_array_equal(jacobian, determinants_3x3(ref))
    if n:
        assert jacobian[-1] == np.linalg.det(ref[-1])
        u.flat[-1] = np.inf
        with pytest.raises(ValueError, match="finite"):
            kin._with_jacobian(geom, u)


def test_hex_gradient_preserves_order_when_node_terms_cancel():
    pytest.importorskip("agentfem._body_pipeline")
    geom, u = inputs(31)
    # An associative reduction could silently lose the small terms.
    u[0, :, :] = 1.
    geom.average_gradient[0, :, 0] = [2.**54, 1., -2.**54, 1., .5, .5, .5, .5]
    expected = np.zeros((len(u), 3, 3))
    for node in range(8):
        expected += u[:, node, :, None] * geom.average_gradient[:, node, None, :]
    expected += np.eye(3)
    kin, _ = auxiliary_callbacks(workers=3)
    gradient, _ = kin(geom, u)
    assert gradient.tobytes() == expected.tobytes()


@pytest.mark.parametrize('n', [0, 7, 8201])
def test_auxiliary_parallel_is_exact_and_retains_reference(n):
    native = pytest.importorskip('agentfem._body_pipeline')
    geometry, u = inputs(n)
    # Call the unchanged serial arithmetic directly as an independent dispatch
    # oracle, rather than comparing two new implementations of the formula.
    library = ctypes.CDLL(native.__file__)
    real = np.ctypeslib.ndpointer(dtype=float, flags=('C_CONTIGUOUS', 'ALIGNED'))
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags=('C_CONTIGUOUS', 'ALIGNED'))
    gradient = library.hex_gradient
    gradient.argtypes = [ctypes.c_int, real, real, real, real, integer, real, integer]
    gradient.restype = None
    f = np.empty((n,3,3)); flags = np.empty(n, dtype=np.int32)
    edges = np.ascontiguousarray(_coordinate_edges(), dtype=np.int32)
    gradient(n, geometry.coordinates, u, geometry.average_gradient,
        geometry.reference_perturbation_radius, edges, f, flags)
    standalone = pytest.importorskip('agentfem._hex_native')
    affine = np.frombuffer(standalone.affine_screen(geometry.coordinates, u, f,
        geometry.reference_perturbation_radius, edges), dtype=np.uint8)
    flags = flags.astype(bool) | affine.astype(bool)
    coefficients = {name: np.full(n, value) for name, value in
        [('density', 2.), ('wave_speed', 3.), ('characteristic_length', .4),
         ('linear', .06), ('quadratic', 1.2)]}
    bulk = library.hex_bulk_response
    bulk.argtypes = [ctypes.c_int]+[real]*15+[integer]
    bulk.restype = None
    expected = [np.empty((n,8,3))]+[np.empty(n) for _ in range(4)]
    status = np.empty(n, dtype=np.int32)
    bulk(n, f, geometry.average_gradient, u, geometry.lumped_mass,
        geometry.volume, *coefficients.values(), *expected, status)
    assert not status.any()
    for workers in (1, 2, 4):
        kin, visc = auxiliary_callbacks(workers=workers)
        actual_f, actual_flags = kin(geometry, u)
        np.testing.assert_array_equal(actual_f, f)
        np.testing.assert_array_equal(actual_flags, flags.astype(bool))
        with pytest.raises(ValueError):
            actual_f.setflags(write=True)
        actual = visc(geometry, actual_f, u, coefficients,
                      lambda: pytest.fail('Unexpected reference fallback'))
        for name, value in zip(('internal_force', 'artificial_power', 'volumetric_rate',
                               'isotropic_stress', 'mass_scaled_damping_bound'), expected, strict=True):
            np.testing.assert_array_equal(getattr(actual, name), value)
            with pytest.raises(ValueError):
                getattr(actual, name).setflags(write=True)


@pytest.mark.parametrize('n', [0, 7, 8201])
def test_native_gather_is_exact_detached_and_reentrant(n):
    pytest.importorskip('agentfem._body_pipeline')
    rng = np.random.default_rng(912)
    nodes = rng.integers(0, 61, (n,8), dtype=np.int32)
    values = rng.normal(size=(61,3))
    expected = values[nodes].copy()
    for workers in (1, 4):
        gather = gather_callback(workers=workers)
        first = gather(values, nodes)
        np.testing.assert_array_equal(first, expected)
        second = gather(values+1, nodes)
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(second, expected+1)
        assert not np.shares_memory(first, second)
        with pytest.raises(ValueError):
            first.setflags(write=True)
        if n:
            bad = nodes.copy(); bad[-1,-1] = 61
            with pytest.raises(ValueError, match='outside'):
                gather(values, bad)
            bad[-1,-1] = -1
            with pytest.raises(ValueError, match='outside'):
                gather(values, bad)
        np.testing.assert_array_equal(first, expected)


def test_auxiliary_failure_contracts():
    native = pytest.importorskip('agentfem._body_pipeline')
    geometry, u = inputs(5)
    kin, visc = auxiliary_callbacks(workers=4)
    f, _ = kin(geometry, u)
    f = f.copy(); f[-1] = -np.eye(3)
    coefficients = {name: np.ones(5) for name in
                    ('density','wave_speed','characteristic_length','linear','quadratic')}
    sentinel = object()
    assert visc(geometry, f, u, coefficients, lambda: sentinel) is sentinel
    with pytest.raises(RuntimeError, match='reference rejected'):
        visc(geometry, f, u, coefficients,
             lambda: (_ for _ in ()).throw(RuntimeError('reference rejected')))
    for workers in (True, 0, 17, 2.5):
        with pytest.raises(ValueError, match='workers'):
            auxiliary_callbacks(workers=workers)
    for nodes in (np.zeros((1,8), dtype=np.int64), np.zeros((1,7), dtype=np.int32)):
        with pytest.raises(ValueError):
            native.auxiliary(2, (np.zeros((8,3)), nodes), 4)
    with pytest.raises(ValueError):
        native.auxiliary(2, (np.zeros((8,3), dtype=np.float32), np.zeros((1,8), dtype=np.int32)), 4)
    with pytest.raises(ValueError):
        native.auxiliary(99, (), 1)


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e5])
def test_edge_certificate_checks_the_whole_hex_not_only_its_mean(scale):
    import basix
    from agentfem.elements._hex_validity import require_positive_hex_jacobian
    from agentfem.elements._finite_uniform_hex import FiniteUniformHexBatch
    pytest.importorskip("agentfem._body_pipeline")

    # z = t*(1 + a*r*s). J at the centre is 1+a/4, at the top
    # corner 1+a. Both inversion and an unresolved corner must fall back.
    nodes = basix.cell.geometry(basix.CellType.hexahedron)
    x = np.tile(nodes, (4, 1, 1)) * scale
    cells = FiniteUniformHexBatch(x, density=1., hourglass_modulus=1., hourglass_scale=.1)
    geometry = SimpleNamespace(
        coordinates=x, average_gradient=cells.average_gradient, volume=cells.volume,
        reference_perturbation_radius=cells._reference_perturbation_radius,
        cell_nodes=np.arange(32, dtype=np.int32).reshape(4, 8),
    )
    u = np.zeros_like(x)
    u[:, 7, 2] = scale * np.array([1.2, -.65, -1.25, -1. + 1.e-14])
    kin, _ = auxiliary_callbacks(workers=2)
    for layout in (u, u.reshape(-1, 3)):
        f, flags = kin(geometry, layout)
        assert np.all(np.linalg.det(f) > 0)
        np.testing.assert_array_equal(flags, [True, True, False, False])
    assert np.all(require_positive_hex_jacobian((x+u)[:2]) > 0)
    for i in (2, 3):
        with pytest.raises(ValueError, match="inverted or near-singular"):
            require_positive_hex_jacobian((x+u)[i:i+1])


def test_motion_margin_rejects_fold_then_retries_and_changes_mesh(monkeypatch):
    import basix
    from dataclasses import replace
    from agentfem.elements._finite_uniform_hex import FiniteUniformHexBatch
    from agentfem.elements.explicit_execution import ExplicitHexGeometry, prepare_kernel_kinematics
    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_GRADIENT_WITH_MARGIN"):
        pytest.skip("Installed binary predates motion certificates")
    dispatch = native.auxiliary
    hits = []

    def measure(op, arrays, *args):
        raw = dispatch(op, arrays, *args)
        if op == native._GRADIENT_WITH_MARGIN:
            standalone = pytest.importorskip("agentfem._hex_native")
            assert len(raw) == (5 if len(arrays) == 8 else 6)
            assert raw[-1] == standalone.orientation_screen(np.frombuffer(raw[0]))
            hits.append(np.count_nonzero(np.frombuffer(raw[1], dtype=np.int32) == 2))
            if len(arrays) == 8:
                for index in (6, 7):
                    short = list(arrays)
                    short[index] = short[index][:-1]
                    with pytest.raises(ValueError, match="anchor lengths"):
                        dispatch(op, tuple(short), *args)
        return raw

    monkeypatch.setattr(native, "auxiliary", measure)
    n = 8192
    x = np.tile(basix.cell.geometry(basix.CellType.hexahedron), (n, 1, 1))
    cells = FiniteUniformHexBatch(x, density=1., hourglass_modulus=1., hourglass_scale=.1)
    geom = ExplicitHexGeometry(cells.average_gradient, cells.hourglass_modes, cells.volume,
        cells.hourglass_coefficient, cells.coordinates, cells._reference_perturbation_radius,
        cells.lumped_mass, np.arange(n*8, dtype=np.int32).reshape(n, 8))
    kin, _ = auxiliary_callbacks(workers=3)
    kernel = SimpleNamespace(nodal_damping=True, prepare_kinematics=kin)
    owner = SimpleNamespace()

    def evaluate(layout, displacement):
        return prepare_kernel_kinematics(kernel, layout, displacement.reshape(-1, 3),
                                         _owner=owner, _with_jacobian=True)

    u = np.zeros_like(x)
    u[::2] = x[::2] @ (np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])-np.eye(3))
    evaluate(geom, u)
    anchor = owner._hex_anchor
    assert np.all(np.frombuffer(anchor[2]) > 0)
    moved = u + np.random.default_rng(135).uniform(-.0001, .0001, u.shape)
    (expected, _), jac = kin._with_jacobian(geom, moved.reshape(-1, 3))
    actual, j = evaluate(geom, moved)
    assert owner._hex_anchor is anchor
    assert actual.tobytes() == expected.tobytes() and j.tobytes() == jac.tobytes()
    bad = moved.copy()
    bad[-1, 7, 2] -= 1.25  # positive mean J, negative corner
    with pytest.raises(ValueError, match="inverted or near-singular"):
        evaluate(geom, bad)
    assert evaluate(geom, moved)[0].tobytes() == actual.tobytes()
    changed = replace(geom)
    evaluate(changed, moved)
    assert owner._hex_anchor[0] is changed
    evaluate(changed, moved+3.)  # all points outside the anchor
    assert owner._hex_anchor is None
    assert hits == [0, n, n-1, n, 0, 0]
    partial = np.frombuffer(b"padding!" + moved.tobytes(), offset=8).reshape(moved.shape)
    assert evaluate(geom, partial)[0].tobytes() == actual.tobytes()
    assert owner._hex_anchor is None and len(hits) == 6


def test_joined_orientation_keeps_lu_for_rotations_and_rejects_reflections():
    from agentfem.constitutive.material_array_batch import _AdmittedGradient

    f = np.array([np.eye(3), [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    proof = _AdmittedGradient._from_native_batch(f.tobytes(), bytes([1, 0]))
    assert proof.matches(proof.view()) and not proof.matches(f)
    with pytest.raises(ValueError, match="one orientation"):
        _AdmittedGradient._from_native_batch(f.tobytes(), bytes([1]))
    with pytest.raises(TypeError, match="immutable"):
        _AdmittedGradient._from_native_batch(bytearray(f.tobytes()), bytes([1, 0]))
    f[1, 2, 2] = -1.
    with pytest.raises(ValueError, match="positive determinant"):
        _AdmittedGradient._from_native_batch(f.tobytes(), bytes([1, 0]))


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e5])
def test_motion_near_reuse_bound_matches_bernstein(scale):
    import basix
    from agentfem.elements._hex_validity import (
        reference_perturbation_radius, require_positive_hex_jacobian,
    )
    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_GRADIENT_WITH_MARGIN"):
        pytest.skip("Installed binary predates motion certificates")
    n = 127
    rng = np.random.default_rng(727)
    cube = basix.cell.geometry(basix.CellType.hexahedron)
    x = np.tile(cube * scale, (n, 1, 1))
    old = rng.uniform(-.002, .002, x.shape) * scale
    old[::2] += x[::2] @ np.array([[-1., -1., 0.], [1., -1., 0.], [0., 0., 0.]])
    data = ((x/scale-.5)/(2.*scale), reference_perturbation_radius(x),
            np.ascontiguousarray(_coordinate_edges(), dtype=np.int32),
            np.arange(n*8, dtype=np.int32).reshape(n, 8))

    def evaluate(u, *anchor):
        return native.auxiliary(native._GRADIENT_WITH_MARGIN,
                                (x, u.reshape(-1, 3), *data, *anchor), 1, None)

    margin = np.frombuffer(evaluate(old)[4])
    assert np.all(margin > 0.)
    moved = old + rng.choice([-1., 1.], x.shape) * (.999 * margin[:, None, None] / 8.)
    fast = evaluate(moved, old.ravel(), margin)
    assert np.all(np.frombuffer(fast[1], dtype=np.int32) == 2)
    assert fast[0] == evaluate(moved)[0]
    assert np.all(require_positive_hex_jacobian(x + moved) > 0.)


def test_distorted_hex_certificates_match_independent_bernstein_bounds():
    import basix
    from agentfem.elements._hex_validity import require_positive_hex_jacobian
    pytest.importorskip("agentfem._body_pipeline")
    n = 2049
    x = np.tile(basix.cell.geometry(basix.CellType.hexahedron), (n, 1, 1))
    rng = np.random.default_rng(6108)
    u = rng.normal(size=x.shape) * np.linspace(.01, .5, n)[:, None, None]
    # Force the edge screen on non-affine cells, including folded ones.
    geometry = SimpleNamespace(
        coordinates=x, volume=np.ones(n), average_gradient=(x-.5)/2.,
        reference_perturbation_radius=np.full(n, 1.e-14),
        cell_nodes=np.arange(8*n, dtype=np.int32).reshape(n, 8),
    )
    kin, _ = auxiliary_callbacks(workers=3)
    _, certified = kin(geometry, u)
    assert 0 < certified.sum() < n
    np.testing.assert_array_equal(kin(geometry, u.reshape(-1, 3))[1], certified)
    assert np.all(require_positive_hex_jacobian((x+u)[certified]) > 0)


def test_gather_provider_cannot_retain_solver_storage():
    from dataclasses import replace
    from agentfem import elements
    from test_response_material_step import contact_step
    pytest.importorskip('agentfem._body_pipeline')
    kernel = elements.explicit_hex_kernel(backend='native', cell_workers=2)
    observed = []
    original = kernel.gather_cell_vectors
    def gather(values, nodes):
        observed.append((values, nodes))
        with pytest.raises(ValueError):
            values.setflags(write=True)
        with pytest.raises(ValueError):
            nodes.setflags(write=True)
        return original(values, nodes)
    step = contact_step(execution_kernel=replace(kernel, gather_cell_vectors=gather))
    step.run(until_step=1)
    retained = observed[-1][0]
    old = retained.copy()
    step.run(until_step=2)
    np.testing.assert_array_equal(retained, old)


def test_fused_affine_screen_recovers_thin_cell_rotations_without_admitting_reflection():
    import basix
    from agentfem import elements
    from agentfem.elements._finite_uniform_hex import FiniteUniformHexBatch
    from agentfem.elements._hex_validity import admits_reference_perturbation
    from agentfem.elements.explicit_execution import prepare_kernel_kinematics
    pytest.importorskip('agentfem._body_pipeline')
    x = np.tile(basix.cell.geometry(basix.CellType.hexahedron)*[2., 1., .05], (3,1,1))
    cells = FiniteUniformHexBatch(x, density=1., hourglass_modulus=1., hourglass_scale=.1)
    geometry = elements.ExplicitHexGeometry(cells.average_gradient, cells.hourglass_modes,
        cells.volume, cells.hourglass_coefficient, cells.coordinates,
        cells._reference_perturbation_radius, cells.lumped_mass)
    f = np.tile(np.eye(3), (3,1,1))
    f[0,0,1] = .2
    c, s = np.cos(.2), np.sin(.2)
    f[1] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    f[2,0,0] = -1
    u = x @ (f-np.eye(3)).swapaxes(1,2)
    assert not admits_reference_perturbation(x, u, geometry.reference_perturbation_radius).any()
    kernel = elements.explicit_hex_kernel(backend='native', cell_workers=4)
    actual, flags = kernel.prepare_kinematics(geometry, u)
    # Thin-cell gradients scale as 1/thickness; the analytical affine map is
    # compared at the arithmetic's cancellation scale, not a fixed unit-cube ulp.
    tolerance = 32*np.finfo(float).eps*np.max(np.abs(u))*np.max(np.abs(cells.average_gradient))
    np.testing.assert_allclose(actual, f, rtol=0, atol=tolerance)
    np.testing.assert_array_equal(flags, [True, True, False])
    with pytest.raises(ValueError):
        prepare_kernel_kinematics(kernel, geometry, u)


@pytest.mark.parametrize("workers", [1, 4])
def test_bulk_columns_follow_policy_and_recover_after_failure(workers):
    native = pytest.importorskip("agentfem._body_pipeline")
    from agentfem.elements._bulk_viscosity_policy import BulkViscosityPolicy
    from agentfem.elements.explicit_execution import _viscosity_coefficients

    pool = native.create_pool(workers)
    try:
        if not hasattr(pool, "_bulk_columns"):
            pytest.skip("Installed binary predates parallel bulk columns")
        n = 8195
        jacobian = np.geomspace(.125, 8., n)
        policy = BulkViscosityPolicy(2.7, 5100., .032)

        def evaluate(rule, j, executor=pool):
            return _viscosity_coefficients(rule, n, {}, executor=executor, jacobian=j)

        expected = evaluate(policy, jacobian, None)
        actual = evaluate(policy, jacobian)
        for key, values in actual.items():
            assert not values.flags.writeable
            np.testing.assert_allclose(values, expected[key], rtol=2.e-15, atol=0.)
        for bad in (np.nan, 0., -1., np.inf):
            jacobian[-1] = bad
            with pytest.raises(ValueError, match="positive finite Jacobians"):
                evaluate(policy, jacobian)
        assert actual["density"][-1] == 2.7 / 8.
        jacobian[-1] = 8.
        with pytest.raises(ValueError, match="float64"):
            pool._bulk_columns(jacobian.astype(np.float32), 1., 2.)
        np.testing.assert_array_equal(evaluate(policy, jacobian)["density"], actual["density"])

        class Custom(BulkViscosityPolicy):
            def options(self, j):
                return {**super().options(j), "density": 7.}

        np.testing.assert_array_equal(evaluate(Custom(1., 1., 1.), jacobian)["density"], 7.)
        np.testing.assert_array_equal(evaluate(policy, jacobian[::-1])["density"], actual["density"][::-1])
    finally:
        pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        evaluate(policy, jacobian)
