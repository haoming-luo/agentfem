# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused execution preserves separately observable body and artificial damping."""
import ctypes

import numpy as np
import pytest


@pytest.fixture
def native():
    module = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(module, "run_damped_checked"):
        pytest.skip("requires the candidate damped dispatcher")
    return module


def test_bulk_columns_belong_to_the_kernel_not_a_state_or_callback():
    from agentfem.elements.explicit_execution import ExplicitHexBodyKernel, _viscosity_coefficients

    kernel = ExplicitHexBodyKernel(lambda: None, {"law": "test"})
    options = dict(density=np.ones(4), wave_speed=3., characteristic_length=np.ones(4),
                   linear=0., quadratic=1.)
    def columns(n=4):
        return _viscosity_coefficients(options, n, kernel._scalar_columns)

    old = columns()
    old["wave_speed"].shape = (2, 2)
    options["density"][0] = 2.
    options["linear"] = -0.
    current = columns()
    assert current["wave_speed"].base is old["wave_speed"].base
    assert current["wave_speed"].shape == (4,) and not current["wave_speed"].flags.writeable
    assert current["density"][0] == 2. and old["density"][0] == 1.
    assert np.signbit(current["linear"]).all() and not np.signbit(old["linear"]).any()
    options["wave_speed"] = -3.
    with pytest.raises(ValueError):
        columns()
    options.update(density=1., characteristic_length=1., wave_speed=6.)
    assert columns(0)["wave_speed"].shape == (0,)
    assert np.array_equal(columns(5)["wave_speed"], np.full(5, 6.))
    assert np.array_equal(columns(6)["wave_speed"], np.full(6, 6.))
    kernel.close()
    assert not kernel._scalar_columns


def test_replaced_callback_must_still_supply_independent_damping_force(monkeypatch):
    from types import SimpleNamespace
    from agentfem.elements import explicit_execution as impl
    from agentfem.elements._bulk_viscosity import _AssembledDamping

    n = 8192
    nodes = np.zeros((n, 8), dtype=np.int32)
    geometry = SimpleNamespace(volume=np.ones(n), cell_nodes=nodes,
                               lumped_mass=np.ones_like(nodes), _maximum_cell_node=0)
    motion = np.frombuffer(bytes(24), dtype=float).reshape(1, 3)
    options = dict(density=1., wave_speed=3., characteristic_length=1.,
                   linear=.1, quadratic=0.)

    def custom(selected, checked, layout, u, velocity, coefficients):
        return None, _AssembledDamping(np.zeros(n), np.zeros(n), (0., 0.))

    kernel = SimpleNamespace(evaluate_damped=custom, nodal_damping=True,
                             _assembled_damped=object(), _scalar_columns={})
    monkeypatch.setattr(impl, "prepare_kernel_response",
                        lambda *args, _evaluate, **kw: (None, _evaluate(None, None, geometry, motion)))
    with pytest.raises(TypeError, match="BulkViscosityResponse"):
        impl.prepare_kernel_damped_response(kernel, geometry, None, None, motion, None,
            nodal_velocity=motion, options=options, deformation_gradient_old=None,
            time=0., time_increment=1.e-6, _increment=motion)


def test_checked_damping_reowns_metadata_and_rechecks_changes(monkeypatch):
    from agentfem.elements import explicit_execution as impl
    from agentfem.elements._bulk_viscosity import BulkViscosityResponse

    def frozen(shape):
        return np.frombuffer(np.ones(shape).tobytes(), dtype=float).reshape(shape)

    response = BulkViscosityResponse(frozen((2, 8, 3)), *(frozen((2,)) for _ in range(4)))
    stamp = impl._array_stamp(response, 2, impl._VISCOSITY_FIELDS)
    object.__setattr__(response, "_transport_stamp", stamp)
    with monkeypatch.context() as patch:
        patch.setattr(impl, "_array", lambda *a: pytest.fail("duplicate full-array scan"))
        copy = impl._validated_kernel_viscosity(response, 2)
    assert np.shares_memory(copy.internal_force, response.internal_force)
    response.internal_force.shape = (2, 24)
    assert copy.internal_force.shape == (2, 8, 3)
    with pytest.raises(ValueError, match="shape"):
        impl._validated_kernel_viscosity(response, 2)
    response.internal_force.shape = (2, 8, 3)
    object.__setattr__(response, "artificial_power", np.array([-1., 0.]))
    with pytest.raises(ValueError, match="nonnegative"):
        impl._validated_kernel_viscosity(response, 2)
    object.__setattr__(response, "artificial_power", np.array([1., np.nan]))
    with pytest.raises(ValueError, match="finite"):
        impl._validated_kernel_viscosity(response, 2)


def inputs(n=37, *, rejected=False, ill_conditioned=False):
    rng = np.random.default_rng(517)
    f = np.tile(np.eye(3), (n, 1, 1))
    f[:, 0, 1] = .03
    if ill_conditioned:
        f[:, 0, 0] = 1e-12
    state = np.arange(n * 3, dtype=float).reshape(n, 3)
    nodes = np.arange(n * 8, dtype=np.int32).reshape(n, 8)
    v = rng.normal(size=(n * 8, 3))
    g = rng.normal(scale=.1, size=(n, 8, 3))
    body = (f, f, state, np.empty(0), rng.normal(size=(n, 8, 3)), g,
            rng.normal(size=(n, 8, 4)), np.ones(n), np.full(n, .1))
    damping = (v, nodes, np.ones((n, 8)), np.ones(n), np.full(n, 2.),
               np.full(n, .3), np.full(n, .06), np.full(n, 1.2))
    real = ctypes.POINTER(ctypes.c_double)
    abi = ctypes.CFUNCTYPE(None, ctypes.c_int, real, real, real, real,
                          ctypes.c_double, ctypes.c_double, real, real, real,
                          ctypes.POINTER(ctypes.c_int))

    def material(count, f0, f1, old, props, dt, rho, stress, new, work, status):
        old = np.ctypeslib.as_array(old, shape=(count * 3,)).reshape(count, 3)
        np.ctypeslib.as_array(stress, shape=(count * 9,))[:] = np.tile(np.eye(3), (count, 1, 1)).ravel()
        np.ctypeslib.as_array(new, shape=(count * 3,))[:] = (old + 1.).ravel()
        np.ctypeslib.as_array(work, shape=(count,))[:] = .2
        if rejected:
            np.ctypeslib.as_array(status, shape=(count,))[:] = (old[:, 0] % 2 == 0)

    function = abi(material)

    def repair(raw):
        selected = np.frombuffer(raw, dtype=np.int64)
        return np.tile(np.eye(3), (len(selected), 1, 1)), state[selected] + 1., np.full(len(selected), .2)
    return function, body, damping, repair


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("tile", [0, 7])
@pytest.mark.parametrize("rejected", [False, True])
def test_fused_body_damping_equals_separate_cells(native, workers, tile, rejected):
    function, body, damp, repair = inputs(rejected=rejected)
    address = ctypes.cast(function, ctypes.c_void_p).value
    executor = native.create_pool(workers) if workers > 1 else None
    try:
        before = [value.copy() for value in (*body, *damp)]
        reference = native.run_checked(address, body, .001, 1., workers, 3, 0, repair, executor, tile)
        old_bulk = native.auxiliary(1, (body[1], body[5], damp[0][damp[1]], damp[2], body[7], *damp[3:]), workers, executor)
        candidate = native.run_damped_checked(address, body, .001, 1., workers, 3, 0, repair, executor, tile, damp)
        assert candidate == (*reference, *old_bulk)
        for value, original in zip((*body, *damp), before, strict=True):
            np.testing.assert_array_equal(value, original)
    finally:
        if executor is not None:
            executor.close()


@pytest.mark.parametrize("tile", [0, 13])
@pytest.mark.parametrize("indices", [(256,), (233, 234, 235, 236, 237), (0, 124, 256)])
def test_sparse_repair_preserves_global_order_and_first_pass_errors(native, tile, indices):
    fn, body, damp, repair = inputs(n=257)
    selected = set(indices)

    @type(fn)
    def reject(*args):
        fn(*args)
        count, old, stress, status = args[0], args[3], args[7], args[-1]
        for i in range(count):
            if int(old[3*i]) // 3 in selected:
                status[i] = 1
                stress[9*i] = np.nan

    calls = []

    def recover(raw):
        calls.append(tuple(np.frombuffer(raw, dtype=np.int64)))
        return repair(raw)

    pool = native.create_pool(4)

    def run(callback):
        return native.run_damped_checked(ctypes.cast(callback, ctypes.c_void_p).value,
            body, .001, 1., 4, 3, 0, recover, pool, tile, damp)

    try:
        reference = run(fn)
        assert run(reject) == reference
        assert calls == [indices]
        # A rejected point must not hide errors in another cell, even when
        # its worker is reused for repair or idle during the second pass.
        for cell in (1, 255):
            node = damp[1][cell, 0]
            damp[1][cell, 0] = -1
            with pytest.raises(ValueError, match="inadmissible"):
                run(reject)
            damp[1][cell, 0] = node
        assert run(reject) == reference
    finally:
        pool.close()


def test_secant_preserves_work_increment_and_rate_and_replays_float_errors(native):
    from types import SimpleNamespace
    from agentfem.elements._bulk_viscosity_policy import _NodalSecant

    rng = np.random.default_rng(504)
    current, previous = rng.normal(size=(2, 8195))
    current[0], previous[0] = -0., 0.
    u = SimpleNamespace(x=SimpleNamespace(array=current))
    pool = native.create_pool(3)
    try:
        expected = _NodalSecant.evaluate(u, previous, 7.e-7, None)
        with np.errstate(under="ignore"):
            got = _NodalSecant.evaluate(u, previous, 7.e-7, pool)
        current[:] = 0.
        previous[:] = 0.
        for name in ("increment", "velocity"):
            a = getattr(got, name)
            assert a.tobytes() == getattr(expected, name).tobytes()
            assert not a.flags.writeable
        with pytest.raises(ValueError, match="matching"):
            pool._secant_fields(current, previous[:-1], .1)
        with pytest.raises(ValueError, match="positive"):
            pool._secant_fields(current, previous, 0.)
        current[-1] = np.finfo(float).max
        with np.errstate(over="raise", under="ignore"), pytest.raises(FloatingPointError):
            _NodalSecant.evaluate(u, previous, .1, pool)
        current[-1] = 1.
        assert _NodalSecant.evaluate(u, previous, .5, pool).velocity[-1] == 2.
    finally:
        pool.close()


@pytest.mark.parametrize("tile,rejected", [(0, False), (0, True), (37, True)])
def test_compact_work_matches_separate_force_and_independent_reduction(native, tile, rejected):
    from agentfem.elements._bulk_viscosity import _cell_increment_work, _finish_cell_work

    # Static and scheduled work groups, an odd tail and shared nodes.
    n = 9219 if tile else 2053
    fn, body, damp, repair = inputs(n=n, rejected=rejected)
    damp[1][:] %= 187
    nodal = (*body[:4], body[4].reshape(-1, 3), *body[5:])
    pool = native.create_pool(3)
    args = ctypes.cast(fn, ctypes.c_void_p).value, nodal, .001, 1., 3, 3, 0, repair, pool, tile
    # Deliberately unrelated to velocity: power times dt is not a work check.
    du = np.random.default_rng(543).normal(size=damp[0].shape)

    def run(increment):
        return native.run_nodal_damped_checked(*args, (*damp, increment))

    try:
        ref = native.run_nodal_damped_checked(*args, damp)
        with pytest.raises(ValueError, match="increment"):
            run(du)
        du.setflags(write=False)
        with pytest.raises(ValueError, match="increment"):
            run(du[:-1])
        bad = du.copy()
        bad[damp[1][-1, -1], 1] = np.nan
        bad.setflags(write=False)
        with pytest.raises(ValueError, match="inadmissible"):
            run(bad)
        got = run(du)
        assert got[:4] == ref[:4] and got[5] == ref[5] and got[7] == ref[7]
        assert got[6] is None and got[10:] == ref[10:]
        bulk = np.frombuffer(ref[6], float)
        assert got[4] == (np.frombuffer(ref[4], float) + bulk).tobytes()
        work = _finish_cell_work(*(np.frombuffer(got[i], float)[::native._DAMPED_WORK_BLOCK]
                                   for i in (8, 9)))
        assert work == _cell_increment_work(bulk.reshape(n, 8, 3), damp[1], du, _executor=pool)
        # One ill-conditioned cell switches the entire batch to reference damping.
        body[1][-1, 0, 0] = 1e-12
        fallback = run(du)
        assert np.flatnonzero(np.frombuffer(fallback[-1], np.int32)).tolist() == [n-1]
        assert fallback[:6] == native.run_nodal_damped_checked(*args, damp)[:6]
    finally:
        pool.close()


def test_viscosity_conditioning_keeps_explicit_fallback_status(native):
    function, body, damp, repair = inputs(ill_conditioned=True)
    output = native.run_damped_checked(ctypes.cast(function, ctypes.c_void_p).value,
        body, .001, 1., 1, 3, 0, repair, None, 0, damp)
    assert np.frombuffer(output[-1], dtype=np.int32).all()
    assert np.isnan(np.frombuffer(output[6], dtype=float)).all()
    assert np.isfinite(np.frombuffer(output[4], dtype=float)).all()


@pytest.mark.parametrize("tile", [0, 7])
@pytest.mark.parametrize("rejected", [False, True])
def test_nodal_body_matches_expanded_shared_nodes_and_repair(native, tile, rejected):
    fn, body, damp, repair = inputs(rejected=rejected)
    address = ctypes.cast(fn, ctypes.c_void_p).value
    damp[1][:] %= 43
    u = body[4].reshape(-1, 3)
    full = (*body[:4], u[damp[1]], *body[5:])
    nodal = (*body[:4], u, *body[5:])
    controls = (.001, 1., 3, 3, 0, repair, None, tile, damp)
    expected = native.run_damped_checked(address, full, *controls)
    assert native.run_nodal_damped_checked(address, nodal, *controls) == expected
    with pytest.raises(ValueError, match="layouts differ"):
        native.run_nodal_damped_checked(address, (*body[:4], u[:-1], *body[5:]), *controls)
    # Includes a rejected point on the repair pass.
    damp[1][0, 0] = -1
    with pytest.raises(ValueError):
        native.run_nodal_damped_checked(address, nodal, *controls)


@pytest.mark.parametrize("fault", ["node", "velocity", "mass", "repair"])
def test_damped_failure_publishes_no_response(native, fault):
    function, body, damp, repair = inputs(rejected=fault == "repair")
    if fault == "node":
        damp[1][0, 0] = len(damp[0])
    elif fault == "velocity":
        damp[0][0, 0] = np.nan
    elif fault == "mass":
        damp[2][0, 0] = 0.
    else:
        def repair(_):
            raise RuntimeError("injected exact repair failure")
    before = body[2].copy()
    with pytest.raises((ValueError, RuntimeError)):
        native.run_damped_checked(ctypes.cast(function, ctypes.c_void_p).value,
            body, .001, 1., 3, 3, 0, repair, None, 7, damp)
    np.testing.assert_array_equal(body[2], before)
