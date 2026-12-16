# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional kernels retain arithmetic order, rejection and reference fallbacks."""
import numpy as np
import pytest

native=pytest.importorskip('agentfem._hex_native')


@pytest.mark.parametrize("axis", range(3))
def test_trace_shift_budget_and_all_current_coordinates(axis):
    for count in range(1, 10):
        ref = np.zeros((count, 3))
        u = np.full_like(ref, 2.)
        u[:, axis] = -1.
        assert native.bounded_shift(u, ref, axis, 1.)
        assert native._bounded_motion(u, axis, 1.)
        transverse = (axis + 1) % 3
        for i in range(count):
            u[i, axis] = np.nextafter(-1., -np.inf)
            assert not native.bounded_shift(u, ref, axis, 1.)
            assert not native._bounded_motion(u, axis, 1.)
            u[i, axis] = -1.
            u[i, transverse] = np.nan
            assert not native._bounded_motion(u, axis, 1.)
            u[i, transverse] = np.finfo(float).max
            assert not native._bounded_motion(u, axis, 1.)
            assert native.bounded_shift(u, ref, axis, 1.)
            ref[i, transverse] = np.nan
            assert not native.bounded_shift(u, ref, axis, 1.)
            ref[i, transverse] = np.finfo(float).max
            assert not native.bounded_shift(u, ref, axis, 1.)
            ref[i, transverse], u[i, transverse] = 0., 2.


def test_finite_snapshot_owns_exact_bits_and_rejects_partial_copies():
    storage = bytearray(8*4099 + 1)
    x = np.frombuffer(storage, np.float64, offset=1)
    x[:4] = [-0., np.nextafter(0., 1.), np.finfo(float).max, -17.]
    saved = native.finite_snapshot(x)
    assert saved == x.tobytes()
    for invalid in (np.inf, -np.inf, np.nan):
        x[-1] = invalid
        assert native.finite_snapshot(x) is None
        assert not native.all_finite(x)
    assert np.frombuffer(saved, float)[-1] == 0.
    with pytest.raises(ValueError, match="float64"):
        native.finite_snapshot(x[:0].astype(np.float32))
    assert native.finite_snapshot(x[:0]) == b""


@pytest.mark.parametrize('dtype',[np.int32,np.int64])
@pytest.mark.parametrize('additional',[False,True])
def test_scatter_matches_bincount_bitwise(dtype,additional):
    rng=np.random.default_rng(90)
    nodes=rng.integers(0,99,size=(421,8),dtype=dtype)
    force=rng.normal(size=(421,8,3))
    extra=rng.normal(size=force.shape) if additional else None
    expected=np.empty((99,3))
    for i in range(3):
        weights=force.reshape(-1,3)[:,i]
        if extra is not None:weights=weights+extra.reshape(-1,3)[:,i]
        expected[:,i]=np.bincount(nodes.ravel(),weights=weights,minlength=99)
    result=np.frombuffer(native.scatter(force,nodes,extra,99),dtype=float).reshape(-1,3)
    np.testing.assert_array_equal(result,expected)
    assert result.tobytes()==expected.tobytes()


def test_scatter_refuses_indices_nonfinite_and_overflow():
    force=np.ones((2,3));ids=np.array([0,1],dtype=np.int32)
    for bad in (np.array([-1,1],dtype=np.int32),np.array([0,2],dtype=np.int32)):
        with pytest.raises(ValueError):native.scatter(force,bad,None,2)
    for bad in (np.full((2,3),np.nan),np.full((2,3),np.inf)):
        with pytest.raises(ValueError):native.scatter(bad,ids,None,2)
    with pytest.raises(ValueError):native.scatter(np.full((2,3),1e308),np.zeros(2,dtype=np.int32),None,1)


def test_orientation_matches_reference(monkeypatch):
    from agentfem import _orientation as module
    rng=np.random.default_rng(905)
    f=np.eye(3)+rng.normal(0,.25,(1701,3,3))
    f[::17]*=-1
    f[0,0,0]=np.nan;f[1,0,0]=np.inf;f[2]=0
    result=module.positive_finite_determinants(f)
    monkeypatch.setattr(module,'_native_orientation',None)
    expected=module.positive_finite_determinants(f)
    np.testing.assert_array_equal(result,expected)


def test_finite_bits_include_signed_nan_subnormal_and_unaligned():
    values=np.array([0.,-0.,1.,-1.,np.nextafter(0.,1.),np.finfo(float).max])
    assert native.all_finite(values)
    for value in (np.nan,-np.nan,np.inf,-np.inf):
        for at in (0,3,5):
            bad=values.copy();bad[at]=value
            assert not native.all_finite(bad)
    storage=b'x'+values.tobytes()
    assert native.all_finite(np.frombuffer(storage,offset=1,dtype=float))
    assert native.all_finite(np.empty(0))


@pytest.mark.parametrize('chunk',[1,31,4096])
def test_cell_work_retains_force_motion_conjugacy(monkeypatch,chunk):
    from agentfem.elements import _bulk_viscosity as module
    rng=np.random.default_rng(810)
    force=rng.normal(size=(1201,8,3))
    nodes=rng.integers(0,105,size=(1201,8),dtype=np.int32)
    motion=rng.normal(size=(105,3))
    result=module._cell_increment_work(force,nodes,motion,chunk_size=chunk)
    monkeypatch.setattr(module,'_native_cell_work',None)
    reference=module._cell_increment_work(force,nodes,motion,chunk_size=chunk)
    assert abs(result[0]-reference[0]) <= 8*np.finfo(float).eps*reference[1]
    np.testing.assert_allclose(result[1],reference[1],rtol=8*np.finfo(float).eps)


@pytest.mark.parametrize("width", [1, 7, 64, 1024])
def test_cell_work_preserves_pairwise_order_bitwise(width):
    rng = np.random.default_rng(218)
    nodes = rng.integers(0, 255, size=(1031, 8), dtype=np.int64)
    force = rng.normal(size=(1031, 8, 3))
    motion = rng.normal(size=(255, 3))
    values = (force * motion[nodes]).reshape(len(nodes), 24)

    def pairs(rows):
        while rows.shape[1] > 1:
            if rows.shape[1] % 2:
                rows = np.pad(rows, ((0, 0), (0, 1)))
            rows = rows[:, ::2] + rows[:, 1::2]
        return rows[:, 0]

    for actual, terms in zip(native.cell_work(force, nodes, motion, width),
                             (values, np.abs(values))):
        cell = pairs(terms)
        block = [pairs(cell[None, j:j+width])[0] for j in range(0, len(cell), width)]
        assert actual == np.asarray(block).tobytes()


def test_cell_work_refuses_invalid_indices_and_products():
    force=np.ones((1,8,3));nodes=np.zeros((1,8),dtype=np.int32);motion=np.ones((1,3))
    bad=nodes.copy();bad[0,0]=1
    with pytest.raises(ValueError):native.cell_work(force,bad,motion,32)
    badforce=force.copy();badforce[0,0,0]=np.nan
    with pytest.raises(ValueError):native.cell_work(badforce,nodes,motion,32)
    for scale in (np.inf, np.nan, 1e308):
        # Overflow in the absolute sum is invalid even if signed terms cancel.
        force[0, -1, :2] = [scale, -scale]
        with pytest.raises(ValueError):
            native.cell_work(force, nodes, motion, 32)
        with pytest.raises(ValueError):
            native.scatter(force, nodes, force, 1)


def test_parallel_work_keeps_blocks_and_joins_on_failure():
    from agentfem.elements._bulk_viscosity import _cell_increment_work
    pipeline = pytest.importorskip("agentfem._body_pipeline")
    pool = pipeline.create_pool(4)
    rng = np.random.default_rng(629)
    motion = rng.normal(size=(109, 3))
    nodes = rng.integers(0, len(motion), size=(8203, 8), dtype=np.int32)
    force = rng.normal(size=(*nodes.shape, 3))
    try:
        with pytest.raises(TypeError, match="native body executor"):
            _cell_increment_work(force, nodes, motion, _executor=object())
        assert _cell_increment_work(force, nodes, motion, _executor=pool) == (
            _cell_increment_work(force, nodes, motion))
        for width in (1, 83, 1024):
            assert pool.cell_work(force, nodes, motion, width) == native.cell_work(
                force, nodes, motion, width)
        broken = nodes.copy()
        broken[-1, -1] = -1
        with pytest.raises(ValueError):
            pool.cell_work(force, broken, motion, 1024)
        assert pool.cell_work(force, nodes, motion, 1024) == native.cell_work(
            force, nodes, motion, 1024)
    finally:
        pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.cell_work(force, nodes, motion, 1024)


def test_determinants_keep_reference_arithmetic_and_lu(monkeypatch):
    from agentfem import _small_matrix as module
    rng=np.random.default_rng(900)
    a=np.eye(3)+rng.normal(0,.15,(502,3,3))
    a[-2]=np.diag([1e-200,1e100,1e100])
    a[-1]=np.ones((3,3))
    actual=module.determinants_3x3(a)
    monkeypatch.setattr(module,'_native_determinants',None)
    expected=module.determinants_3x3(a)
    np.testing.assert_array_equal(actual,expected)
@pytest.mark.parametrize("scale", [0., 1.e-310, 1.e-200, 1., 1.e100, 1.e300])
def test_native_symmetric_stress_matches_reference_at_threshold(scale):
    native = pytest.importorskip("agentfem._hex_native")
    random = np.random.default_rng(4921).normal(size=(100, 3, 3))
    stress = scale * (random + random.transpose(0, 2, 1))
    def reference(values):
        tolerance = 1e-12*np.maximum(np.max(np.abs(values), axis=(1, 2)), np.finfo(float).tiny)
        return all(not np.any(np.abs(values[:, i,j]-values[:, j,i]) > tolerance)
                   for i,j in ((0,1),(0,2),(1,2)))
    for multiplier in (0., .999, 1., 1.001, 2.):
        sample = stress.copy()
        sample[0, 0, 1] += multiplier * 1e-12 * max(np.max(np.abs(stress[0])), np.finfo(float).tiny)
        assert native.symmetric_stress(sample) == reference(sample)
        unaligned = np.frombuffer(b"x" + sample.tobytes(), dtype=float, offset=1).reshape(sample.shape)
        assert native.symmetric_stress(unaligned) == reference(sample)
    assert native.symmetric_stress(np.empty((0,3,3)))
    for invalid in (np.nan, np.inf, -np.inf):
        sample = stress.copy()
        sample[0,0,0] = invalid
        assert not native.symmetric_stress(sample)
