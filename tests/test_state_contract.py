from __future__ import annotations

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import state


def _space():
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 2)
    return fem.functionspace(domain, ("Lagrange", 1))


@pytest.mark.parametrize("fallback", [False, True])
def test_large_second_order_snapshot_is_detached_and_restores_all_fields(monkeypatch, fallback):
    from types import SimpleNamespace

    if fallback:
        monkeypatch.setattr(state, "_native_snapshot", None)
    fields = [SimpleNamespace(x=SimpleNamespace(array=np.arange(4099.) + j))
              for j in range(7)]
    obj = state.SecondOrderDynamicsState(*fields)
    record = obj.snapshot()
    for j, field in enumerate(fields):
        field.x.array.fill(-1.)
        assert list(record["fields"].values())[j][-1] == 4098. + j
    obj.restore(record)
    for j, field in enumerate(fields):
        np.testing.assert_array_equal(field.x.array, np.arange(4099.) + j)
    obj.a_next.x.array[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        obj.snapshot()


def test_private_immutable_savepoint_can_restore_after_field_failure():
    pytest.importorskip("agentfem._hex_native")
    from agentfem._resident_field_records import _freeze

    domain = mesh.create_unit_interval(MPI.COMM_SELF, 4099)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    source = np.arange(u.x.array.size, dtype=float)
    u.x.array[:] = source
    with pytest.raises(RuntimeError, match="reject"):
        with state._field_savepoints({"u": u}) as snapshots:
            saved = snapshots["u"]
            if u.x.array.dtype == np.float64:
                assert not saved.flags.writeable
                assert np.shares_memory(_freeze(saved), saved)
            u.x.array[:] = -1.
            np.testing.assert_array_equal(saved, source)
            raise RuntimeError("reject")
    np.testing.assert_array_equal(u.x.array, source)
    assert state._array(u, copy=True).flags.writeable


def test_snapshot_workers_reject_entire_batch_then_recover():
    from types import SimpleNamespace

    pool = pytest.importorskip("agentfem._body_pipeline").create_pool(3)
    arrays = [np.full(4099, float(i)) for i in range(7)]
    obj = state.SecondOrderDynamicsState(*(SimpleNamespace(x=SimpleNamespace(array=a))
                                          for a in arrays))
    try:
        arrays[-1][-1] = np.inf
        with pytest.raises(ValueError, match="finite"):
            obj._snapshot_with(pool)
        with pytest.raises(ValueError, match="float64"):
            pool._snapshot_fields((arrays[0], np.zeros(10, dtype=np.int64)))
        arrays[-1][-1] = 6.
        saved = obj._snapshot_with(pool)
        for array in arrays:
            array.fill(-1.)
        obj.restore(saved)
        for i, a in enumerate(arrays):
            np.testing.assert_array_equal(a, float(i))
    finally:
        pool.close()
    # A normal snapshot never requires a live material executor.
    assert obj.snapshot()["fields"]["a_next"][-1] == 6.


def test_native_dynamic_snapshot_shares_only_bitwise_identical_immutable_fields():
    from types import SimpleNamespace

    pool = pytest.importorskip("agentfem._body_pipeline").create_pool(3)
    arrays = [np.arange(4101, dtype=float) for _ in range(7)]
    obj = state.SecondOrderDynamicsState(*(SimpleNamespace(x=SimpleNamespace(array=a))
                                          for a in arrays))
    try:
        arrays[5][0] = -0.
        arrays[6][-1] = 13.
        record = obj._snapshot_with(pool)
        saved = record["fields"]
        assert np.shares_memory(saved["u"], saved["u_next"])
        assert not np.shares_memory(saved["v"], saved["v_next"])
        assert not np.shares_memory(saved["a"], saved["a_next"])
        with pytest.raises(ValueError):
            saved["u_next"].flags.writeable = True
        arrays[0][0] = arrays[4][0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            obj._snapshot_with(pool)
        obj.restore(record)
        assert arrays[0][0] == arrays[4][0] == 0.
        assert np.signbit(arrays[5][0]) and not np.signbit(arrays[1][0])
        assert arrays[2][-1] == 4100. and arrays[6][-1] == 13.
    finally:
        pool.close()


def test_first_order_state_has_atomic_accept_reject_and_restart():
    selected = state.TransientState.create(_space())
    selected.current.x.array[:] = 1.0
    selected.next.x.array[:] = 2.0

    assert state.capabilities(selected).summary() == {
        "restartable": True,
        "replaceable": True,
        "begins_trial": False,
        "increment_transaction": False,
        "cycle_transaction": False,
    }
    snapshot = selected.snapshot()
    selected.commit()
    assert np.allclose(selected.current.x.array, 2.0)
    selected.next.x.array[:] = 7.0
    selected.rollback()
    assert np.allclose(selected.next.x.array, 2.0)
    selected.restore(snapshot)
    assert np.allclose(selected.current.x.array, 1.0)
    assert np.allclose(selected.next.x.array, 2.0)


def test_second_order_state_rolls_back_every_trial_time_level():
    selected = state.SecondOrderDynamicsState.create(_space())
    selected.u.value.x.array[:] = 1.0
    selected.v.value.x.array[:] = 2.0
    selected.a.value.x.array[:] = 3.0
    selected.u_next.value.x.array[:] = 4.0
    selected.v_next.value.x.array[:] = 5.0
    selected.a_next.value.x.array[:] = 6.0
    selected.v_mid.value.x.array[:] = 7.0

    snapshot = selected.snapshot()
    selected.rollback()
    assert np.allclose(selected.u_next.value.x.array, 1.0)
    assert np.allclose(selected.v_next.value.x.array, 2.0)
    assert np.allclose(selected.a_next.value.x.array, 3.0)
    assert np.allclose(selected.v_mid.value.x.array, 2.0)
    selected.restore(snapshot)
    assert np.allclose(selected.u_next.value.x.array, 4.0)
    assert np.allclose(selected.v_mid.value.x.array, 7.0)


def test_state_requirements_fail_with_ownership_language():
    class NotAState:
        pass

    try:
        state.require_replaceable(NotAState(), name="material history")
    except TypeError as exc:
        assert "commit(), rollback(), snapshot(), and restore()" in str(exc)
    else:
        raise AssertionError("A non-transactional state was accepted.")


def test_state_restore_rejects_unstructured_snapshots():
    selected = state.TransientState.create(_space())

    try:
        selected.restore([1.0, 2.0])
    except TypeError as exc:
        assert "snapshot must be a mapping" in str(exc)
    else:
        raise AssertionError("An unstructured state snapshot was accepted.")


def test_state_snapshot_and_restore_reject_nonfinite_fields():
    selected = state.TransientState.create(_space())
    selected.current.x.array[0] = np.nan
    try:
        selected.snapshot()
    except ValueError as exc:
        assert "finite before snapshot" in str(exc)
    else:
        raise AssertionError("A non-finite state was serialized.")

    selected.current.x.array[0] = 0.0
    snapshot = selected.snapshot()
    snapshot["next"][0] = np.inf
    try:
        selected.restore(snapshot)
    except ValueError as exc:
        assert "only finite values" in str(exc)
    else:
        raise AssertionError("A non-finite state was restored.")
