# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation describes the immutable payload actually handed to a material."""
import numpy as np
import pytest

from agentfem.constitutive import material_array_batch as arrays


@pytest.mark.parametrize("native", [True, False])
def test_freeze_checks_copied_bytes_including_last_entry(monkeypatch, native):
    if native:
        pytest.importorskip("agentfem._hex_native")
    else:
        monkeypatch.setattr(arrays, "_frozen_finite", None)
    x = np.frombuffer(bytearray(8*5001 + 1), dtype=float, offset=1)
    x[-2:] = [-0., 7.]
    saved = arrays._array(x, x.shape, "input")
    assert saved.tobytes() == x.tobytes()
    with pytest.raises(ValueError):
        saved.setflags(write=True)
    x[-1] = np.nan
    assert saved[-1] == 7.
    with pytest.raises(ValueError, match="input must be finite"):
        arrays._array(x, x.shape, "input")


def test_gradient_reuse_requires_same_immutable_storage_and_layout(monkeypatch):
    from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput
    from agentfem.constitutive.user_material import MaterialStateSchema, MaterialStateVariable

    schema = MaterialStateSchema("one", (MaterialStateVariable("q"),))
    mutable = np.tile(np.eye(3), (3, 1, 1))
    data = mutable.tobytes()
    gradient = np.frombuffer(data, dtype=float).reshape(3, 3, 3)
    proof = arrays._AdmittedGradient(gradient)
    assert proof.matches(gradient.view())
    assert not proof.matches(gradient[1:])
    assert not proof.matches(gradient.T)
    assert not proof.matches(gradient.view(np.int64))
    assert not proof.matches(np.frombuffer(mutable.tobytes(), float).reshape(gradient.shape))
    frozen = mutable.view()
    frozen.setflags(write=False)
    assert not arrays._AdmittedGradient(frozen).matches(frozen)
    mutable[1, 0, 0] = -1.
    with pytest.raises(ValueError, match="positive determinant"):
        arrays._AdmittedGradient(frozen)
    with pytest.raises(ValueError, match="positive determinant"):
        MaterialPointArrayBatchInput(frozen, proof, np.zeros((3, 1)), schema, 0., .1)
    with pytest.raises(ValueError, match="shape"):
        MaterialPointArrayBatchInput(proof, gradient[:2], np.zeros((2, 1)), schema, 0., .1)

    def unexpected(_):
        pytest.fail("a proven batch was checked again")

    monkeypatch.setattr(arrays, "positive_finite_determinants", unexpected)
    request = MaterialPointArrayBatchInput(proof, proof, np.zeros((3, 1)), schema, 0., .1)
    assert not request.deformation_gradient_old.flags.writeable
    request.deformation_gradient_old.shape = (3, 9)
    np.testing.assert_array_equal(request.deformation_gradient_new, gradient)


def test_snapshot_is_frozen_before_validation_of_mutable_input(monkeypatch):
    raw = np.arange(4.)
    def check(snapshot):
        raw[:] = np.nan
        return bool(np.isfinite(snapshot).all())
    monkeypatch.setattr(arrays, "_native_all_finite", check)
    result = arrays._array(raw, (4,), "snapshot")
    np.testing.assert_array_equal(result, np.arange(4.))
    assert np.isnan(raw).all()
    with pytest.raises(ValueError):
        result.setflags(write=True)


def test_native_validator_cannot_invalidate_a_previously_checked_live_buffer(monkeypatch):
    raw = np.arange(4.)
    def check(snapshot):
        finite = bool(np.isfinite(snapshot).all())
        raw[:] = np.inf
        return finite
    monkeypatch.setattr(arrays, "_native_all_finite", check)
    np.testing.assert_array_equal(arrays._array(raw, (4,), "snapshot"), np.arange(4.))
