# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-size validation preserves the original allclose admission boundary."""

import numpy as np
import pytest

from agentfem.constitutive.plasticity import _symmetric_tensor


def old_decision(value):
    tensor = np.asarray(value, dtype=float)
    return (tensor.shape == (3, 3) and np.isfinite(tensor).all()
            and np.allclose(tensor, tensor.T, rtol=0., atol=1.e-12))


def check(value):
    if old_decision(value):
        output = _symmetric_tensor(value, label="tensor")
        np.testing.assert_array_equal(output, value)
        assert not np.shares_memory(output, value)
    else:
        with pytest.raises(ValueError):
            _symmetric_tensor(value, label="tensor")


@pytest.mark.parametrize("scale", [1.e-300, 1.e-10, 1., 1.e10, 1.e300])
def test_random_scale_and_symmetry_decisions(scale):
    rng = np.random.default_rng(20261130)
    for _ in range(60):
        value = rng.normal(size=(3, 3))*scale
        check(value)
        symmetric = .5*value+.5*value.T
        check(symmetric)
        symmetric[0, 2] += rng.uniform(-2., 2.)*1.e-12
        check(symmetric)


@pytest.mark.parametrize("difference", [0., np.nextafter(1.e-12, 0.), 1.e-12,
                                      np.nextafter(1.e-12, np.inf), -1.e-12,
                                      np.nextafter(-1.e-12, -np.inf)])
@pytest.mark.parametrize("pair", [(0, 1), (0, 2), (1, 2)])
def test_exact_tolerance_boundary(difference, pair):
    value = np.zeros((3, 3))
    value[pair] = difference
    check(value)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("index", range(9))
def test_invalid_entry_at_every_position(invalid, index):
    value = np.eye(3)
    value.flat[index] = invalid
    check(value)


@pytest.mark.parametrize("shape", [(3,), (2, 2), (1, 3, 3), (3, 4)])
def test_invalid_shape(shape):
    check(np.zeros(shape))


def test_copy_semantics_for_strided_and_readonly_inputs():
    array = np.arange(36., dtype=float).reshape(6, 6)
    array = array+array.T
    view = array[::2, ::2]
    check(view)
    check(view.T)
    view.setflags(write=False)
    check(view)
    output = _symmetric_tensor(view, label="tensor")
    output[0, 0] = -100.
    assert view[0, 0] == 0.
