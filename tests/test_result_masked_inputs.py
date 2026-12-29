# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""A masked sample's finite backing value is never verification evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import results


@pytest.mark.parametrize("mask", [[False, True], [True, True]])
def test_hidden_reference_values_cannot_be_recorded_and_verified(mask):
    result = results.SimulationResult("experiment")
    hidden = np.ma.array([5., 5.], mask=mask)
    with pytest.raises(ValueError, match="(?i)mask"):
        result.add_quantity("T", hidden, unit="K")
    with pytest.raises(KeyError):
        result.check_quantity("T", expected=5., reference="constant")
    assert result.verification is None


def test_masked_scalar_and_nested_samples_cannot_replace_valid_results():
    result = results.SimulationResult("experiment")
    original = result.add_quantity("T", 6.)
    objects = np.empty(1, dtype=object)
    objects[0] = np.ma.array(5., mask=True)
    for value in (np.ma.masked, objects[0], objects, ([objects[0]],)):
        with pytest.raises(ValueError, match="(?i)mask"):
            result.add_quantities({"T": value})
        assert result.quantities["T"] is original


@pytest.mark.parametrize("masked_axis", [False, True])
def test_history_rejects_hidden_times_and_values(masked_axis):
    result = results.SimulationResult("experiment")
    times = np.ma.array([0., 1.], mask=[False, masked_axis])
    values = np.ma.array([5., 5.], mask=[not masked_axis, False])
    with pytest.raises(ValueError, match="(?i)mask"):
        result.add_histories(times, {"T": values})
    assert not result.histories


def test_history_callbacks_preserve_masks_until_validation():
    result = results.SimulationResult("experiment")
    request = results.HistoryRequest("T", lambda *_: np.ma.array([5.], mask=True))
    step = SimpleNamespace(snapshots=[SimpleNamespace(load_factor=1.)])
    with pytest.raises(ValueError, match="(?i)mask"):
        request.apply(SimpleNamespace(step=step, result=result))
    with pytest.raises(ValueError, match="(?i)mask"):
        request.evaluate_transient(step, 1.)
    assert not result.histories


def test_masked_rows_cannot_be_exported_or_used_as_references(tmp_path):
    result = results.SimulationResult("experiment")
    rows = [[1., 2.], np.ma.array([3., 4.], mask=[False, True])]
    table = tmp_path / "stations.csv"
    with pytest.raises(ValueError, match="(?i)mask"):
        result.add_table("samples", table, rows, columns="x,T")
    assert not table.exists() and not result.artifacts
    result.add_quantity("samples", [[1., 2.], [3., 4.]])
    with pytest.raises(ValueError, match="(?i)mask"):
        result.check_quantity("samples", expected=rows, reference="measurements")
    assert result.verification is None


def test_stress_samples_do_not_lose_a_mask_on_stacking():
    samples = [np.eye(2), np.ma.array(np.eye(2), mask=[[True, False], [False, False]])]
    with pytest.raises(ValueError, match="(?i)mask"):
        results.stress_components(samples, "XX")


@pytest.mark.parametrize("mask", [np.ma.nomask, [False, False]])
def test_fully_observed_masked_arrays_keep_values_and_copy_semantics(mask, tmp_path):
    result = results.SimulationResult("experiment")
    axis = np.ma.array([0., 1.], mask=mask)
    values = np.ma.array([5., 5.], mask=mask)
    quantity = result.add_quantity("T", values, unit="K")
    history = result.add_history("T", axis, values, unit="K")
    table = result.add_table("T", tmp_path / "T.csv", [values], columns="T0,T1")
    request = results.HistoryRequest("T", lambda *_: values[:1])
    assert request.evaluate_transient(None, 1.) == 5.
    axis[0] = -1.
    values[1] = 6.
    np.testing.assert_array_equal(quantity.value, [5., 5.])
    np.testing.assert_array_equal(history.abscissa, [0., 1.])
    np.testing.assert_array_equal(history.values, [5., 5.])
    np.testing.assert_array_equal(np.loadtxt(table, skiprows=1, delimiter=","), [5., 5.])
    assert result.check_quantity("T", expected=5., reference="constant").status == "passed"
