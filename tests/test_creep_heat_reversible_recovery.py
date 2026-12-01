# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Joint thermal-work state is transactional, including rejected publication."""

import numpy as np
import pytest

from test_creep_heat_reversible import coupled


@pytest.mark.parametrize("phase", ["mechanics", "heat", "balance", "commit", "energy"])
def test_reversible_source_rolls_back_with_the_accepted_window(phase, monkeypatch):
    step = coupled(8, restrained=True)
    step.solve(until=.25)
    coupling = step._heat_coupling
    before = coupling.snapshot(full=True)
    displacement = step.solution.x.array.copy()
    creep = step.state.creep_strain.values.copy()
    target, name = {
        "mechanics": (step, "_solve_mechanical_increment"),
        "heat": (coupling, "_solve_heat"),
        "balance": (coupling, "_heat_balance"),
        "commit": (coupling, "commit"),
        "energy": (step, "_record_energy"),
    }[phase]
    original = getattr(target, name)
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt("reversible acceptance failure")
    monkeypatch.setattr(target, name, interrupt)
    with pytest.raises(KeyboardInterrupt, match="reversible acceptance"):
        step.solve(until=.5)
    np.testing.assert_array_equal(step.solution.x.array, displacement)
    np.testing.assert_array_equal(step.state.creep_strain.values, creep)
    after = coupling.snapshot(full=True)
    for index in (0, 1, 2, 5):
        np.testing.assert_array_equal(after[index], before[index])
    assert after[3:5] == before[3:5]
    assert step.accepted_time == .25
    assert len(step.energy_history) == 1
    monkeypatch.setattr(target, name, original)
    step.solve()
    full = coupled(8, restrained=True)
    full.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, full.temperature.value.x.array,
                               rtol=1.e-10, atol=1.e-12)
    for actual, expected in zip(coupling.history, full._heat_coupling.history, strict=True):
        for name in actual:
            assert actual[name] == pytest.approx(expected[name], rel=1.e-10, abs=1.e-12)


@pytest.mark.parametrize("corruption", ["nan", "shape", "ledger"])
def test_invalid_reversible_checkpoint_does_not_mutate_receiver(tmp_path, corruption):
    from agentfem.checkpointing import atomic_savez
    import json
    donor = coupled(8, restrained=True)
    donor.solve(until=.5)
    path = tmp_path / "original.npz"
    donor.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as data:
        payload = {key: np.array(data[key], copy=True) for key in data.files}
    if corruption == "nan":
        payload["coupled_reversible_heat_power"].flat[0] = np.nan
    elif corruption == "shape":
        payload["coupled_reversible_heat_power"] = np.array([1.,2.,3.])
    else:
        history = json.loads(str(payload["coupled_heat_history"]))
        history[-1]["reversible_heat_increment"] += 1.e3
        payload["coupled_heat_history"] = np.asarray(json.dumps(history))
    invalid = tmp_path / "invalid.npz"
    atomic_savez(invalid, **payload)
    receiver = coupled(8, restrained=True)
    receiver.solve(until=.25)
    before = receiver._heat_coupling.snapshot(full=True)
    with pytest.raises(ValueError, match="reversible heat power|disagrees"):
        receiver.load_checkpoint(invalid)
    after = receiver._heat_coupling.snapshot(full=True)
    for index in (0, 1, 2, 5):
        np.testing.assert_array_equal(after[index], before[index])
    assert after[3:5] == before[3:5]
    assert receiver.accepted_time == .25


@pytest.mark.parametrize("change", ["expansion", "capacity"])
def test_reversible_checkpoint_identity_rejects_changed_physics(tmp_path, change):
    from test_creep_heat_feedback import make_step
    donor = coupled(8, restrained=True)
    donor.solve(until=.25)
    path = tmp_path / "accepted.npz"
    donor.save_checkpoint(path)
    receiver = make_step(8, restrained=True,
        alpha=2.e-5 if change == "expansion" else 1.e-5,
        heat_capacity=8.e6 if change == "capacity" else 4.e6,
        coupling_options={"heat_capacity_basis": "constant_stress"})
    before = receiver._heat_coupling.snapshot(full=True)
    before_u = receiver.solution.x.array.copy()
    with pytest.raises(ValueError):
        receiver.load_checkpoint(path)
    after = receiver._heat_coupling.snapshot(full=True)
    for index in (0, 1, 2, 5):
        np.testing.assert_array_equal(after[index], before[index])
    np.testing.assert_array_equal(receiver.solution.x.array, before_u)
    assert after[3:5] == before[3:5]
    assert receiver.accepted_time == 0.


def test_physical_rejection_exhausts_budget_without_committing(monkeypatch):
    step = coupled(8, restrained=True)
    coupling = step._heat_coupling
    before = coupling.snapshot(full=True)
    before_u = step.solution.x.array.copy()
    calls = []
    original = coupling._heat_balance
    def reject(dt):
        calls.append(dt)
        record = original(dt)
        record["free_thermal_residual_relative"] = 1.e-5
        return record
    monkeypatch.setattr(coupling, "_heat_balance", reject)
    with pytest.raises(RuntimeError, match="AFM-COUPLING-001"):
        step.solve(until=.25)
    assert len(calls) > 1  # Physical rejection continues, never silently accepts.
    after = coupling.snapshot(full=True)
    for index in (0, 1, 2, 5):
        np.testing.assert_array_equal(after[index], before[index])
    np.testing.assert_array_equal(step.solution.x.array, before_u)
    assert after[3:5] == before[3:5]
    assert step.accepted_time == 0.
    assert step.energy_history == []
    assert coupling._solver is None
