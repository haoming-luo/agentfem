# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from agentfem.results.journal import AcceptedHistoryJournal
from tools.inspect_scaled_inertia import inspect_inertia


def write_run(path, *, work=(0., 2., -4.), added=1.5):
    journal = AcceptedHistoryJournal(path/"accepted-history.jsonl")
    summary = journal.append_records([
        dict(increment=i, time=.1*i, external_work=w, energy_balance_error=0.,
             kinetic_energy=k, physical_mass_kinetic_energy=k/4,
             added_inertia_kinetic_energy=a)
        for i, (w, k, a) in enumerate(zip(work, (4., 2., 0.), (3., added, 0.)), 1)
    ])
    report = {"schema": "agentfem.step-execution", "journal": summary}
    (path/"report.json").write_text(json.dumps(report), encoding="utf-8")
    return journal


def test_peak_and_last_are_different_observations(tmp_path):
    journal = write_run(tmp_path)
    data = inspect_inertia(tmp_path)
    assert data["peak_kinetic"]["increment"] == 1
    assert data["peak_kinetic"]["kinetic_over_abs_work"] is None
    assert data["peak_ratio"]["increment"] == 2
    assert data["peak_ratio"]["added_fraction_of_kinetic"] == .75
    assert data["last_station"]["kinetic_over_abs_work"] == 0.
    assert data["last_station"]["added_fraction_of_kinetic"] is None
    journal.append_records([dict(increment=4)])
    with pytest.raises(ValueError, match="tip"):
        inspect_inertia(tmp_path)


def test_no_work_and_inconsistent_split(tmp_path):
    write_run(tmp_path, work=(0.,)*3)
    assert inspect_inertia(tmp_path)["peak_ratio"] is None
    other = tmp_path/"bad"
    other.mkdir()
    write_run(other, added=2.)
    with pytest.raises(ValueError, match="split"):
        inspect_inertia(other)
