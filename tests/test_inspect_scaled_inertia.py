# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from agentfem.results.journal import AcceptedHistoryJournal
from tools.inspect_scaled_inertia import inspect_inertia


@pytest.mark.parametrize("factor", [1., 1.005])
def test_contact_history_units_follow_model_without_changing_values(tmp_path, factor, capsys):
    from agentfem import cli, results, units
    from test_scaled_sliding_damage import press
    system = units.consistent(length="mm", force="N", time="ms")
    custom = results.history("sample_work", lambda step, t: t)
    step = press(.1, factor, .00025, units=system, history=(custom,))
    result = step.solve_result()
    histories = result.histories
    for name in ("kinetic_energy", "material_internal_work", "contact_motion_work",
                 "contact_friction_dissipation", "external_work", "energy_balance_error"):
        assert histories[name].unit == "N mm"
        assert histories[name].abscissa_unit == "ms"
        assert histories[name].values[-1] == step.history_records[-1][name]
    assert histories["relative_energy_balance_error"].unit == "1"
    assert histories["sample_work"].unit is None
    if factor > 1.:
        assert histories["added_inertia_kinetic_energy"].unit == "N mm"
    inline = result.write_manifest(tmp_path/"inline.json", include_histories=True)
    archived = result.write_manifest(tmp_path/"archived.json", include_histories=True,
                                     history_storage="npz")
    args = ["compare", str(inline), str(archived), "--atol", "0", "--rtol", "0", "--json"]
    for name in ("contact_motion_work", "contact_friction_dissipation", "kinetic_energy"):
        args.extend(["--history", name])
    assert cli.main(args) == 0
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert len(checks) == 3
    assert all(c["unit"] == "N mm" and c["maximum_absolute_error"] == 0 for c in checks)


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


@pytest.mark.parametrize("duration", [.1, .2])
def test_result_reports_peak_and_last_against_recorded_work(tmp_path, capsys, duration):
    from agentfem import cli
    from test_scaled_sliding_damage import press
    step = press(duration, 1.005, .00025)
    result = step.solve_result()
    history = result.metadata["transient"]["inertia_history"]
    assert result.histories["kinetic_energy"].unit is None
    assert history["stations"] == len(step.history_records)
    floor = max(abs(r["external_work"]) for r in step.history_records)*.01
    expected = max(r["kinetic_energy"]/abs(r["external_work"]) for r in step.history_records
                   if abs(r["external_work"]) > floor)
    assert history["peak_ratio"]["kinetic_over_abs_work"] == pytest.approx(expected)
    assert history["peak_ratio"]["added_fraction_of_kinetic"] == pytest.approx(.005/1.005)
    path = result.write_manifest(tmp_path/"result.json")
    assert cli.main(["show", str(path), "--summary", "--json"]) == 0
    brief = json.loads(capsys.readouterr().out)["numerical_inertia"]["inertia_history"]
    assert brief["peak_ratio"]["kinetic_over_abs_work"] == pytest.approx(expected)
    assert brief["last_station"]["time"] == pytest.approx(duration)
    last = step.history_records[-1]
    assert brief["last_station"]["kinetic_over_abs_work"] == pytest.approx(
        last["kinetic_energy"]/abs(last["external_work"]))
    assert step.completed_steps == round(duration/.00025)


def test_physical_mass_brief_is_the_actual_reference_screen(tmp_path, capsys):
    from agentfem import cli
    from test_initial_mass_scaling import make_step, policy
    step = make_step(mass_scaling=policy())
    path = step.solve_result().write_manifest(tmp_path/"result.json")
    assert cli.main(["show", str(path), "--summary", "--json"]) == 0
    brief = json.loads(capsys.readouterr().out)["numerical_inertia"]
    evidence = brief["physical_mass_reference"]
    assert evidence["selected_increment"] < evidence["requested_increment"]
    assert evidence["leading_body_cells"] == [0]
    assert evidence["largest_term_at_requested_increment"] == "body_hourglass"
    assert brief["inertia_history"]["peak_ratio"] is None
    assert not evidence["nonlinear_path_certified"]
