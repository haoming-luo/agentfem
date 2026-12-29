# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from agentfem import events, project, results, units
from test_project_execution import context
from test_scaled_sliding_damage import press, reference


@pytest.mark.parametrize("factor", [1., 1.5])
def test_published_threshold_and_contact_follow_independent_half_mass(tmp_path, factor):
    """Check the entire publication path, not only the arrays inside the solver."""
    dt = .00025
    step = press(.1, factor, dt, units=units.consistent(length="mm", force="N", time="ms"))
    run = context(tmp_path/"press")
    frames = results.AcceptedResponseSeries(
        run.artifact("press.xdmf"), state_fields={"crush": ("peak_compression", None)},
        units={"crush": "1", "time": "ms"})
    project.execute_step(step, context=run, frames=frames,
                         observations={"tools": lambda s: s.accepted_contact_evidence()},
                         policy=project.RunPolicy(field_intervals=20, observation_every=20,
                                                  history_storage="npz"))
    h = {v.name: v for v in results.read_histories(run.manifest_path)}
    peak = h["cells.crush.max"]
    force = h["contact.contact0.contact_force_on_structure"]
    np.testing.assert_array_equal(peak.abscissa[1:], force.abscissa)
    expected = reference(.1, factor, force.abscissa)
    for actual, ref in ((peak.values[1:], expected[:, 2]), (force.values[:, 0], expected[:, 0])):
        assert abs(actual-ref).max() < 1e-5*abs(ref).max()
    onset = events.first_passage(peak, threshold=.0025, localization="sample")
    i = np.flatnonzero(expected[:, 3] > 0.)[0]
    assert onset.coordinate_unit == "ms"
    assert onset.bracket == pytest.approx(peak.abscissa[i:i+2])


def test_moving_platens_published_once_with_sign_and_unit(tmp_path):
    step = press(.1, 1.005, .00025, units=units.consistent(length="mm", force="N", time="ms"))
    run = context(tmp_path/"tool")
    calls = []

    def record(s):
        calls.append(s.completed_steps)
        return s.accepted_contact_evidence()

    project.execute_step(step, context=run, observations={"pairs": record},
                         policy=project.RunPolicy(observation_every=175, history_storage="npz"))
    assert calls == [175, 350, 400]
    h = {item.name: item for item in results.read_histories(run.manifest_path)}
    left = h["contact.contact0.contact_force_on_structure"]
    right = h["contact.contact1.contact_force_on_structure"]
    assert left.unit == "N" and left.abscissa_unit == "ms"
    np.testing.assert_allclose(left.abscissa, np.array(calls)*.00025)
    np.testing.assert_allclose(left.values[:, 0], -right.values[:, 0])
    np.testing.assert_allclose(left.values[:, 1], .2*left.values[:, 0])
    assert h["contact.contact0.maximum_penetration"].unit == "mm"
    for channel in ["friction_dissipation", "contact_motion_work"]:
        total = sum(h[f"contact.contact{i}.{channel}"].latest for i in range(2))
        key = "contact_friction_dissipation" if channel == "friction_dissipation" else channel
        assert h[f"contact.contact0.{channel}"].unit == "N mm"
        assert total == pytest.approx(h[key].latest)


def test_deformable_pair_preserves_side_and_missing_units(tmp_path):
    from test_response_deformable_step import make_step
    step = make_step()
    run = context(tmp_path/"body")
    project.execute_step(step, context=run, observations={"surface": lambda s: s.accepted_contact_evidence()},
                         policy=project.RunPolicy(observation_every=3))
    pair, = step.accepted_contact_evidence()
    h = {item.name: item for item in results.read_histories(run.manifest_path)}
    prefix = f"contact.{pair['name']}."
    np.testing.assert_array_equal(h[prefix+"secondary_force"].latest, pair["secondary_force"])
    assert h[prefix+"active_reference_area"].unit is None
    assert h[prefix+"active_point_count"].unit == "1"


def test_sparse_duplicate_and_stale_pairs_not_filled_or_shifted(tmp_path):
    from test_response_material_step import contact_step
    run = context(tmp_path/"partial")

    def record(s):
        a, b = s.accepted_contact_evidence()
        return {1: [a, a, b], 2: [dict(b, time=0.)], 3: [a, b], 4: [a, b]}[s.completed_steps]

    project.execute_step(contact_step(), context=run, observations={"tools": record},
                         policy=project.RunPolicy(observation_every=1))
    assert all(not h.name.startswith("contact.") for h in results.read_histories(run.manifest_path))


def test_malformed_force_does_not_invalidate_other_observations(tmp_path):
    from test_response_material_step import contact_step

    run = context(tmp_path/"custom")

    def record(s):
        pair = s.accepted_contact_evidence()[0]
        if s.completed_steps == 2:
            pair["contact_force_on_structure"] = [1., 2.]
        return pair

    project.execute_step(contact_step(), context=run, observations={"tool": record},
                         policy=project.RunPolicy(observation_every=1))
    names = [h.name for h in results.read_histories(run.manifest_path)]
    assert any(name.endswith(".active_point_count") for name in names)
    assert not any(name.endswith(".contact_force_on_structure") for name in names)
