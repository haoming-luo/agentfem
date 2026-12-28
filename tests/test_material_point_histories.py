# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Co-location, accepted-only sampling and atomic restart through model.step."""

import json
from dataclasses import replace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, fields, histories, mesh, models, results, solvers, steps, studies, units
from agentfem import assessments


def _step(*, requests=None, joint=False, regional=False, automatic=False, isothermal=False):
    domain = mesh.cuboid((0., 0., 0.), (2., 1., 1.), (2, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain))
    path = histories.temperature(temperature)
    for time in (0., 4.):
        temperature.value.interpolate(lambda x, current=time: 800. + (0. if isothermal else 1.) * (20. * x[0] + 10. * current))
        temperature.value.x.scatter_forward()
        path.record(time)
    elastic = constitutive.thermoelastic(
        young=200_000., poisson=.3, density=1., thermal_expansion=1.e-5,
        conductivity=1., specific_heat=1., reference_temperature=800.)
    def material(coefficient):
        law = constitutive.isotropic_arrhenius_power_law(
            elastic=elastic, coefficient=coefficient, stress_exponent=3., reference_stress=100.,
            activation_energy=120_000., reference_temperature=800.)
        if joint:
            law = constitutive.CreepPlasticityMaterial(creep=law, plastic=constitutive.ChabocheCombinedHardening(
                young=200_000., poisson=.3, yield_stress=200., backstress_moduli=(12_000., 3_000.),
                dynamic_recovery=(100., 8.), isotropic_saturation=60., isotropic_rate=10.))
        return law
    if regional:
        regions = mesh.partition_cells(domain, left=lambda x: x[0] <= 1., right=lambda x: x[0] > 1.)
        model.material(material(1.e-6), region=regions.left)
        model.material(material(3.e-6), region=regions.right)
    else:
        model.material(material(1.e-6))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component + 1), component=component, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=2., tag=4), component=0, value=.008)
    if requests is None:
        requests = (results.material_point("a", cell=0), results.material_point("b", cell=1, point=1))
    control = steps.automatic(initial=.25, minimum=.01, maximum=.25) if automatic else steps.fixed(8)
    return model.step(target=u, duration=4., temperature=path,
                      material_points=requests, incrementation=control,
                      amplitude=amplitudes.tabular([0., 1., 2., 3., 4.], [0., 1., 1., -.5, -.5]),
                      progress=False, solver_options=solvers.newton(maximum_iterations=30, line_search="backtracking"))


@pytest.mark.parametrize("joint,regional", [(False, False), (True, False), (False, True)])
def test_colocated_fields_use_original_cell_keys_and_physical_time(joint, regional):
    step = _step(joint=joint, regional=regional)
    result = step.solve_result()
    identity = result.metadata["material_point_history"]
    assert identity["scientific_identity"]["units"]["base"]["length"] == "mm"
    for point in identity["points"]:
        prefix = point["name"]
        temp = result.histories[prefix + ".TEMP"]
        np.testing.assert_allclose(temp.values, 800. + 20. * point["reference_position"][0] + 10. * temp.abscissa)
        assert temp.unit == "K"
        assert temp.abscissa_unit == "s"
        local = int(np.flatnonzero(step.state.stress.owned_cell_keys == point["cell"])[0])
        index = local * len(step.state.stress.points) + point["point"]
        np.testing.assert_array_equal(result.histories[prefix + ".S"].latest, step.state.stress.values[index])
        np.testing.assert_array_equal(result.histories[prefix + ".E"].latest,
                                      step.state.evaluate_strain(step._strain_evaluator)[index])
        np.testing.assert_array_equal(result.histories[prefix + ".CE"].latest, step.state.creep_strain.values[index])
        if joint:
            np.testing.assert_array_equal(result.histories[prefix + ".PE"].latest, step.state.plastic_fields["plastic_strain"].values[index])
            assert result.histories[prefix + ".ALPHA"].value_shape == (2, 3, 3)
    assert not np.array_equal(result.histories["a.TEMP"].values, result.histories["b.TEMP"].values)
    assert len(result.histories["a.S"].abscissa) == len(step.accepted_increments) == 8


def test_converted_rupture_table_consumes_unmodified_structural_history():
    result = _step(isothermal=True).solve_result()
    stress = result.histories["a.S"]
    original = stress.values.copy()
    table = assessments.TabulatedRuptureCurve(
        stresses=(1., 1.e5), rupture_times=(5., 5.), temperature=800.,
        stress_unit="MPa", time_unit="h", stress_measure="signed Cauchy 11",
        material_condition="synthetic", failure_definition="synthetic rupture",
        source="constant 5 hour test curve")
    converted = table.in_units(stress_unit=stress.unit, time_unit=stress.abscissa_unit)
    assessment = assessments.creep_damage_from_result(
        result, stress_history="a.S", temperature_history="a.TEMP", stress_component=(0, 0),
        dwells=(assessments.DwellInterval(.5, 1.),), rupture_time=converted,
        rupture_source=table.source, stress_unit=stress.unit, time_unit=stress.abscissa_unit,
        stress_measure=table.stress_measure)
    assert assessment.damage == pytest.approx(.5 / (5 * 3600))
    assert assessment.as_dict()["rupture_relation"]["unit_conversions"][0]["time_factor"] == 3600
    np.testing.assert_array_equal(stress.values, original)


def test_assessment_consumes_raw_tensor_without_project_glue():
    result = _step(regional=True).solve_result()
    stress = result.histories["a.S"]
    options = dict(stress_history="a.S", temperature_history="a.TEMP", stress_component=(0, 0),
                   dwells=(assessments.DwellInterval(float(stress.abscissa[0]), float(stress.abscissa[-1])),),
                   rupture_time=lambda s, t: 1000., rupture_source="synthetic constant 1000 s",
                   stress_unit=stress.unit, time_unit="s", stress_measure="signed Cauchy 11")
    assessment = assessments.creep_damage_from_result(result, **options)
    assert assessment.damage == pytest.approx((stress.abscissa[-1] - stress.abscissa[0]) / 1000.)
    point = assessment.as_dict()["material_point_source"]["point"]
    assert point["cell"] == 0 and point["point"] == 0
    assert point["reference_position"] == result.metadata["material_point_history"]["points"][0]["reference_position"]
    with pytest.raises(ValueError, match="same recorded material point"):
        assessments.creep_damage_from_result(result, **{**options, "temperature_history": "b.TEMP"})


@pytest.mark.parametrize("portable", [False, True])
def test_resume_preserves_full_point_trajectory_and_result_archive(tmp_path, portable):
    full = _step(joint=True)
    full.solve()
    partial = _step(joint=True)
    partial.solve(until=2.)
    checkpoint = partial.save_checkpoint(tmp_path / "state", portable=portable)
    resumed = _step(joint=True)
    resumed.load_checkpoint(checkpoint)
    result = resumed.solve_result()
    for expected, actual in zip(full.material_point_histories, resumed.material_point_histories, strict=True):
        assert expected.name == actual.name
        np.testing.assert_array_equal(expected.abscissa, actual.abscissa)
        np.testing.assert_allclose(expected.values, actual.values, rtol=1.e-8, atol=1.e-8)
    # Consumer receives ordinary tensor HistoryResult objects, not a new file format.
    assert result.histories["a.S"].value_shape == (3, 3)
    assert result.metadata["material_point_history"]["quadrature_rule"]
    archive = result.write_manifest(tmp_path / "result.json", include_histories=True, history_storage="npz")
    recovered = {item.name: item for item in results.read_histories(archive)}
    for item in resumed.material_point_histories:
        np.testing.assert_array_equal(recovered[item.name].values, item.values)
    assert json.loads(archive.read_text())["metadata"]["material_point_history"] == result.metadata["material_point_history"]


@pytest.mark.parametrize("portable", [False, True])
def test_corrupt_point_history_rejects_entire_restore_atomically(tmp_path, portable):
    source = _step(joint=True)
    source.solve(until=2.)
    checkpoint = source.save_checkpoint(tmp_path / "state", portable=portable)
    if portable:
        payload = json.loads(checkpoint.read_text())
        payload["material_point_history"]["frames"][0]["values"]["TEMP"][0] += 1.
        checkpoint.write_text(json.dumps(payload))
    else:
        with np.load(checkpoint, allow_pickle=False) as data:
            payload = dict(data)
        history = json.loads(str(payload["material_point_history"]))
        history["frames"][0]["values"]["TEMP"][0] += 1.
        payload["material_point_history"] = json.dumps(history)
        np.savez(checkpoint, **payload)
    target = _step(joint=True)
    target.solve(until=1.)
    old_u, old_state = target.solution.x.array.copy(), target.state.snapshot()
    old_history = target._point_history.payload()
    with pytest.raises(ValueError, match="integrity"):
        target.load_checkpoint(checkpoint)
    assert target.accepted_time == target.temperature.active_time == 1.
    assert target._point_history.payload() == old_history
    np.testing.assert_array_equal(target.solution.x.array, old_u)
    for key, values in old_state.items():
        np.testing.assert_array_equal(target.state.snapshot()[key], values)


def test_changed_selection_and_missing_recording_cannot_silently_resume(tmp_path):
    source = _step()
    source.solve(until=1.)
    checkpoint = source.save_checkpoint(tmp_path / "state")
    for requests in ((), (results.material_point("a", cell=1),)):
        receiver = _step(requests=requests)
        with pytest.raises(ValueError, match="(identity|declare the same)"):
            receiver.load_checkpoint(checkpoint)
        assert receiver.accepted_time == 0.


def test_failed_trial_is_not_a_material_point_sample(monkeypatch):
    step = _step(automatic=True)
    original = step._solve_increment
    rejected = []
    def fail_once(*args, **kwargs):
        info = original(*args, **kwargs)
        if not rejected:
            rejected.append(info.end_time)
            return replace(info, converged=False, rejection_reason="injected test rejection")
        return info
    monkeypatch.setattr(step, "_solve_increment", fail_once)
    step.solve()
    recorded = step.material_point_histories[0].abscissa
    np.testing.assert_array_equal(recorded, [item.end_time for item in step.accepted_increments])
    assert len(step.attempted_increments) > len(recorded)


@pytest.mark.parametrize("kwargs", [{"cell": True}, {"cell": -1}, {"cell": .1}, {"cell": 0, "point": False}])
def test_selector_rejects_ambiguous_ids(kwargs):
    with pytest.raises(ValueError):
        results.material_point("test", **kwargs)


def test_selector_rejects_unknown_point_and_duplicate_names_before_solve():
    for requests in ((results.material_point("a", cell=99),),
                     (results.material_point("a", cell=0, point=99),),
                     (results.material_point("a", cell=0), results.material_point("a", cell=1))):
        with pytest.raises(ValueError, match="(Unknown|unique)"):
            _step(requests=requests)


def test_reference_geometry_change_is_rejected_before_continuation():
    step = _step()
    step.solve(until=1.)
    step.state.domain.geometry.x[:, 0] *= 1.1
    with pytest.raises(ValueError, match="unchanged reference"):
        step.solve()
    assert step.accepted_time == 1.


def test_sampling_failure_rolls_back_to_last_accepted_point(monkeypatch):
    step = _step()
    step.solve(until=1.)
    previous = step._point_history.payload()
    displacement = step.solution.x.array.copy()
    state = step.state.snapshot()
    def fail(*args, **kwargs):
        raise ValueError("injected sample failure")
    with monkeypatch.context() as patch:
        patch.setattr(step._point_history, "prepare", fail)
        with pytest.raises(ValueError, match="injected sample"):
            step.solve()
    assert step.accepted_time == step.temperature.active_time == 1.
    assert step._point_history.payload() == previous
    np.testing.assert_array_equal(step.solution.x.array, displacement)
    for key, value in state.items():
        np.testing.assert_array_equal(step.state.snapshot()[key], value)
    step.solve()
    assert len(step.material_point_histories[0].abscissa) == 8


def test_legacy_serial_checkpoint_with_thermal_history_is_compatible(tmp_path):
    source = _step(requests=())
    source.solve(until=2.)
    checkpoint = source.save_checkpoint(tmp_path / "legacy")
    with np.load(checkpoint, allow_pickle=False) as data:
        payload = dict(data)
    payload.pop("material_point_history")
    identity = json.loads(str(payload["step_identity"]))
    identity["temperature"] = source._temperature_summary()
    payload["step_identity"] = json.dumps(identity)
    np.savez(checkpoint, **payload)
    resumed = _step(requests=())
    resumed.load_checkpoint(checkpoint)
    assert resumed.accepted_time == resumed.temperature.active_time == 2.


@pytest.mark.parametrize("change", ["selection", "time_unit", "amplitude"])
def test_mutating_point_history_contract_cannot_relabel_past_values(change):
    step = _step()
    step.solve(until=1.)
    original = step._point_history.payload()
    if change == "selection":
        step.material_points = (results.material_point("a", cell=1),)
    elif change == "time_unit":
        step.time_unit = "h"
    else:
        step.amplitude = amplitudes.tabular([0., 4.], [0., .5])
    with pytest.raises(ValueError, match="scientific contract changed"):
        step.solve()
    assert step.accepted_time == 1.
    assert step._point_history.payload() == original


def test_recording_cannot_be_enabled_after_construction():
    step = _step(requests=())
    step.material_points = (results.material_point("a", cell=0),)
    with pytest.raises(ValueError, match="when constructing"):
        step.solve()


def test_reference_site_matches_numbered_history_and_restart(tmp_path):
    numbered = _step()
    reference = numbered.solve_result()
    point = reference.metadata["material_point_history"]["points"][0]
    target = point["reference_position"]
    request = results.material_point("a", at=target, tolerance=1.e-9)
    first = _step(requests=(request,))
    first.solve(until=2.)
    checkpoint = first.save_checkpoint(tmp_path/"position", portable=True)
    restored = _step(requests=(request,))
    restored.load_checkpoint(checkpoint)
    actual = restored.solve_result()
    selected, = actual.metadata["material_point_history"]["points"]
    assert selected["cell"] == point["cell"] and selected["point"] == point["point"]
    assert selected["distance"] < 1.e-12 and selected["at"] == target
    original = restored._point_history.identity
    shifted = {**original, "points": [{**selected, "distance": 1.e-16}]}
    restored._point_history._validate_identity(shifted)
    shifted["points"][0]["distance"] = .01
    with pytest.raises(ValueError, match="distance"):
        restored._point_history._validate_identity(shifted)
    for key in ("a.S", "a.E", "a.TEMP"):
        np.testing.assert_allclose(actual.histories[key].values, reference.histories[key].values,
                                   rtol=1.e-8, atol=1.e-8)
    with pytest.raises(ValueError):
        _step(requests=(replace(request, tolerance=2.e-9),)).load_checkpoint(checkpoint)


def test_reference_site_never_crosses_regions_or_picks_ties():
    a = .5 - .5/np.sqrt(3)
    target = (1., a, a)
    common = results.material_point("probe", at=target, tolerance=.3)
    with pytest.raises(ValueError, match="Ambiguous"):
        _step(requests=(common,))
    with pytest.raises(ValueError, match="region"):
        _step(regional=True, requests=(common,))
    with pytest.raises(ValueError, match="tolerance"):
        _step(requests=(replace(common, tolerance=.01),))
    for region, side in (("left", -1), ("right", 1)):
        result = _step(regional=True, requests=(replace(common, region=region),)).solve_result()
        site, = result.metadata["material_point_history"]["points"]
        assert site["region"] == region and site["distance"] == pytest.approx(a)
        assert site["reference_position"][0] == pytest.approx(1. + side*a)


@pytest.mark.parametrize("options", [
    {"at": (1.,)}, {"at": (np.nan,), "tolerance": 1.},
    {"cell": 1, "at": (1.,), "tolerance": .2}, {"at": (0.,), "tolerance": -1.},
    {"point": 0, "at": (1.,), "tolerance": .5}, {"cell": 0, "region": "left"},
])
def test_reference_site_invalid_selection(options):
    with pytest.raises(ValueError):
        results.material_point("invalid", **options)
