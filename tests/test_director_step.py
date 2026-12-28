# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public Q4 supports, output ordering and native continuation."""
import h5py
import numpy as np
import pytest

from dolfinx import fem
from mpi4py import MPI

from agentfem import constitutive, io, mesh, models, operators, results, studies
from agentfem.step_providers import StepCapabilityError


def _blank(*, ratios=(1.,)*6, table_end=1., **options):
    domain = mesh.from_arrays(
        cells=[[1, 4, 3, 5], [0, 1, 2, 3]], cell_type="quadrilateral",
        coordinates=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.],
                     [2., 0., 0.], [2., 1., 0.]], comm=MPI.COMM_SELF)
    study = studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")
    model = models.create(study=study, mesh=domain)
    model.material(constitutive.Hill48Plasticity(
        young=1000., poisson=.25, ratios=ratios, plastic_strain=(0., table_end),
        yield_stress=(.05, .05+100.*table_end)))
    return model, operators.director_shell(model, thickness=.05, hourglass=.05, **options)


def _require_native():
    native = pytest.importorskip("agentfem._hill_surface")
    if not hasattr(native, "_q4_create"):
        pytest.skip("requires native director-shell extension")


def _stretch(*, steps=5, table_end=1., **options):
    _require_native()
    model, sheet = _blank(table_end=table_end)
    left = mesh.where(lambda x: np.isclose(x[0], 0.), name="left")
    model.fix(sheet.displacement, on=left, components=("x",))
    model.fix(sheet.rotation, on=left, components=("y", "z"))
    velocity = fem.Function(sheet.space)
    velocity.sub(0).interpolate(lambda x: np.vstack((.3*x[0]**2, x[1]*0, x[2]*0)))
    args = dict(dt=.001, density=1000., steps=steps, initial_velocity=velocity, **options)
    info = models.step_capability(model, target=sheet, options=args)
    assert info["ready"] and info["execution"]["element"] == "director_q4"
    assert not model.steps
    return model.step(target=sheet, **args)


def test_hardening_range_follows_accepted_layers_across_restart(tmp_path):
    end = .0005
    step = _stretch(table_end=end)
    assert step.summary()["hardening"]["max_equivalent_plastic_strain"] == 0.
    step.solve(until=1)
    ep = step.state.layers[:, :, 3]
    assert np.count_nonzero(ep > end) == 7  # only the faster of two cells
    info = step.summary()["hardening"]
    assert info == dict(last_plastic_strain=end, max_equivalent_plastic_strain=ep.max(),
                        extrapolation="constant_yield_stress", cells=2, points=14,
                        cells_beyond_table=1, points_beyond_table=7)
    path = tmp_path/"range.npz"
    step.save(path, path_identity="stretch")
    resumed = _stretch(table_end=end)
    resumed.load(path, path_identity="stretch")
    assert resumed.summary()["hardening"] == info
    resumed.solve()
    assert resumed.summary()["hardening"]["cells_beyond_table"] == 2


def test_enhanced_two_cell_step_reaches_native_plan():
    _require_native()
    model, sheet = _blank(membrane_stabilization="enhanced")
    step = model.step(target=sheet, dt=.001, density=1000., steps=2)
    step.solve()
    assert step.summary()["membrane_stabilization"] == "enhanced"
    assert step.increment == 2


def test_director_serializes_the_actual_q1_and_cell_states(tmp_path):
    step = _stretch()
    path = tmp_path / "fields.xdmf"
    fields = {"equivalent_plastic_strain": (1, 4, 7)}
    with io.ResultWriter(path, step.shell.domain) as writer:
        frames = results.AcceptedFields(writer.write, section_fields=fields)
        frames(step)
        state = step.solve(until=1, accepted=frames)
    assert frames.times == [0., .001]
    for point, z in zip((1, 4, 7), (-.025, 0., .025)):
        name = f"equivalent_plastic_strain_SP{point}"
        assert frames.processing[name]["rule"] == "simpson"
        assert frames.processing[name]["reference_offset"] == pytest.approx(z)
    # The two cells start in reversed order and receive different strains.
    assert np.ptp(state.layers[:, 3, 3]) > 1e-4
    with h5py.File(path.with_suffix(".h5"), "r") as data:
        frame = data["Frames/0001"]
        x = frame["Geometry"][:, 0]
        np.testing.assert_allclose(frame["Point/U"][:, 0], .0003*x**2, atol=1e-13)
        for point in (1, 4, 7):
            raw = frame[f"Cell/equivalent_plastic_strain_SP{point}"][...].ravel()
            np.testing.assert_array_equal(raw, state.layers[:, point-1, 3])
    with pytest.raises(ValueError, match="Section point"):
        step.equivalent_plastic_strain(point=0)


def test_director_tool_history_shares_sheet_clock_and_reports_release(tmp_path):
    import json
    from agentfem import amplitudes as amp, boundary_models as bm, interactions

    _require_native()
    model, sheet = _blank()
    model.fix(sheet.displacement, on=mesh.everywhere())
    model.fix(sheet.rotation, on=mesh.everywhere())
    tool = bm.triangulated_rigid_surface(
        vertices=[(-1., -1., .035), (3., -1., .035), (3., 2., .035), (-1., 2., .035)],
        triangles=[[2, 1, 0], [3, 2, 0]], name="upper")
    law = interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(1000.),
        friction=bm.penalty_coulomb_friction_law(.2, 500.))
    times = np.arange(4)*.001
    motion = (amp.tabular(times, [0., 0., .001, .001]), amp.constant(0.),
              amp.tabular(times, [-.010, -.015, -.015, -.009]))
    model.add_boundary_model(law.shell_surface(
        tool, side="top", name="punch", rim="leave", translation=motion))
    step = model.step(target=sheet, dt=.001, density=1000., steps=3)
    result = results.SimulationResult("Director tool")
    with results.AcceptedFields.shell_series(
            result, tmp_path/"sheet.xdmf", length_unit="mm",
            section_fields={"equivalent_plastic_strain": (1, 4, 7)}) as frames:
        record = frames.with_tools(step, tmp_path/"tools", result=result)
        record(step)
        with pytest.raises(ValueError, match="increasing"):
            record(step)
        state = step.solve(accepted=record)
    assert "U" in result.fields and "UR_CELL" not in result.fields
    geometry = json.loads((tmp_path/"tools/tools.json").read_text())["tools"]["punch"]
    assert geometry["sampling"] == "nodal_envelope"
    with np.load(tmp_path/"tools/triangles.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data[geometry["geometry_key"] + "_vertices"], tool.vertices)
    records = [json.loads(line) for line in (tmp_path/"tools/history.jsonl").read_text().splitlines()]
    assert [r["increment"] for r in records] == list(range(4))
    assert [r["time"] for r in records] == frames.times == times.tolist()
    assert records[-1]["energy"] == state.energy
    initial, pressed, moved, released = [r["tools"]["punch"] for r in records]
    assert initial == {"translation": [0., 0., -.010]}
    # Uniform compression over 2 mm², then 0.001 mm sticking and separation.
    assert pressed["active_points"] == 6 and "max_pressure" not in pressed
    np.testing.assert_allclose(pressed["resultant"]["force"], [0., 0., -10.], atol=1.e-12)
    np.testing.assert_allclose(pressed["resultant"]["moment"], [-5., 10., 0.], atol=1.e-12)
    assert pressed["spring_energy"] == pytest.approx(.025)
    assert moved["resultant"]["force"][0] == pytest.approx(1.)
    assert moved["spring_energy"] == pytest.approx(.0255)
    assert released["active_points"] == 0
    assert released["separation_release"] == pytest.approx(.0005)
    final = step.solve_result()
    assert final.metadata["spatial_contact"]["tools"] == records[-1]["tools"]
    assert final.metadata["spatial_contact"]["time"] == step.accepted_time


def test_director_final_fields_use_configured_output_and_restored_clock(tmp_path):
    path = tmp_path / "accepted.xdmf"
    initial = _stretch()
    initial.solve(until=2)
    checkpoint = initial.save(tmp_path / "half.npz", path_identity="stretch")
    resumed = _stretch(output=path)
    resumed.load(checkpoint, path_identity="stretch")
    for selection in ({"unknown": [1]}, {"equivalent_plastic_strain": [1, 1]},
                      {"equivalent_plastic_strain": [8]}):
        with pytest.raises(ValueError):
            resumed.solve_result(section_fields=selection, strict_output=True)
        assert resumed.increment == 2 and not path.exists()
    result = resumed.solve_result(section_fields={"equivalent_plastic_strain": iter((1, 7))},
                                  strict_output=True)
    assert result.metadata["field_output"]["frame_times"] == [5*.001]
    assert result.metadata["step"]["increment"] == 5
    assert set(result.fields) == {"U", "equivalent_plastic_strain_SP1", "equivalent_plastic_strain_SP7"}
    assert result.fields["equivalent_plastic_strain_SP7"].processing["reference_offset"] == .025
    reference = initial.solve()
    np.testing.assert_array_equal(resumed.state.layers, reference.layers)
    from xml.etree import ElementTree
    assert [float(t.get("Value")) for t in ElementTree.parse(path).iter("Time")] == [5*.001]
    with h5py.File(path.with_suffix(".h5"), "r") as data:
        frame = data["Frames/0000"]
        # XDMF point order follows the output space, not the native geometry array.
        by_position = {tuple(x): u[:3] for x, u in zip(initial.shell.domain.geometry.x, reference.u)}
        # This fixture has six distinct integer positions.
        coords = frame["Geometry"][...]
        np.testing.assert_allclose(coords, np.rint(coords), atol=1.e-14, rtol=0.)
        assert set(map(tuple, np.rint(coords))) == set(by_position)
        expected = np.array([by_position[tuple(x)] for x in np.rint(coords)])
        np.testing.assert_array_equal(frame["Point/U"][...], expected)
        np.testing.assert_array_equal(frame["Cell/equivalent_plastic_strain_SP7"][...].ravel(),
                                      reference.layers[:, 6, 3])


def test_director_resume_preserves_mass_history_and_symmetry(tmp_path):
    step = _stretch(mass_target_dt=.04)
    assert step.dt == .001 and step.summary()["rotary_factor"] > 1.
    step.solve(until=2)
    checkpoint = step.save(tmp_path / "stroke.npz", path_identity="stretch")
    resumed = _stretch(mass_target_dt=.04)
    with pytest.raises(ValueError, match="trajectory"):
        resumed.load(checkpoint, path_identity="other")
    assert resumed.increment == 0
    resumed.load(checkpoint, path_identity="stretch")
    assert resumed.increment == 2
    with pytest.raises(ValueError, match="absolute"):
        resumed.solve(until=1)
    ref, actual = step.solve(), resumed.solve()
    assert actual.energy == ref.energy
    for key in ("u", "v", "a", "layers"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(ref, key))
    left = step.shell.domain.geometry.x[:, 0] == 0.
    np.testing.assert_array_equal(actual.u[left][:, [0, 3]], 0.)


def test_director_rejects_empty_named_support_but_permits_free_motion():
    model, sheet = _blank()
    args = dict(dt=.001, density=1000., steps=3)
    model.fix(sheet.displacement, on=mesh.where(lambda x: np.isclose(x[0], 0.)), components=("x",))
    missed = model.fix(sheet.rotation, on=mesh.where(lambda x: x[0] > 10.),
                       components=("x", "z"), name="absent")
    assert not models.step_capability(model, target=sheet, options=args)["ready"]
    with pytest.raises(StepCapabilityError, match="absent.*no DOFs"):
        model.step(target=sheet, **args)
    assert not model.steps
    with pytest.raises(StepCapabilityError, match="absent.*no DOFs"):
        model.step(target=sheet, constraints=[missed], **args)
    _require_native()
    free = model.step(target=sheet, constraints=[], initial_velocity=(1., 0., 0.), **args)
    np.testing.assert_allclose(free.solve().u[:, 0], .003, atol=1.e-14, rtol=0.)


def test_director_rejects_unsupported_material_support_and_options():
    with pytest.raises(ValueError, match="isotropic"):
        _blank(ratios=(1., 1., 1., 1., 1., 1.2))
    model, sheet = _blank()
    args = dict(dt=.001, density=1000., steps=3)
    model.fix(sheet.rotation, on=mesh.everywhere(), components=("z",))
    with pytest.raises(ValueError, match="drilling"):
        model.step(target=sheet, **args)
    assert not model.steps
    model, sheet = _blank()
    for extra in ({"mass_target_dt": 0.}, {"initial_velocity": (np.nan, 0., 0.)},
                  {"output": True}, {"mass_scaling": 2.}):
        info = models.step_capability(model, target=sheet, options={**args, **extra})
        assert not info["ready"] and not model.steps


def test_workers_and_sampling_leave_layer_history_and_restart_unchanged(tmp_path):
    serial = _stretch(steps=21)
    reference = serial.solve()
    def observe(step, _):
        energy, tools = step.diagnostics()
        assert energy == step.state.energy and tools == {}
        calls.append(step.increment)

    parallel, calls = _stretch(steps=21), []
    parallel.solve(until=9, workers=2, accepted=observe, every=4)
    path = parallel.save(tmp_path / "window.npz", path_identity="segments")
    fresh = _stretch(steps=21)
    fresh.load(path, path_identity="segments")
    after = fresh.solve(workers=1, accepted=observe, every=4)
    assert calls == [4, 8, 9, 12, 16, 20, 21]
    assert reference.energy == after.energy
    for attr in ("u", "v", "a", "layers"):
        np.testing.assert_array_equal(getattr(reference, attr), getattr(after, attr))
    with pytest.raises(ValueError, match="workers"):
        _stretch().solve(workers=0)


def test_missing_native_element_has_an_actionable_preflight_without_substitution(monkeypatch):
    import agentfem
    model, sheet = _blank()
    # An older wheel may have the other shell kernels but not the director.
    monkeypatch.setattr(agentfem, "_hill_surface", object(), raising=False)
    options = dict(dt=.001, density=1000., steps=3)
    info = models.step_capability(model, target=sheet, options=options)
    assert not info["ready"] and not model.steps
    assert "native shell extension" in info["readiness_issues"][0]["message"]
    with pytest.raises(RuntimeError, match="native shell extension"):
        model.step(target=sheet, **options)
    assert not model.steps


def test_initial_rates_match_the_mixed_field():
    _require_native()
    model, sheet = _blank()
    def rates(x):
        return np.vstack((x[0], 0.*x[0], x[1])), (.2, -.4, 0.)
    step = model.step(target=sheet, density=1000., dt=.001, steps=3, initial_velocity=rates)
    x, y, _ = sheet.domain.geometry.x.T
    np.testing.assert_allclose(step.state.v[:, :3], np.column_stack((x, x*0, y)), atol=1e-15)
    # d_dot = omega cross ez, in geometry order after DOF reordering.
    np.testing.assert_allclose(step.state.v[:, 3:], np.tile([-.4, -.2, 0.], (len(x), 1)))


@pytest.mark.parametrize("rates", [
    lambda x: np.zeros_like(x),
    lambda x: ((1., 2.), (0., 0., 0.)),
    lambda x: ((0., 0., 0.), (0., 0., 1.)),
])
def test_invalid_initial_rates_do_not_register_a_step(rates):
    model, sheet = _blank()
    with pytest.raises(ValueError, match="rate|drilling"):
        model.step(target=sheet, density=1000., dt=.001, steps=3, initial_velocity=rates)
    assert not model.steps


def test_load_rejects_damaged_clock_and_payload_before_commit(tmp_path):
    base = _stretch()
    base.solve(until=2)
    original = base.save(tmp_path/"intact.npz", path_identity="stretch")
    fresh = _stretch()
    with np.load(original, allow_pickle=False) as archive:
        data = dict(archive)
    damaged = tmp_path/"damaged.npz"
    for change in ({"index": 2.9}, {"index": [2]}, {"index": True}, {"index": 6},
                   {"digest": [data["digest"]]}, {"fields": data["fields"][:-1]}):
        np.savez(damaged, **{**data, **change})
        with pytest.raises(ValueError, match="checkpoint"):
            fresh.load(damaged, path_identity="stretch")
        assert fresh.increment == 0
        np.testing.assert_array_equal(fresh.state.layers, 0.)
    fresh.load(original, path_identity="stretch")
    np.testing.assert_array_equal(fresh.solve().layers, base.solve().layers)
