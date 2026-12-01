# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent, predeclared Gate B; synthetic SI inputs, no parameter fit."""

import numpy as np
import json
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from agentfem import constitutive, constraints, fields, mesh, models, solvers, steps, studies, units


def make_step(count=8, activation_energy=0., fraction=.9, nx=1, conduction=False,
              model_units=None, alpha=0., temperature_value=400., plain_norton=False,
              registered_thermal=False,
              restrained=False, sign=1., comm=None, time_exponent=0., temperature_degree=1,
              cell_type="hexahedron", heat_capacity=4.e4, creep_coefficient=1.e-3,
              **options):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    length = .01 if conduction else 1.
    width = .001 if conduction else 1.
    domain = dmesh.create_box(MPI.COMM_SELF if comm is None else comm, [[0., 0., 0.], [length, width, width]],
                             [nx, 1, 1], cell_type=getattr(dmesh.CellType, cell_type))
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si() if model_units is None else model_units)
    u = model.field(fields.displacement(domain))
    temperature = fields.temperature(domain, degree=temperature_degree)
    if callable(temperature_value):
        temperature.value.interpolate(temperature_value)
    else:
        temperature.value.x.array[:] = temperature_value
    elastic = constitutive.thermoelastic(young=2.e11, poisson=.3, density=4000.,
        thermal_expansion=alpha, conductivity=10., specific_heat=heat_capacity/4000., reference_temperature=400.)
    factory = constitutive.isotropic_power_law if plain_norton else constitutive.isotropic_arrhenius_power_law
    extra = {} if plain_norton else {"reference_temperature": 400., "activation_energy": activation_energy}
    material = model.material(factory(elastic=elastic, coefficient=creep_coefficient,
        reference_stress=1.e8, stress_exponent=3., time_exponent=time_exponent, **extra))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i+1), component=i, value=0.)
    right = mesh.face(domain, axis="x", value=length, tag=4)
    if restrained:
        model.fix(u, on=right, component=0, value=sign*.0005*length)
    else:
        model.traction((sign*1.e8, 0., 0.), on=right)
    u.value.interpolate(lambda x: sign*np.asarray((.0005*x[0], -.00015*x[1], -.00015*x[2])))
    thermal = ()
    if conduction:
        thermal = tuple(constraints.dirichlet(temperature, on=face, value=400.)
                        for face in (mesh.face(domain, axis="x", value=0., tag=5), right))
        if registered_thermal:
            for item in thermal:
                model.constraint(item)
            thermal = ()
    return model.step(target=u, temperature=temperature, duration=2.,
        heat_fraction=fraction, thermal_constraints=thermal, progress=False,
        incrementation=steps.fixed(count),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-6), **options)


def test_constant_source_adiabatic(record_property):
    step = make_step()
    result = step.solve_result()
    np.testing.assert_allclose(step.temperature.value.x.array, 404.5, rtol=0., atol=1.e-8)
    np.testing.assert_allclose(step.state.creep_strain.values[:, 0, 0], .002, rtol=1.e-8, atol=1.e-12)
    rows = step._heat_coupling.history
    record_property("heat_balance_max", max(row["heat_balance_relative"] for row in rows))
    assert max(row["heat_balance_relative"] for row in rows) < 1.e-8
    assert result.fields["TEMP"].unit == "K"
    assert result.histories["generated_heat_increment"].unit == "J"


def reference_temperature():
    factor = 40000./8.31446261815324
    rate = lambda t: 1.e-3*np.exp(factor*(1./400.-1./t))
    root = brentq(lambda t: quad(lambda x: 1./rate(x), 400., t, epsabs=1.e-9)[0] - .9*1.e8*2./4.e4,
                  400., 420., xtol=1.e-12)
    ode = solve_ivp(lambda t, y: [.9*1.e8*rate(y[0])/4.e4], (0., 2.), [400.],
                    method="DOP853", rtol=1.e-12, atol=1.e-12)
    assert ode.success and abs(ode.y[0, -1]-root) < 1.e-8
    return root


def test_arrhenius_feedback_refines(record_property):
    expected = reference_temperature()
    expected_creep = 4.e4*(expected-400.)/(.9*1.e8)
    errors = []
    for count in (64, 128, 256):
        step = make_step(count, activation_energy=40000.)
        step.solve()
        errors.append([abs(np.mean(step.temperature.value.x.array)-expected)/(expected-400.),
                       abs(np.mean(step.state.creep_strain.values[:, 0, 0])/expected_creep-1.)])
        assert max(row["heat_balance_relative"] for row in step._heat_coupling.history) < 1.e-8
    record_property("temperature_creep_errors_64_128_256", json.dumps(np.asarray(errors).tolist()))
    record_property("independent_temperature_kelvin", expected)
    assert np.all(np.diff(errors, axis=0) < 0.)
    assert np.max(errors[-1]) < .01


def test_zero_conversion_matches_isothermal():
    step = make_step(fraction=0.)
    step.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, 400., atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(step.state.creep_strain.values[:, 0, 0], .002, rtol=1.e-8, atol=1.e-12)
    assert sum(row["generated_heat_increment"] for row in step._heat_coupling.history) == 0.


def test_time_hardening_heat_preserves_physical_clock(tmp_path, record_property):
    errors = []
    for count in (32, 64, 128):
        full = make_step(count, time_exponent=1.)
        full.solve()
        rise = float(np.mean(full.temperature.value.x.array))-400.
        assert rise == pytest.approx(4.5*(1.+1./count), abs=1.e-8)
        errors.append(abs(rise/4.5-1.))
    record_property("continuous_temperature_errors_32_64_128", errors)
    assert all(b < a for a, b in zip(errors, errors[1:])) and errors[-1] < .01
    partial = make_step(128, time_exponent=1.)
    partial.solve(until=1.)
    saved = partial.save_checkpoint(tmp_path / "time-hardening.npz")
    restored = make_step(128, time_exponent=1.)
    restored.load_checkpoint(saved)
    restored.solve()
    np.testing.assert_allclose(restored.temperature.value.x.array, full.temperature.value.x.array,
                               rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(restored.state.creep_strain.values, full.state.creep_strain.values,
                               rtol=1.e-10, atol=1.e-12)


def test_joint_checkpoint_and_changed_heat_fraction(tmp_path):
    full = make_step(activation_energy=40000.)
    full.solve()
    partial = make_step(activation_energy=40000.)
    partial.solve(until=1.)
    saved = partial.save_checkpoint(tmp_path / "coupled.npz")
    recovered = make_step(activation_energy=40000.)
    recovered.load_checkpoint(saved)
    recovered.solve()
    np.testing.assert_allclose(recovered.solution.x.array, full.solution.x.array, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(recovered.temperature.value.x.array, full.temperature.value.x.array, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(recovered.state.creep_strain.values, full.state.creep_strain.values, rtol=1.e-10, atol=1.e-12)
    for a, b in zip(recovered._heat_coupling.history, full._heat_coupling.history):
        for key in ("generated_heat_increment", "thermal_storage_increment", "boundary_heat_outflow_increment"):
            assert a[key] == pytest.approx(b[key], rel=1.e-10, abs=1.e-12)
    changed = make_step(activation_energy=40000., fraction=.8)
    before = changed.temperature.value.x.array.copy()
    with pytest.raises(ValueError, match="identity differs"):
        changed.load_checkpoint(saved)
    np.testing.assert_array_equal(before, changed.temperature.value.x.array)
    with pytest.raises(ValueError, match="serial layout"):
        partial.save_checkpoint(tmp_path / "portable", portable=True)


@pytest.mark.parametrize("phase", ["mechanics", "heat", "balance", "commit"])
def test_failed_window_restores_both_fields_and_heat(phase, monkeypatch):
    step = make_step(activation_energy=40000.)
    step.solve(until=.25)
    before = (step.solution.x.array.copy(), step.temperature.value.x.array.copy(),
              step.state.creep_strain.values.copy(), list(step._heat_coupling.history))
    target, name = {
        "mechanics": (step, "_solve_mechanical_increment"),
        "heat": (step._heat_coupling, "_solve_heat"),
        "balance": (step._heat_coupling, "_heat_balance"),
        "commit": (step._heat_coupling, "commit"),
    }[phase]
    original = getattr(target, name)
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt("injected coupled failure")
    monkeypatch.setattr(target, name, interrupt)
    with pytest.raises(KeyboardInterrupt, match="coupled failure"):
        step.solve(until=.5)
    np.testing.assert_array_equal(step.solution.x.array, before[0])
    np.testing.assert_array_equal(step.temperature.value.x.array, before[1])
    np.testing.assert_array_equal(step.state.creep_strain.values, before[2])
    assert step.accepted_time == .25 and step._heat_coupling.history == before[3]
    assert len(step.energy_history) == 1
    monkeypatch.setattr(target, name, original)
    step.solve()
    full = make_step(activation_energy=40000.)
    full.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, full.temperature.value.x.array, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(step.state.creep_strain.values, full.state.creep_strain.values, rtol=1.e-10, atol=1.e-12)


def conducting_reference(x, time, terms=4001, windows=None):
    n = np.arange(1, terms, 2, dtype=float)
    L, k, capacity, power = .01, 10., 4.e4, 9.e4
    eigenvalue = k*n*n*np.pi**2/(capacity*L*L)
    decay = eigenvalue*time if windows is None else np.sum(np.log1p(np.outer(windows, eigenvalue)), axis=0)
    return float(np.sum(4.*power*L**2/(k*np.pi**3*n**3)
        *(-np.expm1(-decay))*np.sin(n*np.pi*x/L)))


def conduction_errors(nx, count):
    step = make_step(count, nx=nx, conduction=True)
    coordinates = step.temperature.space.tabulate_dof_coordinates()
    errors = []
    spatial = []
    for time in (.05, .1, .5, 2.):
        step.solve(until=time)
        for x in (.0025, .005, .0075):
            selected = np.isclose(coordinates[:, 0], x, rtol=0., atol=1.e-12)
            assert np.any(selected)
            values = step.temperature.value.x.array[selected]
            expected = conducting_reference(x, time)
            assert abs(expected-conducting_reference(x, time, 8001)) < 1.e-9
            errors.append(float(np.max(abs(values-400.-expected))/.1125))
            discrete = conducting_reference(x, time, windows=[row.end_time-row.start_time for row in step.accepted_increments])
            spatial.append(float(np.max(abs(values-400.-discrete))/.1125))
    assert max(row["heat_balance_relative"] for row in step._heat_coupling.history) < 1.e-8
    return max(errors), max(spatial)


def test_conducting_source_space_and_time_refinement(record_property):
    spatial = [conduction_errors(nx, 512) for nx in (8, 16, 32)]
    temporal = [conduction_errors(32, count)[0] for count in (128, 256)] + [spatial[-1][0], conduction_errors(32, 1024)[0]]
    record_property("combined_and_space_only_errors_8_16_32", json.dumps(spatial))
    record_property("temporal_errors_128_256_512_1024", json.dumps(temporal))
    assert spatial[-1][1] < .01 and temporal[-1] < .01
    assert all(b[1] < a[1] for a, b in zip(spatial, spatial[1:]))
    assert all(b < a for a, b in zip(temporal, temporal[1:]))


@pytest.mark.parametrize("fraction", [-.1, 1.1, float("nan"), float("inf")])
def test_invalid_heat_fraction_rejected(fraction):
    with pytest.raises(ValueError, match="heat_fraction"):
        make_step(fraction=fraction)


@pytest.mark.parametrize("options, message", [
    ({"alpha": 1.e-5}, "zero thermal expansion"),
    ({"model_units": units.n_mm_mpa()}, "units.si"),
    ({"temperature_value": -1.}, "positive in kelvin"),
    ({"coupling_options": {"rtol": 0.}}, "tolerances"),
    ({"coupling_options": {"max_iterations": 1.5}}, "integer"),
    ({"coupling_options": {"relaxation": 1.1}}, "relaxation"),
    ({"coupling_options": {"unknown": 1.}}, "Unknown coupling"),
])
def test_unsupported_input_rejected(options, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        make_step(**options)


def test_plain_norton_heat_and_solver_resource_release():
    step = make_step(plain_norton=True)
    step.solve(until=1.)
    assert step._heat_coupling._solver is None
    step.solve()
    assert step._heat_coupling._solver is None
    np.testing.assert_allclose(step.temperature.value.x.array, 404.5, atol=1.e-8, rtol=0.)


def test_quadratic_temperature_selects_sufficient_quadrature(tmp_path):
    from agentfem import results
    step = make_step(temperature_degree=2)
    assert step.state.degree >= 4
    step.solve_result(output=tmp_path / "results.xdmf", strict_output=True)
    np.testing.assert_allclose(step.temperature.value.x.array, 404.5, atol=1.e-8, rtol=0.)
    frame = results.read_visualization_frame(tmp_path / "results.xdmf")
    assert "U" in frame.point_data
    np.testing.assert_allclose(frame.point_data[step.temperature.value.name], 404.5, atol=1.e-8, rtol=0.)


def test_quadratic_temperature_conduction_matches_steady_profile():
    step = make_step(64, conduction=True, nx=2, temperature_degree=2)
    step.solve()
    x = step.temperature.space.tabulate_dof_coordinates()[:, 0]
    # At 2 s the continuous first Fourier mode is suppressed by exp(-49.35).
    expected = 400.+9.e4/(2.*10.)*x*(.01-x)
    np.testing.assert_allclose(step.temperature.value.x.array, expected, atol=1.e-8, rtol=0.)


def test_underintegrated_temperature_capacity_is_rejected():
    with pytest.raises(ValueError, match="temperature capacity"):
        make_step(temperature_degree=2, quadrature_degree=2)


@pytest.mark.parametrize("fraction", [0., .5, 1.])
@pytest.mark.parametrize("temperature_degree", [1, 2])
def test_tetrahedral_heat_conversion_matches_exact_solution(fraction, temperature_degree):
    step = make_step(count=4, cell_type="tetrahedron", fraction=fraction,
                     temperature_degree=temperature_degree)
    step.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, 400.+5.*fraction,
                               atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(step.state.creep_strain.values[:, 0, 0], .002,
                               atol=1.e-12, rtol=1.e-8)
    generated = sum(row["generated_heat_increment"] for row in step._heat_coupling.history)
    assert generated == pytest.approx(fraction*2.e5, rel=1.e-8, abs=1.e-10)


def test_nonuniform_feedback_uses_local_temperature_and_current_stress():
    from dolfinx import fem
    step = make_step(count=4, nx=4, activation_energy=40000.,
                     temperature_value=lambda x: 400.+10.*x[0])
    step.solve()
    # Independent pointwise constitutive identity, not a second FEM solution.
    # The input gradient makes a cell/global-mean temperature shortcut visible.
    domain = step.state.domain
    cells = np.arange(domain.topology.index_map(3).size_local, dtype=np.int32)
    expression = fem.Expression(step.temperature.value, step.state.stress.points)
    temperatures = expression.eval(domain, cells).reshape(-1)
    stress = step.state.stress.values
    deviator = stress-np.trace(stress, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3.
    equivalent = np.sqrt(1.5*np.einsum("nij,nij->n", deviator, deviator))
    rate = .001*np.exp(40000./8.31446261815324*(1./400.-1./temperatures))*(equivalent/1.e8)**3
    expected_power = .9*equivalent*rate
    assert np.ptp(expected_power) > 1000.
    np.testing.assert_allclose(step._heat_coupling.source.values, expected_power,
                               rtol=1.e-8, atol=1.e-6)
    assert max(row["free_thermal_residual_relative"] for row in step._heat_coupling.history) < 1.e-8


def test_outer_rejection_uses_ordinary_cutback(monkeypatch):
    step = make_step(activation_energy=40000.)
    step.incrementation = steps.automatic(initial=.125, maximum=.125, minimum=.01,
                                           cutback_factor=.5, max_increments=40)
    original = step._heat_coupling._iteration.run
    calls = []
    def reject_once(*args, **kwargs):
        calls.append(step.accepted_time)
        if len(calls) == 1:
            raise RuntimeError("AFM-COUPLING-001: injected exhausted iteration")
        return original(*args, **kwargs)
    monkeypatch.setattr(step._heat_coupling._iteration, "run", reject_once)
    step.solve()
    assert not step.attempted_increments[0].converged
    assert len(step._heat_coupling.history) == len(step.accepted_increments)
    assert step.accepted_increments[0].end_time == .125
    assert step.accepted_time == 2.
    assert step._heat_coupling._solver is None
    # Verify against an unperturbed path with exactly the accepted stations.
    full = make_step(activation_energy=40000.)
    full.incrementation = steps.FixedIncrementation(tuple(row.end_factor for row in step.accepted_increments))
    full.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, full.temperature.value.x.array, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(step.state.creep_strain.values, full.state.creep_strain.values, rtol=1.e-10, atol=1.e-12)


def test_underrelaxation_preserves_accepted_solution():
    direct = make_step(activation_energy=40000.)
    relaxed = make_step(activation_energy=40000., coupling_options={"relaxation": .5})
    direct.solve()
    relaxed.solve()
    np.testing.assert_allclose(relaxed.temperature.value.x.array, direct.temperature.value.x.array,
                               rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(relaxed.state.creep_strain.values, direct.state.creep_strain.values,
                               rtol=1.e-10, atol=1.e-12)
    assert sum(row["outer_iterations"] for row in relaxed._heat_coupling.history) > sum(
        row["outer_iterations"] for row in direct._heat_coupling.history)


def test_actual_outer_exhaustion_does_not_commit():
    step = make_step(activation_energy=40000., coupling_options={"max_iterations": 1})
    before_u = step.solution.x.array.copy()
    before_ce = step.state.creep_strain.values.copy()
    with pytest.raises(RuntimeError):
        step.solve()
    assert step.accepted_time == 0.
    assert step._heat_coupling.history == [] and step.energy_history == []
    assert step._heat_coupling._solver is None
    np.testing.assert_array_equal(step.solution.x.array, before_u)
    np.testing.assert_array_equal(step.state.creep_strain.values, before_ce)
    np.testing.assert_array_equal(step.temperature.value.x.array, 400.)


def test_real_outer_cutback_recovers_on_smaller_physical_windows():
    step = make_step(activation_energy=40000., coupling_options={"max_iterations": 8})
    step.incrementation = steps.automatic(initial=1., maximum=1., minimum=1./64,
                                          cutback_factor=.5, max_increments=128)
    step.solve()
    assert any(not row.converged for row in step.attempted_increments)
    assert step.accepted_time == 2.
    assert len(step._heat_coupling.history) == len(step.accepted_increments)
    replay = make_step(activation_energy=40000.)
    replay.incrementation = steps.FixedIncrementation(tuple(row.end_factor for row in step.accepted_increments))
    replay.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, replay.temperature.value.x.array,
                               rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(step.state.creep_strain.values, replay.state.creep_strain.values,
                               rtol=1.e-10, atol=1.e-12)


def test_standard_output_contains_solved_temperature(tmp_path):
    from agentfem import results
    step = make_step(material_points=(results.material_point("a", cell=0),))
    result = step.solve_result(output=tmp_path / "results.xdmf", strict_output=True)
    dataset = results.inspect_visualization(tmp_path / "results.xdmf")
    assert dataset["saved_times"] == [2.]
    frame = results.read_visualization_frame(tmp_path / "results.xdmf", frame=0)
    temperature_name = step.temperature.value.name
    assert temperature_name in frame.point_data and "U" in frame.point_data
    np.testing.assert_allclose(frame.point_data[temperature_name], 404.5, atol=1.e-8, rtol=0.)
    assert "CREEP_HEAT_POWER_CELL" in frame.cell_data
    np.testing.assert_allclose(result.histories["a.TEMP"].values, 400.+2.25*np.asarray(result.histories["a.TEMP"].abscissa), atol=1.e-8, rtol=0.)


def test_registered_temperature_supports_are_routed_to_heat():
    separate = make_step(4, conduction=True, nx=4)
    registered = make_step(4, conduction=True, nx=4, registered_thermal=True)
    separate.solve()
    registered.solve()
    np.testing.assert_allclose(registered.temperature.value.x.array, separate.temperature.value.x.array, rtol=1.e-12, atol=1.e-12)
    np.testing.assert_allclose(registered.solution.x.array, separate.solution.x.array, rtol=1.e-12, atol=1.e-12)


def test_changed_thermal_support_rejected_without_state_advance():
    step = make_step(4, conduction=True, nx=4)
    step.solve(until=.5)
    coupling = step._heat_coupling
    before = coupling.snapshot(full=True)
    coupling.bcs[0].g.value[...] = 410.
    with pytest.raises(ValueError, match="unchanged thermal boundary"):
        step.solve()
    assert step.accepted_time == .5
    np.testing.assert_array_equal(step.temperature.value.x.array, before[0])
    assert coupling.history == before[3]
    coupling.bcs[0].g.value[...] = 400.
    step.solve()
    reference = make_step(4, conduction=True, nx=4)
    reference.solve()
    np.testing.assert_allclose(step.temperature.value.x.array, reference.temperature.value.x.array,
                               rtol=1.e-12, atol=1.e-12)


def test_mpi_feedback_rejects_collectively():
    from mpi4py import MPI
    if MPI.COMM_WORLD.size == 1:
        pytest.skip("requires multiple MPI ranks")
    with pytest.raises((ValueError, NotImplementedError), match="serial"):
        make_step(comm=MPI.COMM_WORLD, nx=4)


@pytest.mark.parametrize("field", ["coupled_temperature", "coupled_heat_power", "coupled_heat_history"])
def test_corrupt_joint_checkpoint_restores_live_state(tmp_path, field):
    from agentfem.checkpointing import atomic_savez
    step = make_step()
    step.solve(until=1.)
    saved = step.save_checkpoint(tmp_path / "valid.npz")
    with np.load(saved, allow_pickle=False) as data:
        contents = {name: data[name].copy() for name in data.files}
    contents[field] = "[]" if field == "coupled_heat_history" else np.full_like(contents[field], np.nan)
    corrupted = tmp_path / "corrupt.npz"
    atomic_savez(corrupted, **contents)
    receiver = make_step()
    receiver.solve(until=.25)
    before = (receiver.solution.x.array.copy(), receiver.state.creep_strain.values.copy(),
              receiver.temperature.value.x.array.copy(), list(receiver._heat_coupling.history))
    with pytest.raises(ValueError):
        receiver.load_checkpoint(corrupted)
    assert receiver.accepted_time == .25
    np.testing.assert_array_equal(receiver.solution.x.array, before[0])
    np.testing.assert_array_equal(receiver.state.creep_strain.values, before[1])
    np.testing.assert_array_equal(receiver.temperature.value.x.array, before[2])
    assert receiver._heat_coupling.history == before[3]


@pytest.mark.parametrize("change", ["missing", "energy", "residual", "iterations"])
def test_finite_but_inconsistent_heat_checkpoint_rejected(tmp_path, change):
    from agentfem.checkpointing import atomic_savez
    step = make_step()
    step.solve(until=1.)
    saved = step.save_checkpoint(tmp_path / "valid.npz")
    with np.load(saved, allow_pickle=False) as data:
        contents = {name: data[name].copy() for name in data.files}
    history = json.loads(str(contents["coupled_heat_history"]))
    if change == "missing":
        del history[0]["heat_balance_scale"]
    elif change == "energy":
        history[0]["generated_heat_increment"] += 100.
    elif change == "residual":
        history[0]["free_thermal_residual_relative"] = .1
    else:
        history[0]["outer_iterations"] = 0
    contents["coupled_heat_history"] = json.dumps(history)
    atomic_savez(tmp_path / "corrupt.npz", **contents)
    receiver = make_step()
    receiver.solve(until=.25)
    before = receiver._heat_coupling.snapshot(full=True)
    with pytest.raises(ValueError, match="Coupled heat history"):
        receiver.load_checkpoint(tmp_path / "corrupt.npz")
    assert receiver.accepted_time == .25
    np.testing.assert_array_equal(receiver.temperature.value.x.array, before[0])
    assert receiver._heat_coupling.history == before[3]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_coupled_relaxation_separates_physical_heat_from_integration_defect(sign, record_property):
    from agentfem import results
    E, capacity, beta, initial = 2.e11, 4.e4, .9, sign*1.e8
    def temperature(stress):
        return 400.+beta*(initial**2-stress**2)/(2.*E*capacity)
    def rhs(t, stress):
        rate = 1.e-3*np.exp(40000./8.31446261815324*(1./400.-1./temperature(stress)))
        return -E*rate*(stress/1.e8)**3
    oracle, check = [solve_ivp(rhs, (0., 2.), [initial], method=method,
                             rtol=1.e-11, atol=1.e-4, dense_output=True) for method in ("DOP853", "Radau")]
    assert oracle.success and check.success
    np.testing.assert_allclose(oracle.sol(np.linspace(0., 2., 129)), check.sol(np.linspace(0., 2., 129)), rtol=1.e-9, atol=1.e-3)
    rise = temperature(oracle.y[0, -1])-400.
    errors = []
    for count in (64, 128, 256):
        step = make_step(count, activation_energy=40000., restrained=True, sign=sign,
                         material_points=(results.material_point("a", cell=0),))
        result = step.solve_result()
        stress = result.histories["a.S"].values[:, 0, 0]
        times = result.histories["a.S"].abscissa
        measured_temperature = result.histories["a.TEMP"].values
        expected_stress = oracle.sol(times)[0]
        errors.append([float(np.max(abs(stress-expected_stress))/abs(initial)),
                       float(np.max(abs(measured_temperature-temperature(expected_stress)))/rise)])
        heat = sum(row["generated_heat_increment"] for row in step._heat_coupling.history)
        actual_rise = float(np.mean(step.temperature.value.x.array))-400.
        assert heat == pytest.approx(capacity*actual_rise, rel=1.e-8)
        defect = float(np.sum(np.diff(np.r_[initial, stress])**2)/(2.*E))
        lost_elastic = (initial**2-stress[-1]**2)/(2.*E)
        assert lost_elastic-heat/beta == pytest.approx(defect, rel=1.e-8, abs=1.e-7)
        assert heat == pytest.approx(beta*step.energy_history[-1].creep_dissipation, rel=1.e-10)
        assert all(row["generated_heat_increment"] >= 0. for row in step._heat_coupling.history)
    record_property("stress_and_temperature_errors_64_128_256", errors)
    record_property("continuous_final_temperature_rise", float(rise))
    assert np.all(np.diff(errors, axis=0) < 0.)
    assert max(errors[-1]) < .01
