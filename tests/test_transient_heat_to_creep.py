# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""A solved uniform temperature ramp, independent creep integral and restart."""
import numpy as np
import pytest
from mpi4py import MPI
from scipy.integrate import quad, solve_ivp

from agentfem import assessments, constitutive, fields, mesh, models, results, solvers, steps, studies, units


def heated_step(increments, *, material_points=(), restrained=False):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    heat = models.create(study=studies.transient_heat_transfer(dimension=3), mesh=domain,
                         units=units.n_mm_mpa())
    temperature = heat.field(fields.temperature(domain, value=400.))
    heat.material(constitutive.thermoelastic(
        young=200000., poisson=.3, density=1., thermal_expansion=0.,
        conductivity=1., specific_heat=1., reference_temperature=400.))
    heat.heat_source(25., target=temperature)
    thermal = heat.step(target=temperature, dt=.25, steps=8, progress=False,
                       solver_options=solvers.LinearSolverOptions(ksp_type="preonly", pc_type="lu"))
    path = thermal.capture_history(name="temperature", unit="K")
    heat_result = thermal.solve_result(history=(results.probe_history(
        "temperature", at=(.5, .5, .5), unit="K"),))
    measured = heat_result.histories["temperature"]
    np.testing.assert_allclose(measured.values, 400.+25.*np.asarray(measured.abscissa),
                               atol=1.e-9, rtol=0.)
    assert path.coordinate_unit == "s"

    solid = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = solid.field(fields.displacement(domain))
    elastic = dict(young=200000., poisson=.3, density=1.)
    if restrained:
        elastic = dict(elastic=constitutive.thermoelastic(
            **elastic, thermal_expansion=1.e-5, conductivity=1., specific_heat=1.,
            reference_temperature=400.))
    solid.material(constitutive.isotropic_arrhenius_power_law(
        **elastic, coefficient=1.e-4,
        reference_stress=100., stress_exponent=3., activation_energy=40000.,
        reference_temperature=400.))
    for component, axis in enumerate(("x", "y", "z")):
        solid.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component)
    right = mesh.face(domain, axis="x", value=1., tag=4)
    if restrained:
        solid.fix(u, on=right, component=0, value=0.)
    else:
        solid.traction((100., 0., 0.), on=right)
    return solid.step(target=u, temperature=path, duration=2.,
                      material_points=material_points,
                      incrementation=steps.fixed(increments), progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-9))


def test_solved_ramp_to_creep_converges_to_independent_integral(record_property):
    expected, quadrature_error = quad(
        lambda t: 1.e-4*np.exp(40000./8.31446261815324*(1./400.-1./(400.+25.*t))),
        0., 2., epsabs=1.e-13, epsrel=1.e-12)
    assert quadrature_error < 1.e-13
    errors = []
    for count in (32, 64, 128, 256):
        step = heated_step(count)
        result = step.solve_result()
        strain = step.state.creep_strain.values[:, 0, 0]
        errors.append(float(np.max(abs(strain-expected))/expected))
        np.testing.assert_allclose(step.state.stress.values[:, 0, 0], 100., atol=1.e-7, rtol=0.)
        assert result.histories["minimum_creep_temperature"].latest == pytest.approx(450., abs=1.e-9)
        assert result.histories["minimum_creep_temperature"].abscissa_unit == "s"
    record_property("relative_creep_errors_32_64_128_256", errors)
    record_property("independent_final_axial_creep_strain", expected)
    assert all(1.8 < left/right < 2.2 for left, right in zip(errors, errors[1:]))
    assert errors[-1] < .005


def test_restrained_heating_stress_and_creep_match_independent_ode(record_property):
    young, alpha = 200000., 1.e-5

    def rhs(time, stress):
        rate = 1.e-4*np.exp(40000./8.31446261815324*(1./400.-1./(400.+25.*time)))
        return -young*(alpha*25. + rate*(stress/100.)**3)

    reference = solve_ivp(rhs, (0., 2.), [0.], method="DOP853", dense_output=True,
                          rtol=1.e-11, atol=1.e-12)
    assert reference.success
    errors = []
    for count in (32, 64, 128):
        step = heated_step(count, restrained=True,
                           material_points=(results.material_point("a", cell=0),))
        result = step.solve_result()
        history = result.histories["a.S"]
        expected = reference.sol(history.abscissa)[0]
        errors.append(float(np.max(abs(history.values[:, 0, 0]-expected))/100.))
        assert np.max(history.values[:, 0, 0]) <= 0.
        np.testing.assert_allclose(step.state.stress.values[:, 1:, 1:], 0., atol=1.e-6, rtol=0.)
        expected_ce = -reference.sol(2.)[0]/young-alpha*50.
        creep_error = float(np.max(abs(step.state.creep_strain.values[:, 0, 0]-expected_ce))/.0005)
    record_property("restrained_stress_errors_32_64_128", errors)
    record_property("independent_final_stress_MPa", float(reference.sol(2.)[0]))
    record_property("final_creep_error_normalized_by_thermal_strain", creep_error)
    assert all(1.7 < left/right < 2.2 for left, right in zip(errors, errors[1:]))
    assert errors[-1] < .01
    assert creep_error < .01


def test_solved_temperature_history_creep_restart(tmp_path):
    points = (results.material_point("a", cell=0),)
    full = heated_step(64, material_points=points)
    full_result = full.solve_result()
    partial = heated_step(64, material_points=points)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path / "heated-ramp.npz")
    resumed = heated_step(64, material_points=points)
    resumed.load_checkpoint(checkpoint)
    resumed_result = resumed.solve_result()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(resumed.state.creep_strain.values, full.state.creep_strain.values,
                               atol=1.e-12, rtol=0.)
    for channel in ("S", "E", "CE", "CEEQ", "TEMP"):
        expected = full_result.histories[f"a.{channel}"]
        actual = resumed_result.histories[f"a.{channel}"]
        np.testing.assert_array_equal(actual.abscissa, expected.abscissa)
        np.testing.assert_allclose(actual.values, expected.values, atol=1.e-9, rtol=1.e-11)
        assert actual.unit == expected.unit


def test_solved_ramp_accepted_point_history_to_life(record_property):
    step = heated_step(32, material_points=(results.material_point("a", cell=0),
                                           results.material_point("b", cell=1)))
    result = step.solve_result()
    stress = result.histories["a.S"]
    start, end = float(stress.abscissa[0]), float(stress.abscissa[-1])
    assert start == 2./32.  # Do not invent a time-zero equilibrium sample.
    original = stress.values.copy()
    expected, error = quad(
        lambda t: 1.e-3*np.exp(40000./8.31446261815324*(1./400.-1./(400.+25.*t))),
        start, end, epsabs=1.e-13, epsrel=1.e-12)
    assert error < 1.e-13

    def rupture_time(sigma, temperature):
        return 1000.*(100./sigma)**3*np.exp(
            -40000./8.31446261815324*(1./400.-1./temperature))

    options = dict(
        stress_history="a.S", temperature_history="a.TEMP", stress_component=(0, 0),
        dwells=(assessments.DwellInterval(start, end),),
        rupture_time=rupture_time,
        rupture_source="Synthetic verification: tR(100 MPa,400 K)=1000 s; n=3; Q=40000 J/mol",
        stress_unit=stress.unit, time_unit=stress.abscissa_unit,
        stress_measure="signed Cauchy 11", maximum_source_interval=2./32.)
    errors = []
    for subdivisions in (1, 2, 4):
        assessment = assessments.creep_damage_from_result(
            result, **options, quadrature_subdivisions=subdivisions)
        errors.append(abs(assessment.damage-expected)/expected)
        identity = assessment.as_dict()["material_point_source"]
        assert identity["point"]["cell"] == 0
        assert assessment.maximum_stress_sample_interval == 2./32.
    record_property("independent_damage_on_recorded_interval", expected)
    record_property("damage_errors_subdivisions_1_2_4", errors)
    assert all(3.5 < left/right < 4.5 for left, right in zip(errors, errors[1:]))
    assert errors[-1] < 1.e-5
    np.testing.assert_array_equal(stress.values, original)
    with pytest.raises(ValueError, match="same recorded material point"):
        assessments.creep_damage_from_result(result, **{**options, "temperature_history": "b.TEMP"})
    with pytest.raises(ValueError):
        assessments.creep_damage_from_result(result, **{
            **options, "dwells": (assessments.DwellInterval(0., end),)})
