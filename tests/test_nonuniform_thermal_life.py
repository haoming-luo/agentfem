# SPDX-License-Identifier: Apache-2.0
"""Nonuniform solved heat field, shear relaxation, and same-point life checks."""
import numpy as np
import pytest
from mpi4py import MPI
from scipy.integrate import quad
from scipy.optimize import brentq

from agentfem import assessments, constitutive, fields, mesh, models, results, solvers, steps, studies, units
from agentfem.constitutive.fatigue import BasquinCurve, assess_history

G = 200000./2.6
TAU0 = 50.


def coefficient(temperature):
    return 1.e-4*np.exp(40000./8.31446261815324*(1./400.-1./temperature))


ABAR = quad(lambda x: coefficient(400.+50.*x), 0., 1., epsabs=1.e-14)[0]
K = 9.*G*ABAR/100.**3


def exact_stress(time):
    return (TAU0**-2+2.*K*np.asarray(time))**-.5


def discrete_stress(count):
    tau = TAU0
    for _ in range(count):
        old = tau
        tau = brentq(lambda x, previous=old: x+K*(2./count)*x**3-previous, 0., old, xtol=1.e-13)
    return tau


def build(cells=8, increments=64):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (cells, 1, 1),
                         cell_type='hexahedron', comm=MPI.COMM_SELF)
    left, right = (mesh.face(domain, axis='x', value=x, tag=i+1) for i, x in enumerate((0., 1.)))
    heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain,
                         units=units.n_mm_mpa())
    temperature = heat.field(fields.temperature(domain, value=400.))
    heat.material(constitutive.thermoelastic(young=200000., poisson=.3, density=1.,
        thermal_expansion=0., conductivity=1., specific_heat=1., reference_temperature=400.))
    heat.prescribed_temperature(temperature, on=left, value=400.)
    heat.prescribed_temperature(temperature, on=right, value=450.)
    heat.step(target=temperature).solve_result()
    coords = temperature.value.function_space.tabulate_dof_coordinates()
    np.testing.assert_allclose(temperature.value.x.array, 400.+50.*coords[:, 0], atol=1.e-8, rtol=0.)

    solid = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = solid.field(fields.displacement(domain))
    solid.material(constitutive.isotropic_arrhenius_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3., activation_energy=40000., reference_temperature=400.))
    solid.fix(u, on=lambda x: np.ones(x.shape[1], dtype=bool), components=(0, 2))
    solid.fix(u, on=left, component=1)
    solid.fix(u, on=right, component=1, value=TAU0/G)
    requests = tuple(results.material_point(f'p{i}', cell=i, point=0) for i in range(cells))
    return solid.step(target=u, temperature=temperature, duration=2., material_points=requests,
        incrementation=steps.fixed(increments), progress=False,
        solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-9))


def life(result, name):
    stress = result.histories[f'{name}.S']
    mask = stress.abscissa >= .25-1.e-12
    fatigue = assess_history(stress.values[mask, 0, 1], BasquinCurve(1000., -.5),
                             source=f'synthetic shear fatigue: {name}.S[0,1]')
    creep = assessments.creep_damage_from_result(result,
        stress_history=f'{name}.S', temperature_history=f'{name}.TEMP', stress_component=(0, 1),
        dwells=(assessments.DwellInterval(.25, 2.),),
        rupture_time=lambda s, t: float('inf') if s == 0 else 1000.*1.e-4/coefficient(t)*(100./abs(s))**3,
        rupture_source='synthetic shear verification; MPa, seconds, K',
        stress_unit=stress.unit, time_unit='s', stress_measure='signed Cauchy 12',
        quadrature_subdivisions=4, maximum_source_interval=2./32.)
    return assessments.creep_fatigue(fatigue=fatigue, creep=creep)


def test_spatial_refinement_against_discrete_time_reference(record_property):
    errors = []
    tau = discrete_stress(64)
    for cells in (4, 8, 16):
        step = build(cells, 64)
        result = step.solve_result()
        for point in result.metadata['material_point_history']['points']:
            name, x = point['name'], point['reference_position'][0]
            temp = result.histories[f'{name}.TEMP']
            np.testing.assert_allclose(temp.values, 400.+50.*x, atol=1.e-8, rtol=0.)
        # All quadrature points, not one arbitrarily selected point per cell.
        x = step.state.stress.owned_physical_points[..., 0].reshape(-1)
        weights = step.state.stress.owned_physical_weights().reshape(-1)
        measured = step.state.stress.values[:, 0, 1]
        measured_ce = step.state.creep_strain.values[:, 0, 1]
        expected_ce = coefficient(400.+50.*x)/ABAR*(TAU0-tau)/(2.*G)
        errors.append([float(np.sqrt(np.sum(weights*(measured-tau)**2)/np.sum(weights))/tau),
                       float(np.sqrt(np.sum(weights*(measured_ce-expected_ce)**2)/np.sum(weights*expected_ce**2)))])
    record_property('stress_creep_spatial_errors_4_8_16', errors)
    assert np.all(np.diff(np.asarray(errors), axis=0) < 0.)
    assert max(errors[-1]) < .05


def test_temporal_and_local_life_reference(record_property):
    errors = []
    for count in (32, 64, 128):
        step = build(16, count)
        result = step.solve_result()
        errors.append(float(abs(float(np.mean(step.state.stress.values[:, 0, 1]))/exact_stress(2.)-1.)))
    assert np.all(np.diff(errors) <= 0.)
    assert errors[-1] < .01
    fatigue_ref = ((exact_stress(.25)-exact_stress(2.))/2000.)**2
    creep_integral = quad(lambda t: (exact_stress(t)/100.)**3/1000., .25, 2., epsabs=1.e-14)[0]
    damage_errors = []
    for point in result.metadata['material_point_history']['points']:
        calculated = life(result, point['name'])
        temp = 400.+50.*point['reference_position'][0]
        creep_ref = coefficient(temp)/1.e-4*creep_integral
        damage_errors.append([float(abs(calculated.fatigue.damage/fatigue_ref-1.)),
                              float(abs(calculated.creep.damage/creep_ref-1.))])
    record_property('mean_stress_time_errors_32_64_128', errors)
    record_property('local_fatigue_creep_errors', damage_errors)
    assert np.max(damage_errors) < .05


def test_nonuniform_life_restart_and_archive_preserve_point_identity(tmp_path):
    from test_transient_heat_to_creep import reload_histories

    full = build(4, 32)
    full_result = full.solve_result()
    partial = build(4, 32)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path/'state.npz')
    resumed = build(4, 32)
    resumed.load_checkpoint(checkpoint)
    resumed_result = resumed.solve_result()
    archive_result = reload_histories(resumed_result, tmp_path/'histories.json')
    for name in ('p0', 'p1', 'p2', 'p3'):
        reference = life(full_result, name)
        for restored in (resumed_result, archive_result):
            actual = life(restored, name)
            assert actual.creep.damage == pytest.approx(reference.creep.damage, rel=1.e-10, abs=1.e-12)
            assert actual.fatigue.damage == pytest.approx(reference.fatigue.damage, rel=1.e-10, abs=1.e-12)
            assert actual.creep.as_dict()['material_point_source'] == reference.creep.as_dict()['material_point_source']
        for channel in ('S', 'CE', 'TEMP'):
            a, b = full_result.histories[f'{name}.{channel}'], resumed_result.histories[f'{name}.{channel}']
            np.testing.assert_array_equal(a.abscissa, b.abscissa)
            np.testing.assert_allclose(a.values, b.values, atol=1.e-10, rtol=1.e-11)
    assert life(full_result, 'p0').creep.damage != life(full_result, 'p3').creep.damage
