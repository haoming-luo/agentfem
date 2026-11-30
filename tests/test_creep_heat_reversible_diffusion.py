# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent nonlinear diffusion reduction of laterally restrained thermoelasticity."""

from functools import lru_cache
import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.sparse import diags

LENGTH = .01
YOUNG = 2.e11
POISSON = .3
ALPHA = 3.e-5
CAPACITY = 1.e6
CONDUCTIVITY = 10.
BULK = YOUNG/(3.*(1.-2.*POISSON))
SHEAR = YOUNG/(2.*(1.+POISSON))
MODULUS = BULK+4.*SHEAR/3.
CORRECTION = 12.*BULK*SHEAR*ALPHA**2/MODULUS
TIMES = np.array([.05,.1,.25,.5,1.])
STATIONS = np.array([.25,.5,.75])


@lru_cache(maxsize=8)
def continuum_reference(intervals=400, method="Radau"):
    x = np.linspace(0., LENGTH, intervals+1)
    factor = CONDUCTIVITY/(LENGTH/intervals)**2
    def rhs(time, theta):
        values = np.pad(theta, (1,1))
        lap = values[:-2]-2.*theta+values[2:]
        return factor*lap/(CAPACITY-CORRECTION*(400.+theta))
    def jac(time, theta):
        capacity = CAPACITY-CORRECTION*(400.+theta)
        values = np.pad(theta, (1,1))
        lap = values[:-2]-2.*theta+values[2:]
        diagonal = -2.*factor/capacity+factor*lap*CORRECTION/capacity**2
        return diags((factor/capacity[1:], diagonal, factor/capacity[:-1]),
                     (-1,0,1), format="csc")
    result = solve_ivp(rhs, (0.,1.), 10.*np.sin(np.pi*x[1:-1]/LENGTH),
                       method=method, jac=jac, t_eval=TIMES, rtol=1.e-11, atol=1.e-11)
    assert result.success, result.message
    temperature = 400.+np.pad(result.y.T, ((0,0),(1,1)))
    return x, temperature


def sample_reference(intervals=400, method="Radau"):
    x, temperature = continuum_reference(intervals, method)
    return np.asarray([np.interp(STATIONS*LENGTH, x, row) for row in temperature])


def test_independent_diffusion_reference_refines_and_cross_checks(record_property):
    coarse, medium, fine = [sample_reference(n) for n in (100,200,400)]
    changes = [float(np.max(abs(coarse-medium))/10.), float(np.max(abs(medium-fine))/10.)]
    record_property("reference_spatial_changes_100_200_400", json.dumps(changes))
    assert changes[1] < changes[0] and changes[1] < 1.e-4
    np.testing.assert_allclose(fine, sample_reference(400,"BDF"), atol=1.e-7, rtol=0.)


def spatial_step(nx, windows):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    from agentfem import constitutive, constraints, fields, mesh, models, solvers, steps, studies, units
    domain = dmesh.create_box(MPI.COMM_SELF, [[0.,0.,0.],[LENGTH,.001,.001]],
                             [nx,1,1], cell_type=dmesh.CellType.hexahedron)
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = fields.temperature(domain)
    temperature.value.interpolate(lambda x: 400.+10.*np.sin(np.pi*x[0]/LENGTH))
    elastic = constitutive.thermoelastic(young=YOUNG, poisson=POISSON, density=4000.,
        thermal_expansion=ALPHA, conductivity=CONDUCTIVITY, specific_heat=CAPACITY/4000.,
        reference_temperature=400.)
    model.material(constitutive.isotropic_power_law(elastic=elastic, coefficient=0.,
        reference_stress=1.e8, stress_exponent=3.))
    left = mesh.face(domain, axis="x", value=0., tag=1)
    right = mesh.face(domain, axis="x", value=LENGTH, tag=2)
    model.fix(u, on=left, component=0, value=0.)
    for axis, component, tag in (("y",1,3),("z",2,5)):
        for offset, coordinate in enumerate((0.,.001)):
            model.fix(u, on=mesh.face(domain, axis=axis, value=coordinate, tag=tag+offset),
                      component=component, value=0.)
    # The initial displacement integrates the actual linear FE temperature,
    # giving weak axial equilibrium without a first-window load ramp.
    x = np.linspace(0., LENGTH, nx+1)
    integral = cumulative_trapezoid(10.*np.sin(np.pi*x/LENGTH), x, initial=0.)
    u.value.interpolate(lambda p: np.asarray((3.*BULK*ALPHA/MODULUS*np.interp(p[0],x,integral),
                                              np.zeros(p.shape[1]), np.zeros(p.shape[1]))))
    thermal = tuple(constraints.dirichlet(temperature, on=face, value=400.) for face in (left,right))
    return model.step(target=u, temperature=temperature, duration=1., heat_fraction=0.,
        thermal_constraints=thermal, coupling_options={"heat_capacity_basis":"constant_stress"},
        progress=False, incrementation=steps.fixed(windows),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-8))


def sample_fem(nx, windows):
    step = spatial_step(nx, windows)
    coordinates = step.temperature.space.tabulate_dof_coordinates()[:,0]
    measured = []
    for time in TIMES:
        step.solve(until=float(time))
        measured.append([float(np.mean(step.temperature.value.x.array[
            np.isclose(coordinates/LENGTH, station, rtol=0., atol=1.e-10)])) for station in STATIONS])
    assert max(row["heat_balance_relative"] for row in step._heat_coupling.history) < 1.e-8
    assert max(row["free_thermal_residual_relative"] for row in step._heat_coupling.history) < 1.e-8
    return np.asarray(measured), step


def test_spatial_thermoelastic_first_screen(record_property):
    measured, step = sample_fem(8,128)
    error = float(np.max(abs(measured-sample_reference()))/10.)
    record_property("coarse_temperature_error", error)
    assert error < .05  # Screen only; the frozen final gate is 1%.
    assert all(row["generated_heat_increment"] == 0. for row in step._heat_coupling.history)
    assert sum(row["reversible_heat_increment"] for row in step._heat_coupling.history) < 0.


def cell_stress_error(step):
    from dolfinx import mesh as dmesh
    domain = step.state.domain
    cells = np.arange(domain.topology.index_map(3).size_local, dtype=np.int32)
    centers = dmesh.compute_midpoints(domain, 3, cells)[:,0]
    nx = len(cells)
    x, temperatures = continuum_reference()
    theta = temperatures[-1]-400.
    averages = []
    for center in centers:
        lo, hi = center-LENGTH/(2.*nx), center+LENGTH/(2.*nx)
        stations = np.r_[lo, x[(x>lo)&(x<hi)], hi]
        averages.append(np.trapezoid(np.interp(stations,x,theta), stations)/(hi-lo))
    expected = np.zeros((nx,3,3))
    expected[:,1,1] = expected[:,2,2] = -6.*BULK*SHEAR*ALPHA/MODULUS*np.asarray(averages)
    actual = step.state.stress.values.reshape(nx,-1,3,3).mean(axis=1)
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def test_independent_spatial_and_temporal_refinement(record_property):
    measurements = {}
    for nx, windows in ((8,512),(16,512),(32,512),(32,128),(32,256)):
        print(f"Reversible heat: {nx} cells, {windows} nominal windows", flush=True)
        measured, step = sample_fem(nx, windows)
        measurements[nx,windows] = measured
        error = float(np.max(abs(measured-sample_reference()))/10.)
        record_property(f"temperature_error_cells_{nx}_windows_{windows}", error)
        record_property(f"accepted_windows_cells_{nx}_windows_{windows}", len(step.accepted_increments))
        if (nx,windows) == (32,512):
            stress_error = cell_stress_error(step)
            record_property("finest_cell_average_stress_relative_l2", stress_error)
            assert error < .01
            assert stress_error < .01
    spatial_changes = [float(np.max(abs(measurements[a,512]-measurements[b,512]))/10.)
                       for a,b in ((8,16),(16,32))]
    temporal_changes = [float(np.max(abs(measurements[32,a]-measurements[32,b]))/10.)
                        for a,b in ((128,256),(256,512))]
    record_property("spatial_changes", json.dumps(spatial_changes))
    record_property("temporal_changes", json.dumps(temporal_changes))
    assert spatial_changes[1] < spatial_changes[0]
    assert temporal_changes[1] < temporal_changes[0]
