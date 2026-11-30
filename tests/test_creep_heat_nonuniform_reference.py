# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent nonuniform creep/thermal continuum acceptance benchmark."""

from functools import lru_cache
import json
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.sparse import lil_matrix

LENGTH, YOUNG, NU = .01, 2.e11, .3
ALPHA, CAPACITY, CONDUCTIVITY = 3.e-5, 1.e6, 10.
STRESS, COEFFICIENT, Q, R, BETA = 1.e8, 1.e-3, 60000., 8.31446261815324, .9
BULK, SHEAR = YOUNG/(3.*(1.-2.*NU)), YOUNG/(2.*(1.+NU))
MODULUS = BULK+4.*SHEAR/3.
A, B, D = 2.*SHEAR/MODULUS, 3.*SHEAR*BULK/MODULUS, 6.*SHEAR*BULK*ALPHA/MODULUS
TIMES = np.array([.25, .5, 1., 2.])
STATIONS = np.array([.25, .5, .75])


@lru_cache(maxsize=8)
def reference(intervals=400, method="BDF"):
    x = np.linspace(0., LENGTH, intervals+1)
    interior = intervals-1
    def rhs(time, state):
        temperature = 400.+np.pad(state[:interior], (1, 1))
        c = state[interior:]
        q = A*STRESS-B*c+D*(temperature-400.)
        rate = COEFFICIENT*np.exp(Q/R*(1./400.-1./temperature))*np.sign(q)*(abs(q)/STRESS)**3
        lap = (temperature[:-2]-2.*temperature[1:-1]+temperature[2:])/(LENGTH/intervals)**2
        thermal = (CONDUCTIVITY*lap+(BETA*q[1:-1]-D*temperature[1:-1])*rate[1:-1])/(CAPACITY-2.*ALPHA*D*temperature[1:-1])
        return np.r_[thermal, rate]
    pattern = lil_matrix((2*intervals, 2*intervals), dtype=int)
    for i in range(interior):
        pattern[i, max(0, i-1):min(interior, i+2)] = 1
        pattern[i, interior+i+1] = 1
    for node in range(intervals+1):
        pattern[interior+node, interior+node] = 1
        if 0 < node < intervals:
            pattern[interior+node, node-1] = 1
    initial = np.r_[10.*np.sin(np.pi*x[1:-1]/LENGTH), np.zeros(intervals+1)]
    tolerance = np.r_[np.full(interior, 1.e-10), np.full(intervals+1, 1.e-13)]
    solution = solve_ivp(rhs, (0., 2.), initial, method=method,
        rtol=1.e-10, atol=tolerance, jac_sparsity=pattern.tocsc(), t_eval=TIMES)
    assert solution.success, solution.message
    temperature = 400.+np.pad(solution.y[:interior].T, ((0,0), (1,1)))
    creep = solution.y[interior:].T
    q = A*STRESS-B*creep+D*(temperature-400.)
    return x, temperature, creep, STRESS-q


def test_reference_refinement_and_independent_integrator(record_property):
    coarse, medium, fine = [reference(n) for n in (100, 200, 400)]
    # Compare all coinciding grid locations and every declared physical time.
    temp_changes = [float(np.max(abs(a[1]-b[1][:,::2]))/10.)
                    for a, b in ((coarse, medium), (medium, fine))]
    assert temp_changes[1] < temp_changes[0] and temp_changes[1] < 1.e-4
    for field in (2, 3):
        change = np.linalg.norm(medium[field]-fine[field][:,::2])/np.linalg.norm(fine[field][:,::2])
        assert change < .001
        record_property(f"reference_field_{field}_relative_change", float(change))
    independent = reference(200, "Radau")
    np.testing.assert_allclose(independent[1], medium[1], rtol=0., atol=1.e-7)
    np.testing.assert_allclose(independent[2], medium[2], rtol=1.e-7, atol=1.e-12)
    record_property("reference_temperature_changes", json.dumps(temp_changes))


def make_step(nx, windows):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    from agentfem import constitutive, constraints, fields, mesh, models, solvers, steps, studies, units
    domain = dmesh.create_box(MPI.COMM_SELF, [[0.,0.,0.],[LENGTH,.001,.001]],
                             [nx,1,1], cell_type=dmesh.CellType.hexahedron)
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain))
    temperature.value.interpolate(lambda x: 400.+10.*np.sin(np.pi*x[0]/LENGTH))
    elastic = constitutive.thermoelastic(young=YOUNG, poisson=NU, density=4000.,
        thermal_expansion=ALPHA, conductivity=CONDUCTIVITY, specific_heat=CAPACITY/4000.,
        reference_temperature=400.)
    model.material(constitutive.isotropic_arrhenius_power_law(elastic=elastic,
        coefficient=COEFFICIENT, reference_stress=STRESS, stress_exponent=3.,
        reference_temperature=400., activation_energy=Q))
    left = mesh.face(domain, axis="x", value=0., tag=1)
    right = mesh.face(domain, axis="x", value=LENGTH, tag=2)
    model.fix(u, on=left, component=0, value=0.)
    model.traction((STRESS, 0., 0.), on=right)
    for axis, component, tag in (("y",1,3),("z",2,5)):
        for offset, coordinate in enumerate((0.,.001)):
            model.fix(u, on=mesh.face(domain, axis=axis, value=coordinate, tag=tag+offset),
                      component=component, value=0.)
    x = np.linspace(0., LENGTH, nx+1)
    integral = cumulative_trapezoid(10.*np.sin(np.pi*x/LENGTH), x, initial=0.)
    u.value.interpolate(lambda p: np.asarray(((STRESS*p[0]+3.*BULK*ALPHA*np.interp(p[0],x,integral))/MODULUS,
                                              np.zeros(p.shape[1]), np.zeros(p.shape[1]))))
    thermal = tuple(constraints.dirichlet(temperature, on=face, value=400.) for face in (left,right))
    return model.step(target=u, temperature=temperature, duration=2., heat_fraction=BETA,
        thermal_constraints=thermal, coupling_options={"heat_capacity_basis":"constant_stress"},
        progress=False, incrementation=steps.fixed(windows),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-8))


def sample(nx, windows):
    step = make_step(nx, windows)
    coordinates = step.temperature.space.tabulate_dof_coordinates()[:,0]
    values = []
    for time in TIMES:
        step.solve(until=float(time))
        values.append([float(np.mean(step.temperature.value.x.array[
            np.isclose(coordinates/LENGTH, station, atol=1.e-10, rtol=0.)])) for station in STATIONS])
    assert max(row["heat_balance_relative"] for row in step._heat_coupling.history) < 1.e-8
    assert max(row["free_thermal_residual_relative"] for row in step._heat_coupling.history) < 1.e-8
    return np.asarray(values), step


def test_coarse_combined_screen(record_property):
    measured, step = sample(8, 128)
    x, temperature, _, _ = reference()
    expected = np.asarray([np.interp(STATIONS*LENGTH, x, row) for row in temperature])
    error = float(np.max(abs(measured-expected))/10.)
    record_property("screen_temperature_error", error)
    assert error < .05  # Screen only. The final independent gate remains 1%.
    assert sum(row["generated_heat_increment"] for row in step._heat_coupling.history) > 0.
    assert sum(row["reversible_heat_increment"] for row in step._heat_coupling.history) < 0.


def cell_errors(step):
    from dolfinx import mesh as dmesh
    domain = step.state.domain
    cells = np.arange(domain.topology.index_map(3).size_local, dtype=np.int32)
    centers = dmesh.compute_midpoints(domain, 3, cells)[:, 0]
    x, _, creep, transverse = reference()
    errors = {}
    for name, expected_field, actual_field in (
        ("creep", creep[-1], step.state.creep_strain.values[:, 0, 0]),
        ("stress", transverse[-1], step.state.stress.values[:, 1, 1]),
    ):
        expected = []
        for center in centers:
            lo, hi = center-LENGTH/(2*len(cells)), center+LENGTH/(2*len(cells))
            stations = np.r_[lo, x[(x>lo)&(x<hi)], hi]
            expected.append(np.trapezoid(np.interp(stations, x, expected_field), stations)/(hi-lo))
        actual = actual_field.reshape(len(cells), -1).mean(axis=1)
        errors[name] = float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    return errors


def test_combined_spatial_temporal_gate(record_property):
    x, temperature, _, _ = reference()
    expected = np.asarray([np.interp(STATIONS*LENGTH, x, row) for row in temperature])
    measurements = {}
    for cells, windows in ((8,512), (16,512), (32,512), (32,128), (32,256)):
        print(f"Nonuniform coupled creep: {cells} cells, {windows} windows", flush=True)
        measured, step = sample(cells, windows)
        measurements[cells, windows] = measured
        error = float(np.max(abs(measured-expected))/10.)
        record_property(f"temperature_error_{cells}_{windows}", error)
        record_property(f"accepted_windows_{cells}_{windows}", len(step.accepted_increments))
        if (cells, windows) == (32,512):
            errors = cell_errors(step)
            record_property("finest_cell_average_relative_l2", json.dumps(errors))
            assert error < .01
            assert errors["creep"] < .02 and errors["stress"] < .01
    spatial = [float(np.max(abs(measurements[a,512]-measurements[b,512]))/10.)
               for a,b in ((8,16), (16,32))]
    temporal = [float(np.max(abs(measurements[32,a]-measurements[32,b]))/10.)
                for a,b in ((128,256), (256,512))]
    record_property("spatial_changes", json.dumps(spatial))
    record_property("temporal_changes", json.dumps(temporal))
    assert spatial[1] < spatial[0] and temporal[1] < temporal[0]
