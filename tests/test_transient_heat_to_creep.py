# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""A solved uniform temperature ramp, independent creep integral and restart."""
import numpy as np
import pytest
from mpi4py import MPI
from scipy.integrate import quad

from agentfem import constitutive, fields, histories, mesh, models, results, solvers, steps, studies, units


def heated_step(increments):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    heat = models.create(study=studies.transient_heat_transfer(dimension=3), mesh=domain,
                         units=units.n_mm_mpa())
    temperature = heat.field(fields.temperature(domain, value=400.))
    heat.material(constitutive.thermoelastic(
        young=200000., poisson=.3, density=1., thermal_expansion=0.,
        conductivity=1., specific_heat=1., reference_temperature=400.))
    heat.heat_source(25., target=temperature)
    path = histories.temperature(temperature, coordinate_unit="s").record(0.)
    thermal = heat.step(target=temperature, dt=.25, steps=8, progress=False,
                       solver_options=solvers.LinearSolverOptions(ksp_type="preonly", pc_type="lu"))
    heat_result = thermal.solve_result(history=(results.probe_history(
        "temperature", at=(.5, .5, .5), unit="K"),))
    measured = heat_result.histories["temperature"]
    np.testing.assert_allclose(measured.values, 400.+25.*np.asarray(measured.abscissa),
                               atol=1.e-9, rtol=0.)
    path.record(2.)

    solid = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = solid.field(fields.displacement(domain))
    solid.material(constitutive.isotropic_arrhenius_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3., activation_energy=40000.,
        reference_temperature=400.))
    for component, axis in enumerate(("x", "y", "z")):
        solid.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component)
    solid.traction((100., 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=4))
    return solid.step(target=u, temperature=path, duration=2.,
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


def test_solved_temperature_history_creep_restart(tmp_path):
    full = heated_step(64)
    full.solve()
    partial = heated_step(64)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path / "heated-ramp.npz")
    resumed = heated_step(64)
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(resumed.state.creep_strain.values, full.state.creep_strain.values,
                               atol=1.e-12, rtol=0.)
