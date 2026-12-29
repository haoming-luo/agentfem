# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Solved temperature -> shear relaxation -> same-point damage assessment."""

import numpy as np
from mpi4py import MPI
from scipy.integrate import quad

from agentfem import assessments, constitutive, fields, mesh, models, project, results, solvers, steps, studies, units
from agentfem.constitutive.fatigue import BasquinCurve, assess_history


def creep_coefficient(temperature):
    return 1.e-4 * np.exp(40000. / 8.31446261815324 * (1. / 400. - 1. / temperature))


def main():
    run = project.current_run()
    cells = 16
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (cells, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    left = mesh.face(domain, axis="x", value=0., tag=1)
    right = mesh.face(domain, axis="x", value=1., tag=2)
    heat = models.create(study=studies.steady_heat_transfer(dimension=3),
                         mesh=domain, units=units.n_mm_mpa())
    temperature = heat.field(fields.temperature(domain, value=400.))
    heat.material(constitutive.thermoelastic(
        young=200000., poisson=.3, density=1., thermal_expansion=0.,
        conductivity=1., specific_heat=1., reference_temperature=400.))
    heat.prescribed_temperature(temperature, on=left, value=400.)
    heat.prescribed_temperature(temperature, on=right, value=450.)
    heat.step(target=temperature).solve_result()

    solid = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    displacement = solid.field(fields.displacement(domain))
    solid.material(constitutive.isotropic_arrhenius_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3., activation_energy=40000.,
        reference_temperature=400.))
    solid.fix(displacement, on=lambda x: np.ones(x.shape[1], dtype=bool), components=(0, 2))
    solid.fix(displacement, on=left, component=1)
    solid.fix(displacement, on=right, component=1, value=50. / (200000. / 2.6))
    # Cold and hot end cells, at the lower Gauss station along each axis.
    # Retain published channel names; locate by geometry, not mesh numbering.
    g = .5 - .5 / np.sqrt(3.)
    sites = {"point_0": (g/cells, g, g), "point_15": (1. - (1.-g)/cells, g, g)}
    step = solid.step(
        target=displacement, temperature=temperature, duration=2.,
        material_points=tuple(results.material_point(name, at=xyz, tolerance=1.e-10)
                              for name, xyz in sites.items()),
        incrementation=steps.fixed(128), progress=False,
        solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-9))
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True)

    # Independent continuum reference; no production constitutive update is used.
    mean_rate = quad(lambda x: creep_coefficient(400. + 50. * x), 0., 1., epsabs=1.e-14)[0]
    k = 9. * (200000. / 2.6) * mean_rate / 100.**3

    def stress_reference(time):
        return (50.**-2 + 2. * k * time)**-.5

    fatigue_reference = ((stress_reference(.25) - stress_reference(2.)) / 2000.)**2
    creep_reference = quad(lambda t: (stress_reference(t) / 100.)**3 / 1000.,
                           .25, 2., epsabs=1.e-14)[0]
    records = {}
    for point in result.metadata["material_point_history"]["points"]:
        name = point["name"]
        stress = result.histories[f"{name}.S"]
        mask = stress.abscissa >= .25 - 1.e-12
        fatigue = assess_history(stress.values[mask, 0, 1], BasquinCurve(1000., -.5),
                                 source=f"synthetic shear fatigue: {name}.S[0,1], MPa")
        creep = assessments.creep_damage_from_result(
            result, stress_history=f"{name}.S", temperature_history=f"{name}.TEMP",
            stress_component=(0, 1), dwells=(assessments.DwellInterval(.25, 2.),),
            rupture_time=lambda s, t: float("inf") if s == 0 else
                1000. * 1.e-4 / creep_coefficient(t) * (100. / abs(s))**3,
            rupture_source="synthetic shear verification; MPa, seconds, K",
            stress_unit=stress.unit, time_unit="s", stress_measure="signed Cauchy 12",
            quadrature_subdivisions=4, maximum_source_interval=2. / 32.)
        assessment = assessments.creep_fatigue(fatigue=fatigue, creep=creep)
        local_temperature = 400. + 50. * point["reference_position"][0]
        expected_creep = creep_coefficient(local_temperature) / 1.e-4 * creep_reference
        errors = {"fatigue": abs(fatigue.damage / fatigue_reference - 1.),
                  "creep": abs(creep.damage / expected_creep - 1.)}
        if max(errors.values()) >= .05:
            raise RuntimeError(f"Independent damage reference failed at {name}: {errors}")
        records[name] = {"assessment": assessment.as_dict(), "relative_errors": errors}
        result.add_quantities({f"{name}.fatigue_damage": fatigue.damage,
                               f"{name}.creep_damage": creep.damage},
                              units={f"{name}.fatigue_damage": "1", f"{name}.creep_damage": "1"})
    result.metadata["life_verification"] = {
        "interval_s": [.25, 2.], "points": records,
        "material": "synthetic verification material",
        "reference": "independent shear-relaxation solution and damage integrals",
        "relative_error_limit": .05,
    }
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
