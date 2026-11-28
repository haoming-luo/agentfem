# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Prescribed-temperature NAFEMS sphere; public solver, research acceptance driver."""
import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies


def spherical_stress_probes(coordinates, equivalent):
    """Angle-average equal-radius quadrature samples, then interpolate in r.

    This recovery uses the benchmark's spherical symmetry, not an arbitrary
    result-field smoothing rule. Retain raw samples alongside every report.
    """
    radius = np.linalg.norm(coordinates, axis=1)
    radii, groups = np.unique(np.round(radius, 7), return_inverse=True)
    means = np.bincount(groups, weights=equivalent)/np.bincount(groups)
    targets = np.asarray((205., 350., 495.))
    return {str(target): (float(np.interp(target, radii, means))
                         if radii.min() <= target <= radii.max() else None)
            for target in targets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial-cells", type=int, default=8)
    parser.add_argument("--angular-cells", type=int, default=16)
    parser.add_argument("--duration", type=float, default=1.e10)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--elastic-only", action="store_true")
    parser.add_argument("--quadrature-degree", type=int, default=4)
    parser.add_argument("--creep-tolerance", type=float, default=1.e-5)
    args = parser.parse_args()
    domain = mesh.mapped_grid(
        axes=(np.linspace(200., 500., args.radial_cells+1),
              np.linspace(0., np.pi/2, args.angular_cells+1)),
        mapping=lambda p: np.asarray((p[0]*np.cos(p[1]), p[0]*np.sin(p[1]))),
        cell_type="quadrilateral")
    model = models.create(study=studies.creep_solid(dimension=2, assumption="axisymmetric"),
                          mesh=domain)
    u = model.field(fields.displacement(domain, degree=2))
    temperature = model.field(fields.temperature(domain, degree=2))
    temperature.value.interpolate(lambda x: 333.*(1.+100./np.sqrt(x[0]**2+x[1]**2)))
    temperature.value.x.scatter_forward()
    material = model.material(constitutive.isotropic_arrhenius_power_law(
        young=10000., poisson=.25, density=1., coefficient=3.e-6*np.exp(-12500./400.),
        reference_stress=1., stress_exponent=5.5, reference_temperature=400.,
        activation_energy=12500.*8.31446261815324))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1), component=0)
    model.fix(u, on=mesh.face(domain, axis="y", value=0., tag=2), component=1)
    inner = mesh.boundary_region(domain, lambda x: np.isclose(
        np.sqrt(x[0]**2+x[1]**2), 200., atol=1.e-7), name="inner", tag=3)
    model.pressure(30., on=inner)
    preload = models.create(study=studies.static_solid(dimension=2, assumption="axisymmetric"),
                            mesh=domain)
    preload.field(u)
    preload.material(material)
    for constraint in model.constraints:
        preload.constraint(constraint)
    for load in model.loads:
        preload.load(load)
    preload.step(target=u, K=preload.stiffness(u, material), F=preload.external_force(u),
                 constraints=preload.constraints, solver_options=solvers.direct_solver(package="mumps")).solve()
    if args.elastic_only:
        coords = u.value.function_space.tabulate_dof_coordinates()
        radius = np.linalg.norm(coords[:, :2], axis=1)
        radial = np.sum(u.value.x.array.reshape((-1, 2))*coords[:, :2]/radius[:, None], axis=1)
        a = 30.*200.**3/(500.**3-200.**3)
        b = a*500.**3
        exact = (.5*a*radius + 1.25*b/(2*radius**2))/10000.
        record = {"max_relative_displacement_error": float(np.max(abs(radial-exact))/max(abs(exact))),
                  "walls": {str(r): [float(np.min(radial[np.isclose(radius,r)])),
                                      float(np.max(radial[np.isclose(radius,r)]))] for r in (200.,500.)}}
        args.report.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
        return
    step = model.step(target=u, material=material, temperature=temperature,
                      quadrature_degree=args.quadrature_degree,
                      duration=args.duration, progress=False,
                      incrementation=steps.automatic(initial=min(1., 1./60/args.duration),
                          minimum=1.e-16, maximum=.02, max_increments=5000,
                          growth_factor=2., max_cutbacks=20),
                      creep_strain_error_tolerance=args.creep_tolerance,
                      solver_options=solvers.newton(relative_tolerance=1.e-8,
                          absolute_tolerance=1.e-3, maximum_iterations=30,
                          line_search="backtracking", linear_solver=solvers.direct_solver(package="mumps")))
    step.solve_result()
    coords = u.value.function_space.tabulate_dof_coordinates()
    values = u.value.x.array.reshape((-1, 2))
    radius = np.linalg.norm(coords[:, :2], axis=1)
    radial = np.sum(values*coords[:, :2]/radius[:, None], axis=1)
    observations = {str(r): float(np.mean(radial[np.isclose(radius, r, atol=1.e-7)]))
                    for r in (200., 500.)}
    stress = step.state.stress
    qp = stress.owned_physical_points.reshape((-1, domain.geometry.dim))
    tensors = stress.owned_values.reshape((-1, 3, 3))
    deviator = tensors - np.trace(tensors, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3.
    equivalent = np.sqrt(1.5*np.sum(deviator**2, axis=(1, 2)))
    np.savez_compressed(args.report.with_suffix(".npz"),
                        coordinates=qp, stress=tensors, mises=equivalent)
    record = {"duration_hour": args.duration, "radial_displacement_mm": observations,
              "radial_cells": args.radial_cells, "angular_cells": args.angular_cells,
              "quadrature_degree": args.quadrature_degree,
              "creep_strain_error_tolerance": args.creep_tolerance,
              "equivalent_stress_MPa": spherical_stress_probes(qp, equivalent),
              "stress_recovery": "Angular mean at each sampled radius, linear radial interpolation without extrapolation; spherical benchmark only.",
              "wall_displacement_range_mm": {str(r): [float(np.min(radial[np.isclose(radius,r,atol=1.e-7)])), float(np.max(radial[np.isclose(radius,r,atol=1.e-7)]))] for r in (200.,500.)},
              "maximum_creep_trace": float(np.max(abs(np.trace(step.state.creep_strain.values, axis1=-2, axis2=-1)))),
              "stress_min_max": [float(np.min(step.state.stress.values)),float(np.max(step.state.stress.values))],
              "accepted_increments": len(step.accepted_increments),
              "history": {"time_hour": [row.time for row in step.energy_history],
                          "elastic_energy_N_mm": [row.elastic_strain_energy for row in step.energy_history],
                          "creep_dissipation_N_mm": [row.creep_dissipation for row in step.energy_history]},
              "reference_mm": {"200.0": 26.1, "500.0": 4.22},
              "status": "diagnostic; stress and refinement gates pending"}
    args.report.write_text(json.dumps(record, indent=2))
    print(json.dumps({key: value for key, value in record.items() if key != "history"}), flush=True)


if __name__ == "__main__":
    main()
