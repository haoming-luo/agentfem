# SPDX-License-Identifier: Apache-2.0
"""Pressurize a thick cylinder elastically, then allow creep at constant pressure.

NAFEMS R0027 Test 7. Units: mm, N, MPa and h. The analytical stress profile
is the long-time solution; it is not an expected answer for a short hold.
"""
from mpi4py import MPI

from agentfem import constitutive, constraints, fields, mesh, models, project, solvers, steps, studies
from agentfem.benchmarks.inelastic import assess_creep_cylinder


def simulate(*, pressure=200., hold_hours=1000., comm=MPI.COMM_WORLD):
    inner, outer, height = 100., 200., 10.
    degree, exponent, strain_tolerance, minimum_hours = 6, 5., 5.e-4, 5.e-4
    if hold_hours < minimum_hours or pressure <= 0.:
        raise ValueError("Use positive internal pressure and a hold of at least 0.0005 h.")
    domain = mesh.rectangle((inner,0.),(outer,height),(8,1),cell_type="quadrilateral",comm=comm)
    wall = mesh.face(domain,axis="x",value=inner,name="inner wall",tag=1)
    displacement = fields.displacement(domain,degree=degree)
    steel = constitutive.isotropic_power_law(young=200.e3,poisson=.3,density=1.,
        coefficient=3.125e-14,stress_exponent=exponent,reference_stress=1.,reference_time=1.)
    # A meridian section represents the full cylinder. Axial strain is fixed;
    # radial expansion is free. Both steps use the same displacement field.
    def cylinder(study):
        model = models.create(study=study,mesh=domain)
        model.field(displacement)
        model.material(steel)
        model.constraint(constraints.axisymmetric_plane_strain(displacement))
        model.pressure(pressure,on=wall)
        return model

    elastic = cylinder(studies.static_solid(dimension=2,assumption="axisymmetric"))
    linear = solvers.direct_solver(package="mumps")
    elastic.step(target=displacement,K=elastic.stiffness(displacement,steel),
        F=elastic.external_force(displacement),constraints=elastic.constraints,solver_options=linear).solve()

    creep = cylinder(studies.creep_solid(dimension=2,assumption="axisymmetric"))
    policy = steps.automatic(initial=min(1.,.01/hold_hours),minimum=minimum_hours/hold_hours,
        maximum=1.,max_increments=300,max_cutbacks=20,cutback_factor=.5,growth_factor=2.,
        fast_iterations=6,slow_iterations=20)
    hold = creep.step(target=displacement,material=steel,duration=hold_hours,incrementation=policy,
        quadrature_degree=None,creep_strain_error_tolerance=strain_tolerance,
        solver_options=solvers.newton(relative_tolerance=1.e-8,absolute_tolerance=1.e-3,
            maximum_iterations=30,line_search="backtracking",linear_solver=linear))
    result = hold.solve_result()
    report = assess_creep_cylinder(hold,result,domain=domain,radii=(inner,outer),pressure=pressure,
        exponent=exponent,formulation="axisymmetric",displacement_degree=degree,
        minimum_increment_hours=minimum_hours,strain_error_tolerance=strain_tolerance)
    record = report.as_dict()
    histories = record.pop("histories")
    result.metadata.update(benchmark=record,units={"length":"mm","stress":"MPa","time":"h"})
    for name in ("elastic_strain_energy","creep_dissipation"):
        result.add_history(name,histories["time_hour"],histories[f"{name}_N_mm"],unit="N mm",abscissa_unit="h")
    if (pressure,hold_hours)==(200.,1000.) and not report.acceptable:
        raise RuntimeError(f"The frozen NAFEMS reference failed: {record}")
    return result


def main():
    run = project.current_run()
    result = simulate()
    run.publish(result)
    return result


if __name__=="__main__":
    main()
