# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""R0027 Test 7 with a portable direct solver, not a substitution for MUMPS."""

from pathlib import Path
import sys
import tempfile

import numpy as np


def cylinder():
    from agentfem import constitutive, constraints, fields, mesh, models, solvers, steps, studies, units

    domain = mesh.rectangle((100., 0.), (200., 10.), (8, 1), cell_type="quadrilateral")
    wall = mesh.face(domain, axis="x", value=100., name="inner wall", tag=1)
    u = fields.displacement(domain, degree=6)
    material = constitutive.isotropic_power_law(
        young=200.e3, poisson=.3, density=1., coefficient=3.125e-14,
        stress_exponent=5., reference_stress=1., reference_time=1.)

    def model_for(study):
        model = models.create(study=study(dimension=2, assumption="axisymmetric"),
                              mesh=domain, units=units.consistent(length="mm", force="N", time="h"))
        model.field(u)
        model.material(material)
        model.constraint(constraints.axisymmetric_plane_strain(u))
        model.pressure(200., on=wall)
        return model

    linear = solvers.direct_solver()
    elastic = model_for(studies.static_solid)
    elastic.step(target=u, K=elastic.stiffness(u, material), F=elastic.external_force(u),
                 constraints=elastic.constraints, solver_options=linear).solve()
    return model_for(studies.creep_solid).step(
        target=u, material=material, duration=1000., quadrature_degree=None, progress=False,
        creep_strain_error_tolerance=5.e-4,
        incrementation=steps.automatic(initial=1.e-5, minimum=5.e-7, maximum=1.,
            max_increments=300, max_cutbacks=20, cutback_factor=.5, growth_factor=2.,
            fast_iterations=6, slow_iterations=20),
        solver_options=solvers.newton(relative_tolerance=1.e-8, absolute_tolerance=1.e-3,
            maximum_iterations=30, line_search="backtracking", linear_solver=linear))


def finish(step):
    from agentfem.benchmarks.inelastic import assess_creep_cylinder

    result = step.solve_result()
    state = step.state
    report = assess_creep_cylinder(
        step, result, domain=state.domain, radii=(100., 200.), pressure=200., exponent=5.,
        formulation="axisymmetric", displacement_degree=6, minimum_increment_hours=5.e-4,
        strain_error_tolerance=5.e-4)
    assert report.acceptable, report.quantities
    assert step.accepted_time == 1000. and state.degree == 12
    assert len(step.attempted_increments) > len(step.accepted_increments)
    print(report.quantities, flush=True)
    return {
        "sites": state.stress.owned_physical_points,
        "stress": state.stress.owned_values,
        "strain": state.creep_strain.owned_values,
        "equivalent": state.equivalent_creep_strain.owned_values,
        "U": step.solution.x.array,
        "attempts": np.array([len(step.attempted_increments)]),
        **{k: np.asarray(v) for k, v in report.histories.items() if v},
    }


def probe(tmp):
    ref = finish(cylinder())
    # Replay to a naturally accepted time; never change the loading schedule.
    times = ref["time_hour"]
    paused = cylinder()
    paused.solve(until=float(times[len(times)//2]))
    path = paused.save_checkpoint(tmp / "accepted.npz")
    fresh = cylinder()
    fresh.load_checkpoint(path)
    assert fresh.accepted_time == paused.accepted_time
    for key, value in finish(fresh).items():
        np.testing.assert_allclose(value, ref[key], rtol=1.e-10, atol=1.e-10, err_msg=key)
    return ref


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    mode = sys.argv[1]
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    import agentfem
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(Path(sys.argv[2]) / "axisymmetric_creep.npz", **probe(Path(tmp)))
