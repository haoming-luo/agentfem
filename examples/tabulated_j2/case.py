# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Tabulated isotropic hardening through the ordinary structural workflow."""

import numpy as np
from agentfem import constitutive, fields, mesh, models, project, solvers, steps, studies, units


def main():
    run = project.current_run()
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1), cell_type="hexahedron")
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True),
                          mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    model.material(constitutive.J2TabulatedIsotropicHardening(
        young=210.e9, poisson=.3,
        isotropic_hardening=constitutive.TabulatedIsotropicHardening(
            (0., .002, .01), (200.e6, 240.e6, 280.e6), extrapolation="constant")))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.008)
    step = model.step(target=u, incrementation=steps.fixed(8), progress=False,
        solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-5,
                                      line_search="backtracking"))
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True)
    # The active segment is Y(p)=230 MPa+5000 MPa*p. Uniaxial
    # equilibrium gives p=(E*epsilon-230 MPa)/(E+5000 MPa).
    reference_p = (210000.*.008-230.)/(210000.+5000.)
    reference_stress = (230.+5000.*reference_p)*1.e6
    actual = step.state.stress.values.reshape(-1, 3, 3)[:, 0, 0]
    error = float(np.max(abs(actual-reference_stress))/reference_stress)
    if error > 1.e-8:
        raise RuntimeError(f"Uniaxial equilibrium reference error {error:.6g} exceeds 1e-8.")
    result.metadata["numerical_reference"] = {
        "kind": "independent uniaxial equilibrium", "stress_pa": reference_stress,
        "equivalent_plastic_strain": reference_p, "relative_error": error,
        "limit": 1.e-8, "scope": "synthetic constitutive verification",
    }
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
