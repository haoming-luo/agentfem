# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Nonlinear diffusion with a known nonconstant solution and prescribed values."""
from pathlib import Path
from dolfinx import fem
import numpy as np
import ufl

from agentfem import fields, forms, mesh, problems, project, results, solvers


def specimen():
    domain = mesh.rectangle((0., 0.), (1., 1.), (6, 5), cell_type="quadrilateral")
    field = fields.temperature(domain, value=.2)
    u, v = field.value, field.test
    space = u.function_space
    target = fem.Function(space)
    target.interpolate(lambda x: 1. + x[0])
    ends = fem.locate_dofs_geometrical(space, lambda x: np.isclose(x[0], 0.) | np.isclose(x[0], 1.))
    k, a, b = (fem.Constant(domain, value) for value in (.1, 2., -2.))
    residual = forms.diffusion_form(k, u, v) + a*u**3*v*ufl.dx + b*target**3*v*ufl.dx
    return problems.NonlinearVariationalProblem(
        residual, u, bcs=[fem.dirichletbc(target, ends)],
        solver_options=solvers.newton(relative_tolerance=1.e-11, absolute_tolerance=1.e-11))


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    problem = specimen()
    result = problem.solve_result()
    results.complete_result(problem, result, output=run.artifact("temperature.xdmf"), strict_output=True)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
