# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy

import dolfinx
import numpy as np
import pytest
import ufl

from agentfem import fields, mesh, operators, problems, results
from agentfem.backends import _compiled_forms as pack


@pytest.mark.parametrize("nonlinear", [False, True])
def test_manufactured_convergence(nonlinear):
    solve = runpy.run_path(str(Path(__file__).parents[1] / "examples/custom_weak_forms.py"))["solve"]
    errors = [solve(n, nonlinear=nonlinear).quantity("L2_error") for n in (8, 16, 32)]
    assert np.all(-np.diff(np.log2(errors)) > 1.9), errors


def test_named_tangent_and_roles():
    u = fields.scalar_unknown(mesh.rectangle((0, 0), (1, 1), (2, 2)))
    form = (u.value**3 - 1)*u.test*ufl.dx
    load = operators.from_ufl(form, name="load")
    residual = operators.from_ufl(form, name="balance", role="residual")
    tangent = operators.linearize(residual, u)
    problem = problems.nonlinear(residual, u.value, jacobian=tangent)
    assert problem.residual_form is form and problem.jacobian_form is tangent.expression
    with pytest.raises(ValueError, match="role='residual'"):
        problems.nonlinear(load, u.value)
    with pytest.raises(ValueError, match="role='matrix'"):
        problems.nonlinear(residual, u.value, jacobian=load)


def test_missing_native_operator_never_jits(monkeypatch):
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    u = fields.scalar_unknown(domain, value=0.25)
    original = u.value.x.array.copy()
    residual = operators.from_ufl(u.value**3*u.test*ufl.dx, name="R", role="residual")

    def missing(key):
        raise pack.UnsupportedForm("missing")

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(pack, "_load", missing)
    monkeypatch.setattr(dolfinx.fem, "form", lambda *a, **kw: pytest.fail("unexpected JIT"))
    linear = problems.linear_system(
        operators.diffusion_operator(u, conductivity=1.),
        operators.from_ufl(u.test*ufl.dx, name="source"), unknown=u)
    for call in (residual.compile, linear.solve_result, problems.nonlinear(residual, u.value).solve_result,
                 lambda: results.l2_norm(u.value, measure=ufl.dx(domain=domain)),
                 lambda: results.integral(1., measure=ufl.dx(domain=domain))):
        with pytest.raises(pack.UnsupportedForm, match="AFM-FORM-UNSUPPORTED.*key="):
            call()
        np.testing.assert_array_equal(u.value.x.array, original)
