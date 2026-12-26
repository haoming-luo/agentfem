# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy

import dolfinx
import numpy as np
import pytest
import ufl

from agentfem import constraints, fields, mesh, operators, problems, results, solvers
from agentfem.backends import _compiled_forms as pack
from agentfem.verification import VerificationClaim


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


def _deny_jit(monkeypatch):
    def missing(key):
        raise pack.UnsupportedForm("missing")

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(pack, "_load", missing)
    monkeypatch.setattr(dolfinx.fem, "form", lambda *a, **kw: pytest.fail("unexpected JIT"))


def test_missing_native_operator_never_jits(monkeypatch):
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    u = fields.scalar_unknown(domain, value=0.25)
    original = u.value.x.array.copy()
    residual = operators.from_ufl(u.value**3*u.test*ufl.dx, name="R", role="residual")

    _deny_jit(monkeypatch)
    linear = problems.linear_system(
        operators.diffusion_operator(u, conductivity=1.),
        operators.from_ufl(u.test*ufl.dx, name="source"), unknown=u)
    for call in (residual.compile, linear.solve_result, problems.nonlinear(residual, u.value).solve_result,
                 lambda: results.l2_norm(u.value, measure=ufl.dx(domain=domain)),
                 lambda: results.integral(1., measure=ufl.dx(domain=domain))):
        with pytest.raises(pack.UnsupportedForm, match="AFM-FORM-UNSUPPORTED.*key="):
            call()
        np.testing.assert_array_equal(u.value.x.array, original)


def test_mixed_unequal_degrees_and_named_output(tmp_path):
    domain = mesh.rectangle((0, 0), (1, 1), (5, 4))
    pair = fields.mixed_scalar_unknown(domain, degrees={"potential": 2, "density": 1})
    u, v = ufl.split(pair.trial)
    p, q = ufl.split(pair.test)
    x, y = ufl.SpatialCoordinate(domain)
    # u=x(1-x), v=y. Natural flux vanishes on the other two sides of each field.
    exact = x*(1-x)
    a = (ufl.inner(ufl.grad(u), ufl.grad(p)) + ufl.inner(ufl.grad(v), ufl.grad(q))
         + (u-v)*(p-q))*ufl.dx
    load = ((2 + exact-y)*p + (y-exact)*q)*ufl.dx
    bcs = [constraints.component_dirichlet(
        pair.space, i, marker=lambda z, i=i, end=end: np.isclose(z[i], end),
        value=float(i*end), name=f"wall{i}_{end}") for i in range(2) for end in (0, 1)]
    problem = problems.linear_system(operators.from_ufl(a, name="K"),
                                     operators.from_ufl(load, name="F"), unknown=pair, constraints=bcs)
    result = problem.solve_result()
    result.verify().require()
    assert set(result.fields) == {"potential", "density"}
    import h5py
    output = results.write_result_fields(result, tmp_path / "mixed.xdmf")
    with h5py.File(output.hdf5) as h5:
        frame = h5["Frames/0000"]
        x_out, y_out = frame["Geometry"][:, :2].T
        np.testing.assert_allclose(frame["Point/potential"][:], x_out*(1-x_out), atol=1e-11)
        np.testing.assert_allclose(frame["Point/density"][:], y_out, atol=1e-11)
    pair.value.x.array[:] = 99  # output must not alias the mixed vector
    for name, ref in (("potential", exact), ("density", y)):
        assert results.l2_norm(result.field(name)-ref, measure=ufl.dx(domain=domain)) < 1e-11


def _transient(count, **options):
    domain = mesh.rectangle((0, 0), (1, 1), (3, 3))
    u = fields.scalar_unknown(domain, name="u", value=1.)
    w, v, dt = u.value, u.test, 1/count
    old = w.copy()
    # Natural no-flux boundaries; uniform exact solution u(t)=1/sqrt(1+2t).
    residual = (((w-old)/dt + w**3)*v + ufl.inner(ufl.grad(w), ufl.grad(v)))*ufl.dx
    return problems.nonlinear_first_order_transient_run(
        residual=operators.from_ufl(residual, name="balance", role="residual"),
        current=w, previous=old, dt=dt, steps=count, progress=False, **options)


def test_implicit_euler_convergence_and_rejected_step():
    errors = []
    for n in (10, 20, 40):
        step = _transient(n)
        result = step.solve_result()
        result.verify().require()
        assert step.completed_steps == n
        errors.append(np.max(np.abs(result.field("u").x.array - 1/np.sqrt(3))))
    assert np.all(-np.diff(np.log2(errors)) > .9), errors
    assert errors[-1] < .005

    times = []
    step = _transient(10, update_load=times.append)
    step.run(until_step=2)
    accepted = step.current.x.array.copy()
    step.problem.solver_options = solvers.newton(maximum_iterations=1, error_if_not_converged=False)
    with pytest.raises(RuntimeError, match="AFM-NEWTON-FAILED"):
        step.solve_result()
    assert step.completed_steps == 2 and times[-1] == pytest.approx(.2)
    for field in (step.current, step.previous):
        np.testing.assert_array_equal(field.x.array, accepted)
    step.problem.solver_options = None
    step.run()
    reference = _transient(10)
    reference.run()
    np.testing.assert_allclose(step.current.x.array, reference.current.x.array, atol=1e-12, rtol=0)


@pytest.mark.parametrize("sign", [1, -1], ids=["outward-derivative", "reversed"])
def test_convergence_does_not_certify_boundary_flux(sign):
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    field = fields.scalar_unknown(domain, name="u")
    u, v = field.value, field.test
    old = u.copy()
    t = dolfinx.fem.Constant(domain, 0.)
    # u = t(1+x) is exact for P1 and implicit Euler. Only the boundary sign changes.
    phi = 1 + ufl.SpatialCoordinate(domain)[0]
    source = phi + (t*phi)**3
    normal_derivative = t*ufl.FacetNormal(domain)[0]
    residual = (((u-old)/0.25 + u**3 - source)*v + ufl.inner(ufl.grad(u), ufl.grad(v)))*ufl.dx
    residual -= sign*normal_derivative*v*ufl.ds

    def update(time):
        t.value = time

    step = problems.nonlinear_first_order_transient_run(
        residual=operators.from_ufl(residual, name="balance", role="residual"),
        current=u, previous=old, dt=0.25, steps=4, update_load=update, progress=False)
    result = step.solve_result()
    result.verify().require()
    assert step.completed_steps == 4
    error = results.l2_norm(result.field("u") - phi, measure=ufl.dx(domain=domain))
    claim = VerificationClaim.compare(
        name="end_field", observable="L2_error", expected=0., actual=error,
        absolute_tolerance=1e-8, reference="u(x,1) = 1 + x on the unit square")
    report = result.verify("release", claims=[claim])
    if sign == 1:
        report.require()
    else:
        assert error > 0.1
        with pytest.raises(RuntimeError, match="end_field"):
            report.require()


def test_invalid_mixed_names_and_aliased_history():
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    for degrees in ({"a": 1}, {"a": 1, "b": 0}, {"a": 1, "b/c": 1}):
        with pytest.raises(ValueError, match="named scalar"):
            fields.mixed_scalar_unknown(domain, degrees=degrees)
    w = fields.scalar_unknown(domain).value
    with pytest.raises(ValueError, match="distinct current"):
        problems.nonlinear_first_order_transient_run(
            residual=None, current=w, previous=w, steps=1, dt=1.)


def test_precompiled_missing_kernels_do_not_advance(monkeypatch):
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    pair = fields.mixed_scalar_unknown(domain, degrees={"a": 1, "b": 1})
    matrix = operators.from_ufl(ufl.inner(pair.trial, pair.test)*ufl.dx, name="M")
    load = operators.from_ufl(pair.test[0]*ufl.dx, name="F")
    mixed = problems.linear_system(matrix, load, unknown=pair)
    step = _transient(4)

    _deny_jit(monkeypatch)
    for problem in (mixed, step):
        with pytest.raises(pack.UnsupportedForm, match="AFM-FORM-UNSUPPORTED.*key="):
            problem.solve_result()
    assert step.completed_steps == 0
    np.testing.assert_array_equal(pair.value.x.array, 0.)
    np.testing.assert_array_equal(step.current.x.array, 1.)
    np.testing.assert_array_equal(step.previous.x.array, 1.)
