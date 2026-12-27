# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy

import dolfinx
import numpy as np
import pytest
import ufl

from agentfem import constraints, fields, mesh, operators, problems, results, solvers, time
from agentfem.backends import _compiled_forms as pack
from agentfem.verification import VerificationClaim


@pytest.mark.parametrize("nonlinear", [False, True])
def test_manufactured_convergence(nonlinear):
    solve = runpy.run_path(str(Path(__file__).parents[1] / "examples/custom_weak_forms.py"))["solve"]
    errors = [solve(n, nonlinear=nonlinear).quantity("L2_error") for n in (8, 16, 32)]
    assert np.all(-np.diff(np.log2(errors)) > 1.9), errors


def test_installed_pde_routes_and_operator_snippets(tmp_path):
    from agentfem._task_discovery import task_record
    from agentfem.integrations.pdeagent_bench import SUPPORTED_FAMILIES

    for family in SUPPORTED_FAMILIES:
        route = task_record(family)
        assert route["matches"] and not route["execution_checked"], family
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2), cell_type="triangle")
    w = fields.scalar_unknown(domain)
    for query in ("poisson", "helmholtz", "wave", "convection_diffusion", "stokes", "biharmonic", "vector scalar"):
        task = task_record(query)["matches"][0]
        data = dict(domain=domain, w=w, k=1., f=1., mu=-2. if query == "helmholtz" else 0.,
                    c=1., beta=(1., 0.), nu=1.)
        if query in ("stokes", "biharmonic", "vector scalar"):
            data.update(wall=lambda x: np.any(np.isclose(x[:2], 0.) | np.isclose(x[:2], 1.), axis=0),
                        xy=(.5, .5), g=1.)
            if query != "biharmonic":
                data["f"] = ufl.as_vector((1., 0.))
        exec(task["snippet"], data)
        for key in ("K", "F", "system", "advection", "frozen_burgers"):
            if key in data:
                data[key].check()
        if query == "stokes":
            assert len(data["a"].arguments()) == 2
            assert np.max(abs(data["velocity"].x.array)) < 1e-12
            x = ufl.SpatialCoordinate(domain)
            assert results.l2_norm(data["pressure"] - (x[0]-.5), measure=ufl.dx(domain=domain)) < 1e-12
            result = data["result"]
            output = results.write_result_fields(result, tmp_path / "flow.xdmf")
            assert not output.warp_compatible and output.warp_field is None
            import h5py
            with h5py.File(output.hdf5) as h:
                assert not h.attrs["warp_compatible"]
                assert set(h["Frames/0000/Point"]) == {"Velocity", "Pressure"}
            with pytest.raises(ValueError, match="non-displacement"):
                results.write_result_fields(result, tmp_path / "bad.xdmf", deformation_scale=1.)


def test_mixed_vector_history_is_not_displacement(tmp_path):
    import h5py
    d = mesh.rectangle((0., 0.), (1., 1.), (2, 2))
    pair = fields.mixed_unknown(d, degrees={"A": 1, "b": 1}, vectors=("A",))
    old = pair.value.copy()
    a, b = ufl.split(pair.value)
    a0, b0 = ufl.split(old)
    v, q = ufl.split(pair.test)
    residual = (ufl.dot(a-a0-ufl.as_vector((1., 2.)), v) + (b-b0-3)*q)*ufl.dx
    step = problems.nonlinear_first_order_transient_run(
        residual=residual, current=pair, previous=old, dt=1., steps=2, save_every=1, progress=False)
    result = step.solve_result(output=tmp_path / "series.xdmf")
    assert not result.metadata["field_output"]["warp_compatible"]
    assert result.metadata["field_output"]["warp_field"] is None
    with h5py.File(tmp_path / "series.h5") as h:
        assert not h.attrs["warp_compatible"]
        for i in range(3):
            point = h[f"Frames/{i:04d}/Point"]
            assert set(point) == {"A", "b"}
            np.testing.assert_allclose(point["A"][:], np.tile([i, 2*i, 0], (9, 1)), atol=1e-12)
            np.testing.assert_allclose(point["b"][:], 3*i, atol=1e-12)


def test_scalar_reference_matches_exactly_one_pressure_dof():
    domain = mesh.rectangle((0, 0), (1, 1), (4, 4), cell_type="triangle")
    vp = fields.velocity_pressure(domain)
    bc = constraints.pin(vp.pressure, at=(.5, .5), value=2.)
    point = bc.dirichlet[0].match_evidence
    assert point["owned_global_dofs"] == 1
    np.testing.assert_allclose(point["matched_coordinates"], [[.5, .5]])
    with pytest.raises(ValueError, match="PIN-EMPTY"):
        constraints.pin(vp.pressure, at=(.1, .1))
    with pytest.raises(ValueError, match="PIN-AMBIGUOUS"):
        constraints.pin(vp.pressure, at=(.5, .5), tolerance=.4)
    with pytest.raises(ValueError, match="Scalar pin"):
        constraints.pin(vp.pressure, at=(.5,))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_pressure_gauge_does_not_prove_compatible_flux(sign):
    # Boundary trace (x, ±y): the divergence theorem gives flux 1 ± 1.
    from validation.portability.mixed_equations import stokes, walls
    reference, _, dx = stokes(8)
    vp = reference.unknown
    vp.velocity.value.interpolate(lambda x: np.vstack((x[0], sign*x[1])))
    vp.value.x.scatter_forward()
    wall = constraints.hold_current(vp.velocity.value, on=walls)
    problem = problems.linear_system(
        operators.from_ufl(reference.system.lhs_form(), name="K"),
        operators.from_ufl(reference.system.rhs_form(), name="F"),
        unknown=vp, constraints=[wall, constraints.pin(vp.pressure, at=(.5, .5))],
        solver_options=reference.solver_options)
    result = problem.solve_result()
    assert result.verify().converged
    flux = results.integral(ufl.div(result.field("Velocity")), measure=dx)
    residual = problem.reaction_field().sub(1).collapse()
    np.testing.assert_allclose([flux, max(abs(residual.x.array))], 1+sign, atol=1e-11, rtol=0.)
    claim = VerificationClaim.compare(name="net_flux", observable="integrated divergence",
        actual=flux, expected=0., absolute_tolerance=1e-11, reference="closed incompressible flow")
    assert result.verify("release", claims=[claim]).acceptable == (sign == -1.)


def test_vector_scalar_snapshots_keep_block_shapes_and_do_not_alias():
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    for bad in ("A", ("unknown",), ("A", "A")):
        with pytest.raises(ValueError, match="distinct blocks"):
            fields.mixed_unknown(domain, degrees={"q": 1, "A": 2}, vectors=bad)
    pair = fields.mixed_unknown(domain, degrees={"q": 1, "A": 2}, vectors=("A",))
    pair.value.sub(1).interpolate(lambda x: np.vstack((x[0], 2*x[1])))
    fields_out = pair.snapshots()
    pair.value.x.array[:] = 9
    assert fields_out["q"].ufl_shape == ()
    assert fields_out["A"].ufl_shape == (2,)
    x, y = ufl.SpatialCoordinate(domain)
    error = fields_out["A"] - ufl.as_vector((x, 2*y))
    assert results.l2_norm(error, measure=ufl.dx(domain=domain)) < 1e-12
    np.testing.assert_array_equal(fields_out["q"].x.array, 0.)


def test_mixed_transient_guidance_with_spatial_term():
    from agentfem._task_discovery import task_record

    task = task_record("mixed transient")["matches"][0]
    domain = mesh.rectangle((0, 0), (1, 1), (2, 2))
    data = dict(domain=domain, steps=4, dt=0.25, bcs=[])
    # Balanced production leaves A-B zero. Each field grows at unit rate.
    spatial = "S = ((a-b)**3*(p-q) - p - q)*ufl.dx"
    exec(task["snippet"].replace("# Insert S here.", spatial), data)
    data["r"].verify().require()
    for key in ("A", "B"):
        np.testing.assert_allclose(data[key].x.array, 1., atol=1e-12, rtol=0)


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


def _coupled_problem(*, transient=True, names=("A", "B")):
    domain = mesh.rectangle((0, 0), (1, 1), (3, 3), cell_type="triangle")
    pair = fields.mixed_scalar_unknown(domain, degrees=dict.fromkeys(names, 1))
    a, b = ufl.split(pair.value)
    p, q = ufl.split(pair.test)
    x, y = ufl.SpatialCoordinate(domain)
    nx, ny = ufl.FacetNormal(domain)
    t = dolfinx.fem.Constant(domain, 0. if transient else 1.)
    # A=t*x, B=2*t*y. The exchange cancels in the sum, not in either equation.
    exchange = (a-b)**3 - t**3*(x-2*y)**3
    residual = (ufl.inner(ufl.grad(a), ufl.grad(p)) + ufl.inner(ufl.grad(b), ufl.grad(q))
                + exchange*(p-q) - x*p - 2*y*q)*ufl.dx - t*(nx*p + 2*ny*q)*ufl.ds
    if not transient:
        return problems.nonlinear(residual + (a*p + b*q)*ufl.dx, pair)

    old = pair.value.copy()
    a0, b0 = ufl.split(old)
    dt = 0.25
    residual += ((a-a0)*p + (b-b0)*q)/dt*ufl.dx

    update = time.input_update(lambda now: setattr(t, "value", now), effects="rhs",
                               name="clock", identity={"law": "t"})
    return problems.nonlinear_first_order_transient_run(
        residual=operators.from_ufl(residual, name="exchange", role="residual"),
        current=pair, previous=old, dt=dt, steps=4, update_load=update,
        save_every=1, progress=False)


@pytest.mark.parametrize("transient", [False, True])
def test_coupled_nonlinear_fields_and_saved_frames(transient, tmp_path):
    import h5py
    problem = _coupled_problem(transient=transient)
    output = tmp_path / "exchange.xdmf"
    result = problem.solve_result(output=output) if transient else problem.solve_result()
    result.verify().require()
    assert set(result.fields) == {"A", "B"}
    live = problem.current if transient else problem.solution
    domain = live.function_space.mesh
    x, y = ufl.SpatialCoordinate(domain)
    live.x.array[:] = 0.
    for name, exact in (("A", x), ("B", 2*y)):
        assert results.l2_norm(result.field(name)-exact, measure=ufl.dx(domain=domain)) < 1e-8
    if transient:
        assert result.metadata["step"]["procedure"]["nonlinear"]
        assert not result.metadata["field_output"]["warp_compatible"]
        with h5py.File(output.with_suffix(".h5")) as h5:
            assert len(h5["Frames"]) == 5
            for i, frame in enumerate(h5["Frames"].values()):
                t = i/4
                assert frame.attrs["coordinate"] == t
                x, y = frame["Geometry"][:, :2].T
                np.testing.assert_allclose(frame["Point/A"][:], t*x, atol=1e-8)
                np.testing.assert_allclose(frame["Point/B"][:], 2*t*y, atol=1e-8)


def test_coupled_failed_step_and_restart(tmp_path):
    step = _coupled_problem()
    step.run(until_step=2)
    accepted = step.current.x.array.copy()
    step.problem.solver_options = solvers.newton(maximum_iterations=1, error_if_not_converged=False)
    with pytest.raises(RuntimeError, match="AFM-NEWTON-FAILED"):
        step.run()
    assert step.completed_steps == 2
    for field in (step.current, step.previous):
        np.testing.assert_array_equal(field.x.array, accepted)
    path = step.save_checkpoint(tmp_path / "coupled")
    swapped = _coupled_problem(names=("B", "A"))
    with pytest.raises(ValueError, match="component order"):
        swapped.load_checkpoint(path)
    assert swapped.completed_steps == 0
    np.testing.assert_array_equal(swapped.current.x.array, 0.)
    resumed = _coupled_problem()
    resumed.load_checkpoint(path)
    assert resumed.completed_steps == 2
    result = resumed.solve_result()
    reference = _coupled_problem().solve_result()
    for name in ("A", "B"):
        np.testing.assert_allclose(result.field(name).x.array, reference.field(name).x.array,
                                   rtol=0, atol=1e-12)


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
    for problem in (mixed, step, _coupled_problem(transient=False), _coupled_problem()):
        with pytest.raises(pack.UnsupportedForm, match="AFM-FORM-UNSUPPORTED.*key="):
            problem.solve_result()
    assert step.completed_steps == 0
    np.testing.assert_array_equal(pair.value.x.array, 0.)
    np.testing.assert_array_equal(step.current.x.array, 1.)
    np.testing.assert_array_equal(step.previous.x.array, 1.)
