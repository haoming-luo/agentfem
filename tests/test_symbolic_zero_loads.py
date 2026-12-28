# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Literal zero must preserve virtual work without hiding invalid scalar forms."""

import dolfinx
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import constitutive, constraints, fields, loads, mesh, models, operators, problems, results, studies
from agentfem.backends import _compiled_forms as pack


def square():
    return mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_SELF)


@pytest.mark.parametrize("family", ["Lagrange", "DG"])
def test_field_pressure_at_rest_loaded_and_unloaded(family):
    d = square()
    right = mesh.boundary(d, lambda x: np.isclose(x[0], 1.), tag=2)
    left = mesh.boundary(d, lambda x: np.isclose(x[0], 0.), tag=1)
    p = fem.Function(fem.functionspace(d, (family, 1)))
    p.interpolate(lambda x: 2*x[1])
    for factor in (0., 1., 0.):
        model = models.create(study=studies.static_solid(dimension=2, assumption="plane_stress"), mesh=d)
        u = model.field(fields.displacement(d))
        model.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
        model.fix(u, on=left)
        model.pressure(factor*p, on=right)
        step = model.step(target=u)
        step.solve()
        support = results.reaction_force_moment(step, on=left, about=(0., 0.))
        np.testing.assert_allclose(support.force, [factor, 0.], atol=1.e-12)
        assert support.moment == pytest.approx(-2*factor/3, abs=1.e-12)
        if not factor:
            np.testing.assert_array_equal(u.value.x.array, 0.)


def test_zero_temperature_increment_in_user_bar_weak_form():
    d = mesh.from_arrays(coordinates=np.array([[0., 0.], [1., 0.], [2., 0.]]),
                         cells=np.array([[0, 1], [1, 2]]), cell_type="interval", comm=MPI.COMM_SELF)
    u = fields.vector_unknown(d, dim=2)
    fixed = constraints.fixed(u, location=lambda x: np.isclose(x[0], 0.))
    guide = constraints.fixed(u, location=lambda x: x[0] > 0., components=(1,))
    end = mesh.cells(d, where=lambda x: x[0] > .9, name="heated", tag=7)
    K = operators.from_ufl(ufl.div(u.trial)*ufl.div(u.test)*ufl.dx, name="axial")
    for delta in (0., 100., 0.):
        Q = operators.from_ufl(1.e-5*delta*ufl.div(u.test)*end.measure, name="expansion")
        problem = problems.linear_system(K, Q, unknown=u, constraints=[fixed, guide])
        problem.system.check()
        assert problem.system.F.name == "expansion"
        assert problem.system.rhs_form().integrals()[0].subdomain_id() == 7
        problem.solve_result()
        x = u.space.tabulate_dof_coordinates()[:, 0]
        np.testing.assert_allclose(u.value.x.array[::2], 1.e-5*delta*np.maximum(x-1., 0.), atol=1.e-14)


def test_symbolic_zero_is_bound_to_its_mesh_and_shape():
    d = square()
    right = mesh.boundary(d, lambda x: np.isclose(x[0], 1.))
    u = fields.displacement(d)
    t = fields.scalar_unknown(d)
    for load, field in [(loads.heat_flux(0.*t.value, on=right), t),
                        (loads.heat_source(0.*t.value, target=t), t),
                        (loads.traction(0.*u.value, on=right), u),
                        (loads.body_force(0.*u.value, domain=d), u)]:
        assert load.value.ufl_shape == field.test.ufl_shape
        form = load.form(field.test)
        assert form.arguments() == (field.test,)
        np.testing.assert_array_equal(fem.assemble_vector(fem.form(form)).array, 0.)
    with pytest.raises(ValueError, match="AFM-LOAD-SHAPE"):
        loads.pressure(0.*u.value, on=right)
    with pytest.raises(ValueError, match="AFM-LOAD-SHAPE"):
        loads.traction(0.*t.value, on=right)
    with pytest.raises(ValueError, match="AFM-LOAD-DOMAIN"):
        loads.pressure(fem.Constant(square(), 0.), on=right)
    for load, field in [(loads.body_force(0.*u.value), u), (loads.heat_source(0.), t),
                        (loads.neumann(0.*t.value, right.measure), t)]:
        assert load.form(field.test).arguments() == (field.test,)
    with pytest.raises(ValueError, match="AFM-LOAD-SHAPE"):
        loads.body_force(0.*u.value).form(t.test)


def test_only_a_true_zero_on_the_correct_mesh_may_recover_its_test_space(monkeypatch):
    d = square()
    u = fields.scalar_unknown(d)
    K = u.trial*u.test*ufl.dx
    other = square()
    with pytest.raises(ValueError, match="AFM-LOAD-DOMAIN"):
        operators.linear_system(K, 0.*ufl.dx(domain=other))
    for scalar in (1.e-30*ufl.dx(domain=d), fem.Constant(d, 0.)*ufl.dx, ufl.Form([])):
        with pytest.raises(ValueError, match="AFM-SYS-002"):
            operators.linear_system(K, scalar)
    monkeypatch.setattr(fem, "form", lambda *a, **kw: pytest.fail("unexpected JIT"))
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    def missing(key):
        raise pack.UnsupportedForm("missing")

    monkeypatch.setattr(pack, "_load", missing)
    for field in (u, fields.mixed_scalar_unknown(d, degrees={"q": 1, "p": 2})):
        mass = ufl.inner(field.trial, field.test)*ufl.dx
        rhs = operators.linear_system(mass, 0.*ufl.dx(domain=d)).rhs_form()
        expected = operators.body_force_vector(np.zeros(field.test.ufl_shape), field).expression
        assert rhs.signature() == expected.signature()
        with pytest.raises(pack.UnsupportedForm, match="AFM-FORM-UNSUPPORTED.*key="):
            pack.bind(rhs, field.space)
