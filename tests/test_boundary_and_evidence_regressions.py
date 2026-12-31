# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for multi-region analysis and evidence retention."""
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import assembly, constitutive, fields, mesh, models, results, studies, verification


def test_verification_accumulates_and_rejects_conflicting_evidence():
    r = results.SimulationResult("ordered")
    def comparison(name, value):
        return verification.VerificationClaim.compare(
            name=name, observable="u", actual=value, expected=1., reference="unit translation")
    a = verification.report(comparison("first", 0.))
    b = verification.report(comparison("last", 1.))
    r.add_verification(a)
    r.add_verification(b)
    assert not r.verification.acceptable
    with pytest.raises(ValueError, match="Conflicting"):
        r.add_verification(verification.report(comparison("first", 1.)))
    assert len(r.verification.claims) == 2
    assert r.add_verification(b, replace=True).acceptable


@pytest.mark.parametrize("nu,warning", [(.3,False),(.49,True),(.499,True),(.4999,True)])
def test_near_incompressibility_validation(nu, warning):
    d = mesh.rectangle((0.,0.),(1.,1.),(2,2),cell_type="quadrilateral")
    m = models.create(study=studies.static_solid(dimension=2,assumption="plane_strain"),mesh=d)
    u = m.field(fields.displacement(d))
    m.material(constitutive.isotropic_elastic(young=1000.,poisson=nu,density=1.))
    m.fix(u,location=lambda x: np.isclose(x[0],0.),component=1)
    m.fix(u,location=lambda x: np.isclose(x[0],1.),component=1)
    from agentfem.constraints import dirichlet_constraints
    assert len({c.name for c in dirichlet_constraints(m.constraints)})==2
    from agentfem import operators
    material = m.materials[0].item
    for mean in (None, False, True):
        options = {}
        if mean is not None:
            options["K"] = operators.elastic_stiffness(
                u, material, study=m.study, mean_dilatation=mean)
        report = m.validate(target=u, step_options=options)
        assert any(i.code == "AFM-ELASTIC-LOCKING" for i in report.warnings) == (warning and not mean)


def test_newton_loads_overlap_and_local_tag_reuse():
    import dolfinx
    if not dolfinx.has_petsc:
        pytest.skip("PETSc Newton backend")
    from dolfinx import fem
    import ufl
    from agentfem.backends import _newton
    from agentfem import solvers
    d = mesh.rectangle((0.,0.),(1.,1.),(4,1),cell_type="quadrilateral")
    m = models.create(study=studies.static_solid(dimension=2,assumption="plane_strain"),mesh=d)
    u = m.field(fields.displacement(d))
    top = mesh.face(d,axis="y",value=1.,tag=1)
    half = mesh.boundary(d,lambda x:np.isclose(x[1],1.) & (x[0]<=.5),tag=1,name="half")
    m.traction((2.,0.),on=top)
    m.traction((3.,0.),on=half)
    expr = m.external_force(u).expression
    tangent = ufl.inner(u.trial,u.test)*ufl.dx
    residual, _ = _newton.prepare(expr,tangent,u.value,[],solvers.newton())
    actual = assembly.assemble_vector(residual)
    try:
        expected = sum((fem.assemble_vector(fem.form(load.form(u.test))).array.copy()
                        for load in m.loads))
        assert np.isclose(d.comm.allreduce(expected.sum(),op=MPI.SUM),3.5)
        assert np.isclose(d.comm.allreduce(actual.array.sum(),op=MPI.SUM),3.5)
        if d.comm.size==1:
            assert np.allclose(actual.array,expected)
    finally:
        actual.destroy()


@pytest.mark.parametrize("projection", [True, False])
def test_support_and_projection_diagnostics(projection):
    import ufl
    from agentfem import operators
    d = mesh.rectangle((0.,0.),(2.,1.),(2,1),cell_type="quadrilateral")
    m = models.create(study=studies.static_solid(dimension=2,assumption="plane_strain"),mesh=d)
    u = m.field(fields.displacement(d))
    F = operators.from_ufl((2*u.test[0]-3*u.test[1])*ufl.dx,name="load")
    base = operators.from_ufl(ufl.dot(u.trial,u.test)*ufl.dx, name="backing",
        kind="projection" if projection else "elastic_support")
    K = base if projection else base+2*base
    r = m.step(target=u,K=K,F=F).solve_result()
    if projection:
        assert r.metadata["static_equilibrium"]["status"] == "not_applicable"
        assert "relative_force_balance_error" not in r.quantities
    else:
        np.testing.assert_allclose(r.quantity("elastic_support_force_resultant"),[-4.,6.])
        assert r.quantity("relative_force_balance_error") < 1.e-11
        assert r.metadata["static_equilibrium"]["moment_about_origin"]["absolute_error"] < 1.e-10


def test_axisymmetric_global_balance_does_not_use_radial_translation():
    d = mesh.rectangle((1.,0.), (2.,1.), (4,2), cell_type="quadrilateral")
    m = models.create(study=studies.static_solid(dimension=2, assumption="axisymmetric"),mesh=d)
    m.material(constitutive.isotropic_elastic(young=1.e4, poisson=.25, density=1.))
    u = m.field(fields.displacement(d))
    m.fix(u,on=mesh.face(d, axis="y",value=0., tag=1),component=1)
    m.traction((2.,0.),on=mesh.face(d, axis="x",value=1., tag=2))
    r = m.step(target=u).solve_result()
    eq = r.metadata["static_equilibrium"]
    assert eq["checked_components"] == ["z"]
    assert abs(eq["excluded_radial_generalized_force"]) > 1.
    assert r.quantity("relative_force_balance_error") < 1.e-10
