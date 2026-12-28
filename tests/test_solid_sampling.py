# SPDX-License-Identifier: Apache-2.0
"""Small physical controls for shared solid, shell and linear system primitives."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import (elements, fields, fracture, mesh, operators, problems, results, studies)
from agentfem._modal_search import _symmetric


def test_assembled_roundoff_is_local_to_the_two_dofs():
    for scale in (1e-14, 1., 1e14):
        A = scale * np.diag([1., 2., 1e18])
        A[0,1] = scale * 1.e-15
        assert _symmetric(A)
        A[0,1] = scale * 1.e-6
        assert not _symmetric(A)


def test_midpoint_hex_and_gauss_values():
    box = mesh.cuboid((0.,0.,0.), (1.,2.,3.), (2,1,1), comm=MPI.COMM_SELF)
    u = fields.displacement(box, element=elements.hex20_displacement_element())
    assert len(u.space.tabulate_dof_coordinates()) == 32
    u.value.interpolate(lambda x: np.vstack((x[0]*x[2], x[1]**2, x[2])))
    p, v = results.sample_quadrature(u.value, degree=4, cells=[1])
    assert p.shape == v.shape == (1,27,3)
    rule = {"quadrature_rule": "custom", "quadrature_points": [[.5,.5,.5]],
            "quadrature_weights": [1.]}
    elements.reference_quadrature("hexahedron",rule)
    with pytest.raises(ValueError,match="Invalid"):
        elements.reference_quadrature("hexahedron",{**rule,"quadrature_points":[[.5,.5,2.]]})
    x, y, z = p[0].T
    np.testing.assert_allclose(v[0], np.c_[x*z,y*y,z], atol=1.e-12)


def test_empty_linear_load_survives_lifting():
    from agentfem import constraints

    d = mesh.rectangle((0.,0.), (1.,1.), (3,2), comm=MPI.COMM_SELF)
    u = fields.scalar_unknown(d)
    K = operators.from_ufl(ufl.dot(ufl.grad(u.trial),ufl.grad(u.test))*ufl.dx, name="K")
    edge = mesh.face(d,axis=0,value=0.,name="root")
    bc = constraints.prescribed(u, value=2., on=edge)
    for load in (0., 1., 0.):
        F = operators.from_ufl(load*u.test*ufl.dx(domain=d), name="F")
        step = problems.linear_static(K,F,unknown=u,constraints=[bc])
        step.solve()
        x = u.space.tabulate_dof_coordinates()[:,0]
        np.testing.assert_allclose(u.value.x.array, 2.+load*(x-.5*x*x), atol=1.e-10)
        assert results.external_force_resultant(step.problem) == pytest.approx(load)


def test_vertices_are_not_every_other_dof_by_accident():
    d = mesh.rectangle((0.,0.),(1.,1.),(3,1),comm=MPI.COMM_SELF)
    u = fields.displacement(d,degree=2)
    u.value.interpolate(lambda x: np.vstack((x[1],x[0])))
    r,g = fracture.dolfinx_opening_samples(u.value,tip=(0.,0.),advance=(-1.,0.),
                                         normal=(0.,1.),count=3,vertices_only=True)
    np.testing.assert_allclose(r,[1/3,2/3,1])
    np.testing.assert_allclose(g,2*r)


def test_named_contact_resultant_is_unambiguous():
    record = results.SimulationResult("contact")
    row = dict(role="contact_constraint",constraint_name="pad",complete=True,resultant=[1.,-2.])
    record.metadata["constraint_duals"] = [row, dict(row,constraint_name="other")]
    np.testing.assert_array_equal(results.contact_resultant(record,name="pad"), [1.,-2.])
    record.metadata["constraint_duals"].append(row)
    with pytest.raises(ValueError,match="one complete"):
        results.contact_resultant(record,name="pad")


def test_shell_inertia_translation_and_spin():
    d = mesh.mapped_grid(axes=([0.,2.],[0.,3.]),cell_type="quadrilateral",
                         mapping=lambda p:np.vstack((p[0],p[1],0*p[0])),comm=MPI.COMM_SELF)
    s = fields.shell(d)
    for h in (.1,.2):
        op = operators.linear_shell_mass_operator(s.trial,s.test,density=4.,thickness=h)
        M = op.assemble_matrix(bcs=None)
        try:
            for i,scale in enumerate([1.,h*h/12]):
                q = np.zeros(M.size[0])
                q[s.space.sub(i).sub(0).collapse()[1]] = 1.
                ids = np.arange(len(q), dtype=np.int32)
                assert q @ M.getValues(ids, ids) @ q == pytest.approx(24*h*scale)
        finally:
            M.destroy()


def test_edge_average_precedes_unilateral_activation():
    from agentfem import boundary_models
    from dolfinx import fem

    d = mesh.rectangle((0.,0.),(1.,1.),(1,1),comm=MPI.COMM_SELF)
    floor = mesh.face(d,axis=1,value=0.,name="base")
    plane = boundary_models.rigid_plane(point=(0.,0.),normal=(0.,1.))
    u = fields.displacement(d,degree=1)
    u.value.interpolate(lambda x: np.vstack((0*x[0],x[0]-.45)))
    def potential(sampling):
        law = boundary_models.rigid_obstacle_contact(on=floor, penalty=10., surface=plane,
                                                     gap_sampling=sampling)
        return fem.assemble_scalar(fem.form(law.energy_form(u.value)))
    assert potential("pointwise") > 0
    assert potential("edge_average") == 0
    u.value.interpolate(lambda x: np.vstack((0*x[0],x[0]-.6)))
    assert potential("edge_average") == pytest.approx(.05)
    u = fields.displacement(d,degree=2)
    with pytest.raises(ValueError,match="edge_average"):
        potential("edge_average")
