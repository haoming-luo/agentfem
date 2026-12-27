# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent interpolation, equilibrium, reduction and modal diagnostics."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import ufl
from basix.ufl import element
from dolfinx import mesh as dmesh
from mpi4py import MPI

from agentfem import dynamics, fields, mesh, models, operators, studies


def _line(n, frame, *, buckling=False):
    x = np.linspace(0., 1., n+1)
    line = mesh.from_arrays(
        cells=np.column_stack((np.arange(1, n+1), np.arange(n))),
        coordinates=x[:, None] * frame[0],
        coordinate_element=ufl.Mesh(element("Lagrange", "interval", 1, shape=(3,))),
        comm=MPI.COMM_SELF,
    )
    study = studies.buckling_solid if buckling else studies.modal_solid
    model = models.create(study=study(dimension=3), mesh=line)
    u = model.field(fields.vector_unknown(line, name="generalized", dim=6))
    K = operators.euler_bernoulli_beam_operator(
        u.trial, u.test, frame=frame, rigidities=(100., 60., 5., 3.))
    return model, u, K


def _matrix(op):
    mat = op.assemble_matrix(bcs=None)
    try:
        ids = np.arange(mat.getSize()[0], dtype=np.int32)
        return mat.getValues(ids, ids)
    finally:
        mat.destroy()


@pytest.mark.parametrize("Q", [np.eye(3), np.array([[1, 2, 2], [-2, 2, -1], [-2, -1, 2]])/3])
def test_hermite_and_rotary_mass_in_rotated_frame(Q):
    _, u, K = _line(1, Q)
    args = u.trial, u.test
    M = operators.euler_bernoulli_mass_operator(*args, frame=Q, line_density=2., polar_inertia=.3)
    G = operators.beam_geometric_stiffness(*args, frame=Q, axial_force=-1., theory="euler_bernoulli")
    T = operators.timoshenko_mass_operator(*args, frame=Q, line_density=2., rotary_inertias=(.3,.2,.1))
    nodes = np.argsort(u.space.tabulate_dof_coordinates() @ Q[0])
    ids = (6*nodes[:,None]+np.arange(6)).ravel()
    R = np.kron(np.eye(4), Q)

    def local(op):
        return R @ _matrix(op)[np.ix_(ids,ids)] @ R.T

    index = np.ix_([1,5,7,11],[1,5,7,11])
    block = local(K)
    assert np.linalg.matrix_rank(block, tol=1.e-10) == 6
    assert np.allclose(block[index], 3*np.array([[12,6,-12,6],[6,4,-6,2],
                                                [-12,-6,12,-6],[6,2,-6,4]]))
    assert np.allclose(local(M)[index], np.array([[156,22,54,-13],[22,4,13,-3],
                                                  [54,13,156,-22],[-13,-3,-22,4]])/210)
    assert np.allclose(local(G)[index], -np.array([[36,3,-36,3],[3,4,-3,-1],
                                                   [-36,-3,36,-3],[3,-1,-3,4]])/30)
    assert np.allclose(local(T), np.kron(np.array([[2,1],[1,2]])/6, np.diag([2,2,2,.3,.2,.1])))


def test_cantilever_buckling_and_component_extraction():
    Q = np.eye(3)
    model,u,K = _line(8,Q,buckling=True)
    root = lambda x: np.isclose(x[0],0.)
    model.fix(u,location=root,components=tuple(range(6)))
    result = model.step(target=u,K=K,reference_axial_force=-1.,
                        reference_name="unit compression",modes=1).solve_result()
    assert result.quantity("load_factors")[0] == pytest.approx(3.*np.pi**2/4,rel=1.e-5)
    model,u,K = _line(8,Q)
    model.fix(u,location=root,components=tuple(range(6)))
    M = operators.euler_bernoulli_mass_operator(
        u.trial,u.test,frame=Q,line_density=2.,polar_inertia=.3)
    step = model.step(target=u,K=K,M=M,modes=2)
    part = dynamics.ModalComponent.from_step(step, interface_point=lambda x: np.isclose(x[0],1.))
    assert len(part.interface_dofs) == 6
    assert part.projection().shape == (48,8)
    with pytest.raises(ValueError,match="Keep every interface"):
        dynamics.ModalComponent.from_step(step, interface_point=root)


@pytest.mark.parametrize("left,right", [("free","free"),("fixed","fixed"),("fixed","free")])
def test_fully_retained_components_match_joined_system(left,right):
    K = np.array([[2.,-1.,0.],[-1.,2.,-1.],[0.,-1.,1.]])
    c = dynamics.ModalComponent(K, np.diag([1.,1.,.5]), (2,), 2, left)
    joined = dynamics.solve_component_modes([c,replace(c,interface=right)],modes=5)
    assert np.allclose(joined.eigenvalues, 2.-2.*np.cos(np.arange(1,6)*np.pi/6))
    assert np.allclose(joined.modes[2],joined.modes[5])
    assert np.max(joined.residual_norms) < 1.e-12
    with pytest.raises(ValueError,match="positive definite"):
        replace(c,stiffness=np.zeros_like(K)).projection()


def test_modal_quality_rejection_is_actionable():
    from agentfem.mechanics.modal import _modal_failure
    info = SimpleNamespace(
        accepted_modes=2,requested_modes=2,residual_norms=(1.e-8,1.e-3),
        residual_tolerance=1.e-7,orthogonality_tolerance=1.e-7,
        mass_orthogonality_error=1.e-5,stiffness_diagonalization_error=1.e-6,
        mass_symmetric=True,stiffness_symmetric=True,selected_clusters_complete=True)
    evidence = _modal_failure(info,1.e-9).as_dict()
    assert [f["metric"] for f in evidence["failures"]] == [
        "relative_residual", "mass_orthogonality_error", "stiffness_diagonalization_error"]
    assert evidence["failures"][0]["mode"] == 2


def test_declared_scalar_modal_operators_must_share_target_space():
    domain = dmesh.create_interval(MPI.COMM_SELF,8,[0.,1.])
    model = models.create(study=studies.modal_solid(dimension=1),mesh=domain)
    u = model.field(fields.scalar_unknown(domain,degree=1,name="u"))
    v = fields.scalar_unknown(domain,degree=2,name="v")
    K = operators.from_ufl(u.trial.dx(0)*u.test.dx(0)*ufl.dx,name="K")
    M = operators.from_ufl(v.trial*v.test*ufl.dx,name="M")
    with pytest.raises(ValueError,match="AFM-MODAL-SPACE"):
        model.step(target=u,K=K,M=M,modes=1)
