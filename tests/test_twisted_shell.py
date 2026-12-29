# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Abaqus benchmarks: Analysis of a twisted beam, tables 1 and 2."""

import numpy as np
import pytest
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh as dm
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from mpi4py import MPI

from agentfem import mesh, solvers
from agentfem.operators._linear_shell import _mitc4_plus_operator


def twisted(n, thickness, load=1., *, record=None):
    # The clamped section spans z. At the tip +y is in-plane.
    x, width = np.meshgrid(np.linspace(0., 12., 6*n+1), np.linspace(-.55, .55, n+1),
                           indexing="ij")
    angle = np.pi*x/24.
    xyz = np.column_stack([a.ravel() for a in (x, width*np.sin(angle), width*np.cos(angle))])
    start = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    cells = start[:, None] + np.array([0, n+1, 1, n+2])
    Q = element("P", "quadrilateral", 1, shape=(3,))
    domain = mesh.from_arrays(cells=cells, coordinates=xyz, coordinate_element=ufl.Mesh(Q),
                              comm=MPI.COMM_SELF)
    W = fem.functionspace(domain, mixed_element([Q, Q]))
    clamp = dm.locate_entities_boundary(domain, 1, lambda X: np.isclose(X[0], 0.))
    bc = fem.dirichletbc(fem.Function(W), fem.locate_dofs_topological(W, 1, clamp))
    tip = dm.locate_entities(domain, 0, lambda X: np.isclose(X[0], 12.) & np.isclose(X[1], 0.))
    assert len(tip) == 1
    op = _mitc4_plus_operator(ufl.TrialFunction(W), ufl.TestFunction(W),
                              young=29.e6, poisson=.22, thickness=thickness)
    state = fem.Function(W)
    K = assemble_matrix(fem.form(op.expression), bcs=[bc])
    K.assemble()
    solver = solvers.create_ksp(domain.comm, solvers.LinearSolverOptions())
    solver.setOperators(K)
    force = state.x.petsc_vec.duplicate()
    values = []
    action = ufl.action(op.expression, state)
    work_form = fem.form(ufl.action(action, state))
    try:
        for axis in (1, 2):
            dof, = fem.locate_dofs_topological(W.sub(0).sub(axis), 0, tip)
            force.set(0.)
            force.setValue(int(dof), load)
            force.assemble()
            solver.solve(force, state.x.petsc_vec)
            assert solver.getConvergedReason() > 0
            energy2 = fem.assemble_scalar(work_form)
            work = load*state.x.array[dof]
            initial = abs(energy2/work-1)
            # One iterative refinement for an ill-conditioned thin panel.
            # Form f - a(u,v) directly, not f - K @ u with the rounded K.
            if abs(energy2-work) > 1e-7*abs(work):
                residual = assemble_vector(fem.form(action))
                correction = force.duplicate()
                try:
                    residual.aypx(-1., force)
                    bc.set(residual.array)
                    solver.solve(residual, correction)
                    assert solver.getConvergedReason() > 0
                    state.x.petsc_vec.axpy(1., correction)
                    energy2 = fem.assemble_scalar(work_form)
                    work = load*state.x.array[dof]
                finally:
                    residual.destroy()
                    correction.destroy()
            assert abs(energy2-work) < 1e-7*abs(work), (n, axis, energy2, work)
            if record:
                record(f"relative_work_gap_before_after_{n}_{axis}",
                       [float(initial), float(abs(energy2/work-1))])
            values.append(float(state.x.array[dof]))
    finally:
        force.destroy()
        solver.destroy()
        K.destroy()
    return values


@pytest.mark.parametrize("thickness,load,reference", [
    (.32, 1., (.005424, .001754)),
    (.05, 1., (1.39, .3431)),
    # Benchmarking Computational Shell Models, Table 10 (S4 extrapolation).
    # Swap transverse axes to match the Abaqus benchmark's root orientation.
    (.0032, 1.e-6, (.00524993, .00129514)),
])
def test_twisted_beam(thickness, load, reference, record_property):
    values = np.array([twisted(n, thickness, load, record=record_property)
                       for n in (2, 4, 8, 16)])
    record_property("tip_y_z", values.tolist())
    assert np.max(abs(values[-1]/reference-1)) < .02, values
    assert np.max(abs((values[-1]-values[-2])/reference)) < .01, values


def test_warp_tying_against_compatible_membrane(monkeypatch, record_property):
    from agentfem.operators import _mitc4

    reference = np.array([.00524993, .00129514])
    tied = twisted(2, .0032, 1.e-6)
    # Change only membrane interpolation. Do not admit warped cells through
    # the planar operator or change the director/shear/solver treatment.
    monkeypatch.setattr(_mitc4, "assumed_membrane", lambda domain, u, xi, raw: raw)
    raw = twisted(2, .0032, 1.e-6)
    record_property("compatible_then_tied", [raw, tied])
    assert np.all(abs(tied/reference-1) < abs(raw/reference-1))
