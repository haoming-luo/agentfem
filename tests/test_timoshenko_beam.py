"""Independent straight-beam references; no fitted golden displacement."""

import numpy as np
import pytest
import ufl
from basix.ufl import element
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from mpi4py import MPI
from petsc4py import PETSc

from agentfem import mesh, operators


def setup(n=8, rotated=False, rigidities=(100., 20., 30., 7., 2., 3.),
          graded=False, reversed_cells=False, comm=MPI.COMM_SELF):
    frame = np.eye(3)
    if rotated:
        frame = np.array([[1, 2, 2], [-2, 2, -1], [-2, -1, 2]]) / 3
    x = np.linspace(0, 1, n + 1)
    if graded:
        x = x**1.5
    cells = np.column_stack((np.arange(n), np.arange(1, n + 1)))
    if reversed_cells:
        cells = cells[:, ::-1].copy()
    coordinates = x[:, None] * frame[0]
    if comm.rank != 0:
        cells = np.empty((0, 2), dtype=np.int64)
        coordinates = np.empty((0, 3), dtype=float)
    domain = mesh.from_arrays(
        cells=cells,
        coordinates=coordinates,
        coordinate_element=ufl.Mesh(element("Lagrange", "interval", 1, shape=(3,))),
        comm=comm)
    V = fem.functionspace(domain, ("Lagrange", 1, (6,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    op = operators.timoshenko_beam_operator(u, v, frame=frame, rigidities=rigidities)
    return domain, V, v, op, frame


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("channel", range(6))
def test_cantilever_channels_and_energy(channel, rotated, record_property):
    n = 16
    domain, V, v, op, frame = setup(n, rotated)
    domain.topology.create_connectivity(0, 1)
    root = fem.locate_dofs_geometrical(V, lambda x: np.linalg.norm(x, axis=0) < 1e-12)
    bc = fem.dirichletbc(np.zeros(6, dtype=PETSc.ScalarType), root, V)
    tip = dmesh.locate_entities_boundary(domain, 0, lambda x: np.linalg.norm(x, axis=0) > .999)
    tags = dmesh.meshtags(domain, 0, tip, np.ones(len(tip), dtype=np.int32))
    direction = frame[channel % 3]
    load = sum(direction[i] * v[i + (3 if channel >= 3 else 0)] for i in range(3))
    L = load * ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    problem = LinearProblem(op.expression, L, bcs=[bc],
                            petsc_options_prefix="beam_test_",
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    solution = problem.solve()
    value = fem.assemble_scalar(fem.form(ufl.action(L, solution)))
    # Unit tip force/moment. P1 bending loses 1/(4*n*n) of its bending
    # compliance, while axial, shear and constant-curvature terms are exact.
    refs = [1/100, 1/(3*3) + 1/20, 1/(3*2) + 1/30, 1/7, 1/2, 1/3]
    record_property("response", value)
    record_property("reference", refs[channel])
    record_property("relative_error", abs(value/refs[channel]-1))
    assert abs(value / refs[channel] - 1) < 1e-3
    strain_energy = .5 * fem.assemble_scalar(fem.form(
        ufl.action(ufl.action(op.expression, solution), solution)))
    assert strain_energy == pytest.approx(.5 * value, rel=1e-10)
    assert problem.solver.getConvergedReason() > 0


@pytest.mark.parametrize("ratio", [10., 100., 1000.])
def test_no_shear_locking_under_refinement(ratio, record_property):
    errors = []
    for n in (4, 8, 16):
        domain, V, v, op, _ = setup(n, rigidities=(ratio**2, ratio**2, ratio**2, 1., 1., 1.))
        root = fem.locate_dofs_geometrical(V, lambda x: x[0] < 1e-12)
        bc = fem.dirichletbc(np.zeros(6, dtype=PETSc.ScalarType), root, V)
        domain.topology.create_connectivity(0, 1)
        tip = dmesh.locate_entities_boundary(domain, 0, lambda x: x[0] > .999)
        tags = dmesh.meshtags(domain, 0, tip, np.ones(len(tip), dtype=np.int32))
        L = v[1] * ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
        p = LinearProblem(op.expression, L, bcs=[bc], petsc_options_prefix="beam_thin_",
                          petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        sol = p.solve()
        value = fem.assemble_scalar(fem.form(ufl.action(L, sol)))
        errors.append(abs(value/(1/3 + 1/ratio**2)-1))
    record_property("relative_errors_n4_n8_n16", errors)
    assert errors[-1] < .0011
    assert errors[0]/errors[1] > 3.8
    assert errors[1]/errors[2] > 3.8


def test_exactly_six_rigid_modes_and_infinitesimal_rotation():
    domain, V, _, op, _ = setup(4)
    A = assemble_matrix(fem.form(op.expression)); A.assemble()
    dense = A.convert("dense"); matrix = dense.getDenseArray().copy()
    eigen = np.linalg.eigvalsh(matrix)
    assert np.sum(np.abs(eigen) < 1e-10) == 6
    assert eigen[6] > 1e-3
    state = fem.Function(V)
    omega = np.array([.2, -.3, .4])
    state.interpolate(lambda x: np.vstack((np.cross(omega, x.T).T + .7,
                                            np.broadcast_to(omega[:, None], x.shape))))
    assert np.linalg.norm(matrix @ state.x.array) < 1e-11
    dense.destroy(); A.destroy()


@pytest.mark.parametrize("channel", range(6))
def test_constant_generalized_strain_patch(channel):
    stiffness = np.array([100., 20., 30., 7., 2., 3.])
    domain, V, _, op, frame = setup(7, rotated=True, graded=True, rigidities=stiffness)
    strain = np.zeros(6); strain[channel] = .03
    a, b, c, d, e, f = strain
    state = fem.Function(V)

    def exact_nodal_values(x):
        s = frame[0] @ x
        displacement = np.array([a*s, b*s + .5*f*s**2, c*s - .5*e*s**2])
        rotation = np.array([d*s, e*s, f*s])
        return np.vstack((frame.T @ displacement, frame.T @ rotation))

    state.interpolate(exact_nodal_values)
    energy = .5 * fem.assemble_scalar(fem.form(
        ufl.action(ufl.action(op.expression, state), state)))
    assert energy == pytest.approx(.5*np.dot(stiffness, strain**2), rel=1e-11)


def test_rejects_invalid_section_frame_and_interpolation():
    domain, V, v, _, _ = setup()
    u = ufl.TrialFunction(V)
    for frame, rigidity in [(np.diag([1, 1, -1]), np.ones(6)),
                            (np.eye(3), [1, 1, 1, 0, 1, 1]),
                            (np.eye(3), [1, 1, 1, np.nan, 1, 1])]:
        with pytest.raises(ValueError):
            operators.timoshenko_beam_operator(u, v, frame=frame, rigidities=rigidity)
    W = fem.functionspace(domain, ("Lagrange", 2, (6,)))
    with pytest.raises(ValueError, match="P1/P1"):
        operators.timoshenko_beam_operator(ufl.TrialFunction(W), ufl.TestFunction(W),
                                           frame=np.eye(3), rigidities=np.ones(6))
    with pytest.raises(ValueError, match="parallel"):
        operators.timoshenko_beam_operator(u, v, frame=[[0,1,0],[0,0,1],[1,0,0]],
                                           rigidities=np.ones(6))
    W = fem.functionspace(domain, ("DG", 1, (6,)))
    with pytest.raises(ValueError, match="P1/P1"):
        operators.timoshenko_beam_operator(ufl.TrialFunction(W), ufl.TestFunction(W),
                                           frame=np.eye(3), rigidities=np.ones(6))


@pytest.mark.parametrize("reverse", [False, True])
def test_graded_mesh_bending_and_standard_step(reverse):
    from agentfem import problems
    domain, V, v, op, _ = setup(32, graded=True, reversed_cells=reverse)
    root = fem.locate_dofs_geometrical(V, lambda x: x[0] < 1e-12)
    bc = fem.dirichletbc(np.zeros(6, dtype=PETSc.ScalarType), root, V)
    domain.topology.create_connectivity(0, 1)
    tip = dmesh.locate_entities_boundary(domain, 0, lambda x: x[0] > .999)
    tags = dmesh.meshtags(domain, 0, tip, np.ones(len(tip), dtype=np.int32))
    load = v[1] * ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    state = fem.Function(V)
    step = problems.linear_static(op, operators.from_ufl(load, name="tip_force"),
                                  solution=state, bcs=[bc])
    result = step.solve_result()
    tip_displacement = fem.assemble_scalar(fem.form(ufl.action(load, state)))
    assert abs(tip_displacement/(1/9 + 1/20)-1) < .0005
    reaction = step.reaction_field().x.array.reshape(-1, 6).sum(axis=0)
    np.testing.assert_allclose(reaction, [0, -1, 0, 0, 0, -1], atol=1e-10)
    assert result is not None


@pytest.mark.parametrize("channel", range(6))
def test_distributed_standard_step(channel):
    from agentfem import problems, solvers
    comm = MPI.COMM_WORLD
    if comm.size == 1:
        pytest.skip("Run with 2 or 4 MPI ranks")
    domain, V, v, op, frame = setup(16, rotated=True, graded=True, comm=comm)
    root = fem.locate_dofs_geometrical(V, lambda x: np.linalg.norm(x, axis=0) < 1e-12)
    bc = fem.dirichletbc(np.zeros(6, dtype=PETSc.ScalarType), root, V)
    domain.topology.create_connectivity(0, 1)
    tip = dmesh.locate_entities_boundary(domain, 0, lambda x: np.linalg.norm(x, axis=0) > .999)
    tags = dmesh.meshtags(domain, 0, tip, np.ones(len(tip), dtype=np.int32))
    applied = np.zeros(6)
    applied[(3 if channel >= 3 else 0):(6 if channel >= 3 else 3)] = frame[channel % 3]
    L = sum(applied[i]*v[i] for i in range(6))*ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    state = fem.Function(V)
    step = problems.linear_static(op, operators.from_ufl(L, name="tip"), solution=state,
        bcs=[bc], solver_options=solvers.LinearSolverOptions(ksp_type="gmres", pc_type="jacobi",
                                                            rtol=1e-11, atol=1e-13, max_it=10000))
    step.solve()
    value = comm.allreduce(fem.assemble_scalar(fem.form(ufl.action(L, state))), op=MPI.SUM)
    refs = [1/100, 1/9+1/20, 1/6+1/30, 1/7, 1/2, 1/3]
    assert abs(value/refs[channel]-1) < .002
    reaction = step.reaction_field()
    owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    total = comm.allreduce(reaction.x.array[:owned].reshape(-1, 6).sum(axis=0), op=MPI.SUM)
    expected = -applied.copy()
    expected[3:] -= np.cross(frame[0], applied[:3])
    np.testing.assert_allclose(total, expected, atol=1e-8)
