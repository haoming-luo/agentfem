"""Objectivity and exact zero-angle linearization, before global admission."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from scipy.spatial.transform import Rotation

from agentfem.operators._finite_shell import elastic_shell_energy
from agentfem.operators._linear_shell import linear_shell_operator
from test_linear_shell_foundation import roof


def energy(state):
    return elastic_shell_energy(state, young=100., poisson=.3, thickness=.1)


def test_section_bridge_includes_geometric_tangent():
    from agentfem.operators._finite_shell import rotation_matrix, section_internal_forms
    _, W, test, _ = roof(2, flat=True, distorted=True)
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([.01*x[0], .02*x[1], .03*x[0]*x[1]]))
    state.sub(1).interpolate(lambda x: np.array([.2*x[1], -.3*x[0], .1*x[0]]))
    u, theta = ufl.split(state)
    director = rotation_matrix(theta)*ufl.as_vector((0., 0., 1.))
    F = ufl.Identity(3)+ufl.grad(u)
    gradient = ufl.as_vector([F[i, j] for i in range(3) for j in range(2)]
        + [ufl.grad(director)[i, j] for i in range(3) for j in range(2)])
    zero = ufl.as_vector((1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.))
    C = ufl.as_matrix(np.diag(np.arange(1., 13.)))
    resultant = C*(gradient-zero)
    measure = ufl.Measure("dx", domain=W.mesh, metadata={"quadrature_degree": 4})
    residual, tangent = section_internal_forms(state, gradient, resultant, C, measure)
    potential = .5*ufl.inner(gradient-zero, C*(gradient-zero))*measure
    exact_residual = ufl.derivative(potential, state, test)
    exact_tangent = ufl.derivative(exact_residual, state, ufl.TrialFunction(W))
    r = assemble_vector(fem.form(residual-exact_residual))
    assert r.norm() < 1e-12
    r.destroy()
    A = assemble_matrix(fem.form(tangent)); A.assemble()
    B = assemble_matrix(fem.form(exact_tangent)); B.assemble()
    A.axpy(-1., B)
    assert A.norm()/B.norm() < 1e-12
    A.destroy(); B.destroy()


@pytest.mark.parametrize("angle", [0., 1e-9, .8, 1.7, 3.])
def test_arbitrary_rigid_rotation_zero_energy_and_force(angle):
    _, W, v, _ = roof(2, distorted=True)
    q = fem.Function(W)
    axis = np.array([1., 2., -2.])/3
    vector = angle*axis
    Q = Rotation.from_rotvec(vector).as_matrix()
    q.sub(0).interpolate(lambda x: (Q-np.eye(3))@x + np.array([.1, .2, -.3])[:, None])
    q.sub(1).interpolate(lambda x: np.broadcast_to(vector[:, None], x.shape))
    form = energy(q)
    value = fem.assemble_scalar(fem.form(form))
    residual = assemble_vector(fem.form(ufl.derivative(form, q, v)))
    assert abs(value) < 1e-20
    assert residual.norm() < 1e-10
    residual.destroy()


def test_zero_angle_hessian_matches_linear_shell():
    _, W, v, _ = roof(2, distorted=True)
    q = fem.Function(W)
    du = ufl.TrialFunction(W)
    tangent = ufl.derivative(ufl.derivative(energy(q), q, v), q, du)
    linear = linear_shell_operator(du, v, young=100., poisson=.3, thickness=.1)
    A = assemble_matrix(fem.form(tangent)); A.assemble()
    B = assemble_matrix(fem.form(linear.expression)); B.assemble()
    A.axpy(-1., B)
    assert A.norm()/B.norm() < 1e-12
    A.destroy(); B.destroy()


def test_nonzero_rotation_tangent_directional_difference():
    _, W, v, _ = roof(2, flat=True, distorted=True)
    q = fem.Function(W)
    q.sub(0).interpolate(lambda x: np.array([.01*x[0], -.02*x[1], .1*x[0]*x[1]]))
    q.sub(1).interpolate(lambda x: np.array([.12*x[1], -.1*x[0], .03*x[0]]))
    base = q.x.array.copy()
    direction = fem.Function(W)
    direction.x.array[:] = np.random.default_rng(44).normal(size=q.x.array.size)
    form = ufl.derivative(energy(q), q, v)
    tangent = ufl.derivative(form, q, ufl.TrialFunction(W))
    A = assemble_matrix(fem.form(tangent)); A.assemble()
    expected = direction.x.petsc_vec.duplicate()
    A.mult(direction.x.petsc_vec, expected)
    samples = []
    for sign in (-1., 1.):
        q.x.array[:] = base+sign*1e-7*direction.x.array
        r = assemble_vector(fem.form(form))
        samples.append(r.array.copy()); r.destroy()
    numerical = (samples[1]-samples[0])/2e-7
    assert np.linalg.norm(numerical-expected.array)/np.linalg.norm(expected.array) < 1e-7
    expected.destroy(); A.destroy()


def test_deformed_state_energy_is_objective():
    _, W, _, _ = roof(3, flat=True, distorted=True)
    state = fem.Function(W)
    F = np.array([[1.02, .01, .015], [0., .98, 0.], [.005, 0., 1.]])
    R = Rotation.from_rotvec([.08, -.06, .03]).as_matrix()
    values = []
    for vector in ([0., 0., 0.], [1., -1.2, .8]):
        Q = Rotation.from_rotvec(vector).as_matrix()
        rotation = Rotation.from_matrix(Q@R).as_rotvec()
        state.sub(0).interpolate(lambda x, Q=Q: (Q@F-np.eye(3))@x + .1)
        state.sub(1).interpolate(lambda x, rotation=rotation: np.broadcast_to(rotation[:, None], x.shape))
        values.append(fem.assemble_scalar(fem.form(energy(state))))
    assert values[0] > 0.
    assert values[1] == pytest.approx(values[0], rel=1e-12)


@pytest.mark.parametrize("thickness", [.1, .01])
def test_cylindrical_finite_bending_energy_refinement(thickness, record_property):
    # Isometric unit square bent through 90 degrees: exact membrane/shear
    # strains vanish, and only k11=-k contributes to the reference energy.
    # This is a prescribed-field discriminator, not an equilibrium solve.
    k, E, nu = np.pi/2, 100., .3
    expected = E*thickness**3*k*k/(24*(1-nu**2))
    values = []
    for count in (8, 16, 32):
        _, W, _, _ = roof(count, flat=True, distorted=True)
        state = fem.Function(W)
        state.sub(0).interpolate(lambda x: np.array([
            np.sin(k*x[0])/k-x[0], np.zeros_like(x[0]),
            (1-np.cos(k*x[0]))/k]))
        state.sub(1).interpolate(lambda x: np.array([
            np.zeros_like(x[0]), -k*x[0], np.zeros_like(x[0])]))
        form = elastic_shell_energy(state, young=E, poisson=nu, thickness=thickness)
        values.append(fem.assemble_scalar(fem.form(form)))
    errors = np.abs(np.asarray(values)/expected-1)
    record_property("cylindrical_bending_energy", values)
    record_property("exact_energy", expected)
    assert errors[-1] < .02
    assert errors[-1] < errors[0]/5


def test_global_finite_rotation_patch_uses_existing_newton():
    from dolfinx import mesh
    from agentfem import problems, solvers
    domain, W, test, _ = roof(4, flat=True, distorted=True)
    state, imposed = fem.Function(W), fem.Function(W)
    facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
    bc = fem.dirichletbc(imposed, fem.locate_dofs_topological(W, 1, facets))
    residual = ufl.derivative(energy(state), state, test)
    problem = problems.nonlinear(residual, state, bcs=[bc],
        solver_options=solvers.NonlinearSolverOptions(rtol=1e-10, atol=1e-11))
    for angle in np.linspace(.1, 1.2, 12):
        vector = np.array([0., -angle, 0.])
        Q = Rotation.from_rotvec(vector).as_matrix()
        F = Q@np.diag([1.01, 1.005, 1.])
        imposed.sub(0).interpolate(lambda x, F=F: (F-np.eye(3))@x)
        imposed.sub(1).interpolate(lambda x, vector=vector: np.broadcast_to(vector[:, None], x.shape))
        problem.solve()
        assert problem.last_solve_info.converged
        np.testing.assert_allclose(state.x.array, imposed.x.array, atol=1e-7)


def test_finite_rotation_patch_checkpoint_continuation(tmp_path):
    from dolfinx import mesh
    from pathlib import Path
    from mpi4py import MPI
    from agentfem import constraints, problems, solvers, steps
    from agentfem.input_effects import TimeInputUpdate

    def build():
        domain, W, test, _ = roof(4, flat=True, distorted=True, comm=MPI.COMM_WORLD)
        state, imposed = fem.Function(W), fem.Function(W)
        facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
        bc = fem.dirichletbc(imposed, fem.locate_dofs_topological(W, 1, facets))
        factor = fem.Constant(domain, 0.)

        def update(f):
            vector = np.array([0., -1.2*f, 0.])
            Q = Rotation.from_rotvec(vector).as_matrix()
            F = Q@np.diag([1+.01*f, 1+.005*f, 1.])
            imposed.sub(0).interpolate(lambda x: (F-np.eye(3))@x)
            imposed.sub(1).interpolate(lambda x: np.broadcast_to(vector[:, None], x.shape))

        problem = problems.incremental_nonlinear(
            ufl.derivative(energy(state), state, test), state, factor=factor,
            value_path=constraints.PrescribedValuePath(fields=((imposed, imposed.x.array.copy()),)),
            update_load=TimeInputUpdate(update, effects="state", identity={
                "path": "rotation_y_and_biaxial_stretch", "angle": 1.2,
                "stretch_increments": [.01, .005]}),
            bcs=[bc], incrementation=steps.fixed(12), progress=False,
            solver_options=solvers.NonlinearSolverOptions(rtol=1e-10, atol=1e-11,
                                                        factor_solver_type="mumps"),
            checkpoint_identity={"candidate": "elastic_shell_total_rotation_patch", "E": 100.,
                                 "nu": .3, "thickness": .1, "angle": 1.2})
        return problem, state

    continuous, expected = build()
    continuous.solve(until=.5)
    path = Path(MPI.COMM_WORLD.bcast(str(tmp_path/"shell") if MPI.COMM_WORLD.rank == 0 else None))
    saved = continuous.save_checkpoint(path)
    continuous.solve()
    restarted, observed = build()
    restarted.load_checkpoint(saved)
    restarted.solve()
    np.testing.assert_allclose(observed.x.array, expected.x.array, rtol=1e-10, atol=1e-11)
    assert [item.load_factor for item in restarted.accepted_increments] == pytest.approx(
        [item.load_factor for item in continuous.accepted_increments])


def test_finite_bending_strip_end_moment(record_property):
    from dolfinx import mesh
    from agentfem import constraints, problems, solvers, steps
    # Cylindrical bending: constrain transverse variation, not axial extension
    # or the deflection. A dead end moment is conjugate to the sole y rotation.
    k, E, t = 1., 100., .02
    target = np.array([np.sin(k)/k-1, (1-np.cos(k))/k, -k])
    observations = []
    for count in (8, 16):
        domain, W, test, _ = roof(count, flat=True)
        state = fem.Function(W)
        zero = fem.Function(W)
        left = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0.))
        right = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 1.))
        dofs = list(fem.locate_dofs_topological(W, 1, left))
        for part, component in ((0, 1), (1, 0), (1, 2)):
            _, mapping = W.sub(part).sub(component).collapse()
            dofs.extend(np.asarray(mapping).reshape(-1))
        bc = fem.dirichletbc(zero, np.unique(dofs).astype(np.int32))
        tags = mesh.meshtags(domain, 1, np.sort(right), np.ones(len(right), np.int32))
        ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)
        load = fem.Constant(domain, 0.)
        potential = elastic_shell_energy(state, young=E, poisson=0., thickness=t)
        residual = ufl.derivative(potential, state, test) + load*(E*t**3*k/12)*ufl.split(test)[1][1]*ds(1)
        problem = problems.incremental_nonlinear(residual, state, bcs=[bc], factor=load,
            value_path=constraints.PrescribedValuePath(), progress=False,
            incrementation=steps.automatic(initial=.01, minimum=.0001, maximum=.05),
            solver_options=solvers.NonlinearSolverOptions(rtol=1e-10, atol=1e-12, max_it=50,
                                                        line_search_type="basic",
                                                        error_if_not_converged=False))
        problem.solve()
        u, theta = ufl.split(state)
        tip = np.array([fem.assemble_scalar(fem.form(item*ds(1)))
                        for item in (u[0], u[2], theta[1])])
        observations.append(tip)
    errors = [np.linalg.norm(value-target)/np.linalg.norm(target) for value in observations]
    record_property("tip_displacement_and_rotation", [x.tolist() for x in observations])
    record_property("inextensible_circular_arc_reference", target.tolist())
    assert errors[-1] < .02
    assert errors[-1] < errors[0]
