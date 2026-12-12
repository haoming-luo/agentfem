"""Flat-plate discriminator; independent thin-limit and patch checks."""

import numpy as np
import pytest
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from mpi4py import MPI

from agentfem import operators


def setup(n, thickness, distorted=False):
    domain = mesh.create_unit_square(MPI.COMM_SELF, n, n, cell_type=mesh.CellType.triangle)
    if distorted:
        x = domain.geometry.x
        # Boundary fixed; smooth non-affine grid distortion, affine cells.
        x[:, 0] += .12*np.sin(np.pi*x[:, 0])*np.sin(2*np.pi*x[:, 1])
    W = fem.functionspace(domain, mixed_element([
        element("Lagrange", "triangle", 2), element("CR", "triangle", 1, shape=(2,))]))
    D = thickness**3/(12*(1-.3**2))
    S = 5/6 * thickness/(2*(1+.3))
    u, v = ufl.TrialFunction(W), ufl.TestFunction(W)
    op = operators.reissner_mindlin_plate_operator(u, v, bending_rigidity=D,
                                                  shear_rigidity=S, poisson=.3)
    return domain, W, v, op, D


@pytest.mark.parametrize("thickness", [.01, .001, .0001])
@pytest.mark.parametrize("distorted", [False, True])
def test_clamped_square_thin_limit(thickness, distorted, record_property):
    errors = []
    for n in (8, 16, 32):
        domain, W, v, op, D = setup(n, thickness, distorted)
        boundary = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
        zero = fem.Function(W)
        dofs = fem.locate_dofs_topological(W, 1, boundary)
        bc = fem.dirichletbc(zero, dofs)
        L = D*v[0]*ufl.dx
        p = LinearProblem(op.expression, L, bcs=[bc], petsc_options_prefix="plate_test_",
                          petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        state = p.solve()
        displacement = state.sub(0).collapse()
        coords = displacement.function_space.tabulate_dof_coordinates()
        centre = np.flatnonzero(np.linalg.norm(coords[:, :2]-.5, axis=1) < 1e-10)
        assert len(centre) == 1
        peak = float(displacement.x.array[centre[0]])
        # Kirchhoff clamped unit-square uniform-load limit, q/D=1.
        errors.append(abs(peak/0.001265319087-1))
        assert p.solver.getConvergedReason() > 0
        energy = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
        work = fem.assemble_scalar(fem.form(ufl.action(L, state)))
        assert energy == pytest.approx(work, rel=1e-7)
    record_property("errors_n8_n16_n32", errors)
    assert errors[-1] < .02
    # Finite transverse shear leaves a genuine thickness-dependent offset;
    # only the asymptotically thin cases test convergence to Kirchhoff.
    if thickness <= .001:
        assert errors[-1] < errors[0]/5


def test_rigid_motion_and_constant_curvature():
    domain, W, _, op, D = setup(3, .1, distorted=True)
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: .7 + .2*x[0] - .3*x[1])
    state.sub(1).interpolate(lambda x: np.broadcast_to(np.array([.2, -.3])[:, None], (2, x.shape[1])))
    def energy():
        return .5*fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    assert abs(energy()) < 1e-15
    # A quadratic deflection is exactly compatible with linear section slopes.
    state.sub(0).interpolate(lambda x: .5*(2*x[0]**2 + 3*x[1]**2) + .4*x[0]*x[1])
    state.sub(1).interpolate(lambda x: np.array([2*x[0]+.4*x[1], 3*x[1]+.4*x[0]]))
    expected = .5*D*((1-.3)*(2**2+3**2+2*.4**2)+.3*5**2)
    assert energy() == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize("thickness", [.2, .05, .001])
def test_simply_supported_sinusoidal_exact_mindlin(thickness, record_property):
    errors = []
    for n in (8, 16, 32):
        domain, W, v, op, D = setup(n, thickness)
        exterior = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
        horizontal = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[1], 0) | np.isclose(x[1], 1))
        vertical = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 1))
        # Hard simply supported: w=0, tangential section slope=0; normal
        # bending moment is natural zero. This is not the clamped condition.
        dofs = np.unique(np.concatenate([
            fem.locate_dofs_topological(W.sub(0), 1, exterior),
            fem.locate_dofs_topological(W.sub(1).sub(0), 1, horizontal),
            fem.locate_dofs_topological(W.sub(1).sub(1), 1, vertical)]))
        bc = fem.dirichletbc(fem.Function(W), dofs)
        x = ufl.SpatialCoordinate(domain)
        L = D*ufl.sin(np.pi*x[0])*ufl.sin(np.pi*x[1])*v[0]*ufl.dx(metadata={"quadrature_degree": 6})
        p = LinearProblem(op.expression, L, bcs=[bc], petsc_options_prefix="plate_sine_",
                          petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        state = p.solve()
        displacement = state.sub(0).collapse()
        xy = displacement.function_space.tabulate_dof_coordinates()
        centre = np.flatnonzero(np.linalg.norm(xy[:, :2]-.5, axis=1) < 1e-10)
        reference = 1/(4*np.pi**4) + D/op.metadata["shear_rigidity"]/(2*np.pi**2)
        value = float(displacement.x.array[centre[0]])
        errors.append(abs(value/reference-1))
    record_property("errors_n8_n16_n32", errors)
    assert errors[-1] < .005
    assert errors[-1] < errors[0]/8


def test_only_three_rigid_modes():
    _, _, _, op, _ = setup(3, .1, distorted=True)
    A = assemble_matrix(fem.form(op.expression)); A.assemble()
    dense = A.convert("dense")
    values = np.linalg.eigvalsh(dense.getDenseArray())
    assert np.sum(np.abs(values) < 1e-12) == 3
    assert values[3] > 1e-7
    dense.destroy(); A.destroy()


def test_invalid_parameters_and_space():
    domain, W, v, _, _ = setup(2, .1)
    u = ufl.TrialFunction(W)
    for D, S, nu in [(0, 1, .3), (1, -1, .3), (1, 1, .5), (1, 1, np.nan)]:
        with pytest.raises(ValueError):
            operators.reissner_mindlin_plate_operator(u, v, bending_rigidity=D,
                                                      shear_rigidity=S, poisson=nu)
    continuous = fem.functionspace(domain, mixed_element([
        element("Lagrange", "triangle", 2), element("Lagrange", "triangle", 1, shape=(2,))]))
    with pytest.raises(ValueError, match="CR1"):
        operators.reissner_mindlin_plate_operator(ufl.TrialFunction(continuous),
            ufl.TestFunction(continuous), bending_rigidity=1, shear_rigidity=1, poisson=.3)
