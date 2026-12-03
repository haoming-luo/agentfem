"""Independent shell gates, not calibration of a forming simulation."""

import numpy as np
import pytest
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh as dm
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from mpi4py import MPI

from agentfem import mesh
from agentfem.operators._linear_shell import linear_shell_operator


def roof(n, *, drill=1., distorted=False, flat=False, rotated=False, pinched=False,
         comm=MPI.COMM_SELF):
    a, b = np.meshgrid(np.linspace(0, 1, n+1), np.linspace(0, 1, n+1), indexing="ij")
    if distorted:
        a = a + .1*np.sin(np.pi*a)*np.sin(2*np.pi*b)
    radius = 300 if pinched else 25
    angle = np.deg2rad(90 if pinched else 40)*b.ravel()
    xyz = np.column_stack((radius*a.ravel(), radius*np.sin(angle), radius*np.cos(angle)))
    if flat:
        xyz = np.column_stack((a.ravel(), b.ravel(), np.zeros(a.size)))
    if rotated:
        frame = np.array([[1, 2, 2], [-2, 2, -1], [-2, -1, 2]])/3
        xyz = xyz @ frame.T
    cells = []
    for i in range(n):
        for j in range(n):
            p = i*(n+1)+j
            cells.extend(((p, p+n+1, p+1), (p+1, p+n+1, p+n+2)))
    cells = np.asarray(cells)
    if comm.rank != 0:
        cells, xyz = np.empty((0, 3), dtype=np.int64), np.empty((0, 3))
    domain = mesh.from_arrays(cells=cells, coordinates=xyz,
        coordinate_element=ufl.Mesh(element("Lagrange", "triangle", 1, shape=(3,))),
        comm=comm)
    W = fem.functionspace(domain, mixed_element([
        element("P", "triangle", 2, shape=(3,)), element("CR", "triangle", 1, shape=(3,))]))
    u, v = ufl.TrialFunction(W), ufl.TestFunction(W)
    op = linear_shell_operator(u, v, young=3e6 if pinched else 4.32e8,
                               poisson=.3 if pinched else 0., thickness=3. if pinched else .25,
                               drilling_scale=drill)
    return domain, W, v, op


def solve_roof(n, *, distorted=False, drill=1.):
    domain, W, v, op = roof(n, distorted=distorted, drill=drill)
    dofs = []
    # Reflection planes constrain polar displacement normal to the plane
    # and axial rotation tangent to it. End diaphragm leaves axial u free.
    for selector, components in (
        (lambda x: np.isclose(x[0], 0), ((0, 0), (1, 1), (1, 2))),
        (lambda x: np.isclose(x[1], 0), ((0, 1), (1, 0), (1, 2))),
        (lambda x: np.isclose(x[0], 25), ((0, 1), (0, 2))),
    ):
        facets = dm.locate_entities_boundary(domain, 1, selector)
        for field, axis in components:
            dofs.extend(fem.locate_dofs_topological(W.sub(field).sub(axis), 1, facets))
    bc = fem.dirichletbc(fem.Function(W), np.unique(dofs).astype(np.int32))
    L = -90*ufl.split(v)[0][2]*ufl.dx
    problem = LinearProblem(op.expression, L, bcs=[bc], petsc_options_prefix="roof_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    state = problem.solve()
    assert problem.solver.getConvergedReason() > 0
    u = state.sub(0).collapse()
    xyz = u.function_space.tabulate_dof_coordinates()
    peak = np.flatnonzero(np.isclose(xyz[:, 0], 0)
                         & np.isclose(xyz[:, 1], 25*np.sin(np.deg2rad(40))))
    assert len(peak) == 1
    energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    work = fem.assemble_scalar(fem.form(ufl.action(L, state)))
    assert energy2 == pytest.approx(work, rel=1e-7)
    return float(u.x.array.reshape(-1, 3)[peak[0], 2])


@pytest.mark.parametrize("distorted", [False, True])
def test_scordelis_lo_roof(distorted, record_property):
    values = [solve_roof(n, distorted=distorted) for n in (8, 16, 32)]
    record_property("deflections_n8_n16_n32", values)
    # COMSOL refined value -0.302; historical -0.3086 is also retained, not
    # substituted into the acceptance test after observing a candidate result.
    record_property("legacy_reference_relative_error", abs(values[-1]/-.3086-1))
    assert abs(values[-1]/-.302-1) < .02, values
    assert abs(values[-1]-values[-2]) < .005*.302, values


def test_roof_drilling_sensitivity(record_property):
    values = [solve_roof(32, drill=factor) for factor in (.1, 1., 10.)]
    record_property("drilling_01_1_10_deflections", values)
    assert np.ptp(values)/abs(values[1]) < .02, values


def test_curved_surface_has_only_six_rigid_modes(record_property):
    _, _, _, op = roof(2, distorted=True)
    matrix = assemble_matrix(fem.form(op.expression))
    matrix.assemble()
    dense = matrix.convert("dense")
    values = np.linalg.eigvalsh(dense.getDenseArray())
    values /= np.max(np.abs(values))
    record_property("first_eigenvalues_normalized", values[:10].tolist())
    assert np.max(np.abs(values[:6])) < 1e-12
    assert values[6] > 1e-10
    dense.destroy()
    matrix.destroy()


def test_curved_surface_rigid_motion():
    domain, W, _, op = roof(3)
    state = fem.Function(W)
    omega = np.array([.2, -.3, .4])
    state.sub(0).interpolate(lambda x: np.cross(omega, x.T).T + np.array([1, 2, 3])[:, None])
    state.sub(1).interpolate(lambda x: np.broadcast_to(omega[:, None], x.shape))
    energy = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    # Normalize by E*t*area and the squared rotation, not dimensional joules.
    area = fem.assemble_scalar(fem.form(1*ufl.dx(domain=domain)))
    assert abs(energy)/(4.32e8*.25*area*np.dot(omega, omega)) < 1e-20


def test_shell_scope_and_parameter_admission():
    domain, W, v, _ = roof(2)
    trial = ufl.TrialFunction(W)
    for parameters in ({"young": 0}, {"thickness": -1}, {"poisson": .5},
                       {"shear_correction": np.nan}, {"drilling_scale": 0}):
        options = dict(young=100., poisson=.3, thickness=.1)
        options.update(parameters)
        with pytest.raises(ValueError, match="positive finite"):
            linear_shell_operator(trial, v, **options)
    wrong = fem.functionspace(domain, mixed_element([
        element("P", "triangle", 1, shape=(3,)), element("CR", "triangle", 1, shape=(3,))]))
    with pytest.raises(ValueError, match="P2"):
        linear_shell_operator(ufl.TrialFunction(wrong), ufl.TestFunction(wrong),
                              young=100., poisson=.3, thickness=.1)
    planar = dm.create_unit_square(MPI.COMM_SELF, 2, 2)
    V = fem.functionspace(planar, ("P", 1))
    with pytest.raises(ValueError, match="embedded in 3D"):
        linear_shell_operator(ufl.TrialFunction(V), ufl.TestFunction(V),
                              young=100., poisson=.3, thickness=.1)


@pytest.mark.parametrize("thickness", [.01, .001, .0001])
@pytest.mark.parametrize("rotated", [False, True])
def test_embedded_shell_flat_thin_limit(thickness, rotated, record_property):
    frame = np.array([[1, 2, 2], [-2, 2, -1], [-2, -1, 2]])/3 if rotated else np.eye(3)
    values = []
    for n in (8, 16, 32):
        domain, W, v, _ = roof(n, flat=True, rotated=rotated, distorted=True)
        op = linear_shell_operator(ufl.TrialFunction(W), v, young=1., poisson=.3,
                                   thickness=thickness)
        boundary = dm.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
        bc = fem.dirichletbc(fem.Function(W), fem.locate_dofs_topological(W, 1, boundary))
        normal = ufl.as_vector(frame[:, 2])
        D = thickness**3/(12*(1-.3**2))
        L = D*ufl.dot(ufl.split(v)[0], normal)*ufl.dx
        problem = LinearProblem(op.expression, L, bcs=[bc], petsc_options_prefix="flat_shell_",
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        state = problem.solve().sub(0).collapse()
        xy = state.function_space.tabulate_dof_coordinates() @ frame
        centre = np.flatnonzero(np.linalg.norm(xy[:, :2]-.5, axis=1) < 1e-10)
        assert len(centre) == 1
        values.append(float(state.x.array.reshape(-1, 3)[centre[0]] @ frame[:, 2]))
    record_property("centre_deflections", values)
    assert abs(values[-1]/.001265319087-1) < .02
    if thickness <= .001:
        assert abs(values[-1]-.001265319087) < abs(values[0]-.001265319087)/5


def test_flat_membrane_patch():
    domain, W, v, _ = roof(3, flat=True, distorted=True)
    E, nu, thickness = 100., .3, .2
    op = linear_shell_operator(ufl.TrialFunction(W), v, young=E, poisson=nu,
                               thickness=thickness)
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([.02*x[0]+.003*x[1],
                                               .003*x[0]-.01*x[1], 0*x[0]]))
    energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    expected = E*thickness/(1-nu**2)*((1-nu)*(.02**2+.01**2+2*.003**2)+nu*.01**2)
    assert energy2 == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize("distorted", [False, True])
def test_pinched_cylinder(distorted, record_property):
    from agentfem import solvers

    values = []
    for n in (8, 16, 32, 64):
        domain, W, _, op = roof(n, pinched=True, distorted=distorted)
        dofs = []
        for selector, components in (
            (lambda x: np.isclose(x[0], 0), ((0, 0), (1, 1), (1, 2))),
            (lambda x: np.isclose(x[1], 0), ((0, 1), (1, 0), (1, 2))),
            (lambda x: np.isclose(x[2], 0), ((0, 2), (1, 0), (1, 1))),
            (lambda x: np.isclose(x[0], 300), ((0, 1), (0, 2))),
        ):
            facets = dm.locate_entities_boundary(domain, 1, selector)
            for field, axis in components:
                dofs.extend(fem.locate_dofs_topological(W.sub(field).sub(axis), 1, facets))
        bc = fem.dirichletbc(fem.Function(W), np.unique(dofs).astype(np.int32))
        zspace, zmap = W.sub(0).sub(2).collapse()
        xyz = zspace.tabulate_dof_coordinates()
        peak = np.flatnonzero(np.isclose(xyz[:, 0], 0) & np.isclose(xyz[:, 1], 0))
        assert len(peak) == 1
        load_dof = int(np.asarray(zmap).reshape(-1)[peak[0]])
        state = fem.Function(W)
        force = state.x.petsc_vec.duplicate()
        force.set(0.)
        # E=3e6, nu=.3, R=300, full length=600, t=3, opposing full
        # point forces=1. The eighth-symmetry model carries one quarter load.
        force.setValue(load_dof, -.25)
        force.assemble()
        matrix = assemble_matrix(fem.form(op.expression), bcs=[bc])
        matrix.assemble()
        solver = solvers.create_ksp(domain.comm, solvers.LinearSolverOptions())
        solver.setOperators(matrix)
        solver.solve(force, state.x.petsc_vec)
        state.x.scatter_forward()
        assert solver.getConvergedReason() > 0
        values.append(float(state.x.array[load_dof]))
        energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
        assert energy2 == pytest.approx(-.25*values[-1], rel=1e-7)
        solver.destroy()
        matrix.destroy()
        force.destroy()
    record_property("pinched_deflections_n8_n16_n32_n64", values)
    reference = -1.8248e-5
    errors = np.abs(np.asarray(values)/reference-1)
    assert errors[-1] < .05, values
    assert errors[-1] < errors[0]/2, values
    assert abs(values[-1]-values[-2])/abs(reference) < .05, values
