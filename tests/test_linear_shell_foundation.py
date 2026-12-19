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
from agentfem.operators._linear_shell import _mitc4_operator as mitc4_operator


shell_operators = pytest.mark.parametrize("operator", [linear_shell_operator, mitc4_operator],
                                          ids=["triangle", "mitc4"])


def roof(n, *, drill=1., distorted=False, flat=False, rotated=False, pinched=False,
         comm=MPI.COMM_SELF, operator=linear_shell_operator):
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
    quad = operator is mitc4_operator
    cell = "quadrilateral" if quad else "triangle"
    cells = []
    for i in range(n):
        for j in range(n):
            p = i*(n+1)+j
            if quad:
                cells.append((p, p+n+1, p+1, p+n+2))
            else:
                cells.extend(((p, p+n+1, p+1), (p+1, p+n+1, p+n+2)))
    cells = np.asarray(cells)
    if comm.rank != 0:
        cells, xyz = np.empty((0, cells.shape[1]), dtype=np.int64), np.empty((0, 3))
    domain = mesh.from_arrays(cells=cells, coordinates=xyz,
        coordinate_element=ufl.Mesh(element("Lagrange", cell, 1, shape=(3,))),
        comm=comm)
    W = fem.functionspace(domain, mixed_element([
        element("P", cell, 1 if quad else 2, shape=(3,)),
        element("P" if quad else "CR", cell, 1, shape=(3,))]))
    u, v = ufl.TrialFunction(W), ufl.TestFunction(W)
    op = operator(u, v, young=3e6 if pinched else 4.32e8,
                               poisson=.3 if pinched else 0., thickness=3. if pinched else .25,
                               drilling_scale=drill)
    return domain, W, v, op


def solve_roof(n, *, distorted=False, drill=1., operator=linear_shell_operator):
    domain, W, v, op = roof(n, distorted=distorted, drill=drill, operator=operator)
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
@shell_operators
def test_scordelis_lo_roof(distorted, record_property, operator):
    sizes = (8, 16, 32, 64) if operator is mitc4_operator else (8, 16, 32)
    values = [solve_roof(n, distorted=distorted, operator=operator) for n in sizes]
    record_property("deflections_" + "_".join(f"n{n}" for n in sizes), values)
    # COMSOL refined value -0.302; historical -0.3086 is also retained, not
    # substituted into the acceptance test after observing a candidate result.
    record_property("legacy_reference_relative_error", abs(values[-1]/-.3086-1))
    assert abs(values[-1]/-.302-1) < .02, values
    assert abs(values[-1]-values[-2]) < .005*.302, values


@shell_operators
def test_roof_drilling_sensitivity(record_property, operator):
    values = [solve_roof(32, drill=factor, operator=operator) for factor in (.1, 1., 10.)]
    record_property("drilling_01_1_10_deflections", values)
    assert np.ptp(values)/abs(values[1]) < .02, values


@shell_operators
def test_curved_surface_has_only_six_rigid_modes(record_property, operator):
    _, _, _, op = roof(2, distorted=True, operator=operator)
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


@shell_operators
def test_curved_surface_rigid_motion(operator):
    domain, W, _, op = roof(3, operator=operator)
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
@shell_operators
def test_embedded_shell_flat_thin_limit(thickness, rotated, record_property, operator):
    frame = np.array([[1, 2, 2], [-2, 2, -1], [-2, -1, 2]])/3 if rotated else np.eye(3)
    values = []
    for n in (8, 16, 32):
        domain, W, v, _ = roof(n, flat=True, rotated=rotated, distorted=True, operator=operator)
        op = operator(ufl.TrialFunction(W), v, young=1., poisson=.3,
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


@shell_operators
def test_flat_membrane_patch(operator):
    domain, W, v, _ = roof(3, flat=True, distorted=True, operator=operator)
    E, nu, thickness = 100., .3, .2
    op = operator(ufl.TrialFunction(W), v, young=E, poisson=nu,
                               thickness=thickness)
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([.02*x[0]+.003*x[1],
                                               .003*x[0]-.01*x[1], 0*x[0]]))
    energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    expected = E*thickness/(1-nu**2)*((1-nu)*(.02**2+.01**2+2*.003**2)+nu*.01**2)
    assert energy2 == pytest.approx(expected, rel=1e-11)


def test_mitc4_constant_bending_and_resultants():
    from types import SimpleNamespace
    from agentfem.results._thin_structure import section_fields

    _, W, _, op = roof(4, flat=True, distorted=True, operator=mitc4_operator)
    state = fem.Function(W)
    # w = -x.K.x/2, theta x normal = K.x. Along any straight edge the
    # midpoint slope equals the difference quotient of this quadratic.
    K = np.array([[.02, .007, 0.], [.007, -.01, 0.], [0., 0., 0.]])
    state.sub(0).interpolate(lambda x: np.array([0*x[0], 0*x[0], -.5*np.sum(x*(K@x), axis=0)]))
    state.sub(1).interpolate(lambda x: np.array([-(K@x)[1], (K@x)[0], 0*x[0]]))
    D = 4.32e8*.25**3/12  # nu = 0
    energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    assert energy2 == pytest.approx(D*np.sum(K*K), rel=1e-11)
    step = SimpleNamespace(system=SimpleNamespace(stiffness=op))
    fields = {f.name: f.x.array for f in section_fields(step, state)}
    np.testing.assert_allclose(fields["SM"].reshape(-1, 9), np.tile(D*K.ravel(), (16, 1)), atol=1e-8)
    np.testing.assert_allclose(fields["SQ"], 0., atol=1e-8)
    np.testing.assert_allclose(fields["SF"], 0., atol=1e-8)


def test_mitc4_shear_against_edge_values_on_skew_quad():
    # Independent edge differences and midpoint rotations, not derivatives
    # of the production interpolation. Neither pair of sides is parallel.
    domain, W, v, _ = roof(1, flat=True, operator=mitc4_operator)
    xy = np.array([[0., 0.], [1., .1], [.15, .83], [1.32, 1.08]])
    domain.geometry.x[domain.geometry.dofmaps[0][0], :2] = xy
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([0*x[0], 0*x[1], x[0]*x[1]]))
    state.sub(1).interpolate(lambda x: np.array([x[0]**2, x[1]**2, 0*x[0]]))
    director = np.column_stack((xy[:, 1]**2, -xy[:, 0]**2))
    w = xy[:, 0]*xy[:, 1]

    def edge(a, b):
        return w[b]-w[a] + .5*(director[a]+director[b]) @ (xy[b]-xy[a])

    expected = 0.
    points = .5 + np.array([-1., 1.])/np.sqrt(12.)
    for s in points:
        for t in points:
            J = xy.T @ np.array([[t-1, s-1], [1-t, -s], [-t, 1-s], [t, s]])
            gamma = np.linalg.solve(J.T, [(1-t)*edge(0, 1)+t*edge(2, 3),
                                          (1-s)*edge(0, 2)+s*edge(1, 3)])
            expected += .25*np.linalg.det(J)*(gamma @ gamma)

    def energy2(k):
        op = mitc4_operator(ufl.TrialFunction(W), v, young=2., poisson=0.,
                            thickness=1., shear_correction=k)
        return fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))

    # Differencing two positive shear factors isolates shear, G*t = 1.
    assert energy2(2.) - energy2(1.) == pytest.approx(expected, rel=1e-11)


def test_mitc4_does_not_relax_triangle_or_nonlinear_admission():
    from agentfem.constitutive import FiniteStrainJ2Logarithmic
    from types import SimpleNamespace
    from agentfem.operators._finite_shell import elastic_shell_energy
    from agentfem.operators._plastic_shell import PlasticShellAssembly

    domain, W, v, _ = roof(2, flat=True, operator=mitc4_operator)
    state = fem.Function(W)
    with pytest.raises(ValueError, match="triangular"):
        elastic_shell_energy(state, young=1., poisson=.3, thickness=.1)
    # The plastic Q1 path now admits history materials, never a bare elastic record.
    with pytest.raises(ValueError, match="state_schema"):
        PlasticShellAssembly(state, SimpleNamespace(young=1., poisson=.3), thickness=.1)
    material = FiniteStrainJ2Logarithmic(young=1000., poisson=.3, yield_stress=10., hardening_modulus=100.)
    assert PlasticShellAssembly(state, material, thickness=.1).section.material is material
    with pytest.raises(ValueError, match="2x2 integration"):
        PlasticShellAssembly(state, material, thickness=.1, degree=1)
    op = linear_shell_operator(ufl.TrialFunction(W), v, young=1., poisson=.3, thickness=.1)
    assert op.metadata["interpolation"] == "MITC4_Q1_Q1"
    wrong = fem.functionspace(domain, mixed_element([
        element("P", "quadrilateral", 1, shape=(3,)),
        element("DG", "quadrilateral", 1, shape=(3,))]))
    with pytest.raises(ValueError, match="continuous vector Q1"):
        mitc4_operator(ufl.TrialFunction(wrong), ufl.TestFunction(wrong),
                       young=1., poisson=.3, thickness=.1)


@pytest.mark.parametrize("defect", ["warped", "folded", "collapsed"])
def test_mitc4_invalid_facets(defect):
    domain, W, v, _ = roof(1, flat=True, operator=mitc4_operator)
    points = domain.geometry.x
    tip = points[domain.geometry.dofmaps[0][0, 3]]
    if defect == "warped":
        tip[2] = .01
    elif defect == "folded":
        tip[:] = (.2, .2, 0.)
    else:
        tip[:] = points[domain.geometry.dofmaps[0][0, 0]]
    with pytest.raises(ValueError, match="planar, convex"):
        mitc4_operator(ufl.TrialFunction(W), v, young=1., poisson=.3, thickness=.1)


@pytest.mark.parametrize("distorted", [False, True])
@shell_operators
def test_pinched_cylinder(distorted, record_property, operator):
    from agentfem import solvers

    values = []
    for n in (8, 16, 32, 64):
        domain, W, _, op = roof(n, pinched=True, distorted=distorted, operator=operator)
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
