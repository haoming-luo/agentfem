# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent warped-facet gates. No fitting to shell reference solutions."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI

from agentfem.operators._linear_shell import _mitc4_plus_operator, _strains
from test_linear_shell_foundation import mitc4_operator, roof


def saddle(n, *, skew=False, comm=MPI.COMM_SELF):
    domain, W, v, _ = roof(n, flat=True, operator=mitc4_operator, comm=comm)
    x, y, z = domain.geometry.x.T
    x -= .5
    y -= .5
    if skew:
        x += .32*x*y
        y += .21*x*y
    z[:] = x*y
    op = _mitc4_plus_operator(ufl.TrialFunction(W), v, young=1., poisson=.3, thickness=.02)
    return domain, W, op


def norm2(expr, domain):
    return fem.assemble_scalar(fem.form(ufl.inner(expr, expr)*ufl.dx(
        domain=domain, metadata={"quadrature_degree": 4})))


def sampled_strain(X, U, r, s):
    """Direct five-point construction in [-1,1]^2, Ko et al. (2017) (17,24–26)."""
    def derivatives(a, b):
        return .25*np.array([[b-1, a-1], [1-b, -1-a], [-1-b, 1-a], [1+b, 1+a]])

    def strain(a, b):
        D = derivatives(a, b)
        M = (X.T @ D).T @ (U.T @ D)
        return .5*(M+M.T)

    A, B = (strain(0, side)[0, 0] for side in (1, -1))
    C, D = (strain(side, 0)[1, 1] for side in (1, -1))
    E = strain(0, 0)[0, 1]
    twist = X.T @ np.array([1., -1., -1., 1.])/4
    a, b = np.linalg.pinv(X.T @ derivatives(0, 0)) @ twist
    p, q = (A+B)/2, (C+D)/2
    h, k = (A-B)/2, (C-D)/2
    z = (a*a*p+b*b*q+2*a*b*E-a*h-b*k)/(a*a+b*b-1)
    off = E + .5*(h*r+k*s) + z*r*s
    local = np.array([[p+h*s+z*(s*s-1), off], [off, q+k*r+z*(r*r-1)]])
    inverse = np.linalg.pinv(X.T @ derivatives(r, s))
    return inverse.T @ local @ inverse


@pytest.mark.parametrize("flat", [False, True])
def test_membrane_against_five_samples(flat):
    domain, W, _ = saddle(1, skew=True)
    if flat:
        domain.geometry.x[:, 2] = 0.
    state = fem.Function(W)

    def values(x):
        return np.array([x[0]*x[1]+.4*x[0], x[1]**2-.3*x[0], x[2]-.5*x[0]*x[1]])

    state.sub(0).interpolate(values)
    X = domain.geometry.x[domain.geometry.dofmaps[0][0]]
    U = values(X.T).T
    P = np.array([[.1, .23], [.5, .5], [.79, .16], [.87, .94]])
    tied = _strains(state, domain, warped=True)[0]
    computed = fem.Expression(tied, P).eval(domain, np.array([0], dtype=np.int32))
    expected = [sampled_strain(X, U, r, s) for r, s in 2*P-1]
    np.testing.assert_allclose(computed.reshape(-1, 3, 3), expected, atol=1e-12, rtol=1e-12)
    if flat:
        raw = _strains(state, domain)[0]
        assert norm2(tied-raw, domain) < 1.e-22


def test_saddle_isometry(record_property):
    # X=(x,y,xy). The exact derivatives of U are omega cross X_,i.
    # Both the midsurface strain and transverse shear therefore vanish.
    # Exact covariant bending is diag(-2, 2) * sqrt(1+x²+y²).
    points, weights = np.polynomial.legendre.leggauss(12)
    exact = 0.
    for x, wx in zip(points/2, weights/2):
        for y, wy in zip(points/2, weights/2):
            area = np.sqrt(1+x*x+y*y)
            inv = np.linalg.pinv([[1., 0.], [0., 1.], [y, x]])
            curvature = inv.T @ np.diag([-2*area, 2*area]) @ inv
            exact += wx*wy*area*np.sum(curvature**2)
    errors = []
    for n in (2, 4, 8):
        domain, W, _ = saddle(n)
        state = fem.Function(W)
        state.sub(0).interpolate(lambda x: np.array([
            x[1]**3/3-x[1]*x[0]**2, x[0]*x[1]**2-x[0]**3/3, x[0]**2-x[1]**2]))
        state.sub(1).interpolate(lambda x: np.array([
            -2*x[1], -2*x[0], -x[0]**2-x[1]**2]))
        normal = ufl.CellNormal(domain)
        P = ufl.Identity(3) - ufl.outer(normal, normal)
        raw = ufl.sym(P*ufl.grad(ufl.split(state)[0])*P)
        e, b, g, d = _strains(state, domain, warped=True)
        values = [norm2(a, domain) for a in (raw, e, b, g, d)]
        record_property(f"raw_tied_bending_shear_drill_{n}", values)
        # The rulings align with the element edges. This exact mode has no
        # mixed vertical difference, so it is a negative control for tying.
        assert values[0] < 1.e-22
        assert values[1] < 1.e-22
        errors.append(abs(values[2]/exact-1))
    assert errors[-1] < .003
    assert all(b < .3*a for a, b in zip(errors, errors[1:]))
    assert values[3] < 2.e-6


@pytest.mark.parametrize("skew", [False, True])
def test_warped_rigid_motion_and_rank(skew):
    domain, W, op = saddle(2, skew=skew)
    omega = np.array([.25, -.4, .13])
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.cross(omega, x.T).T + np.array([2., 3., -1.])[:, None])
    state.sub(1).interpolate(lambda x: np.broadcast_to(omega[:, None], x.shape))
    for strain in _strains(state, domain, warped=True):
        assert norm2(strain, domain) < 1.e-22
    matrix = assemble_matrix(fem.form(op.expression))
    matrix.assemble()
    dense = matrix.convert("dense")
    try:
        spectrum = np.linalg.eigvalsh(dense.getDenseArray())
        spectrum /= spectrum[-1]
        assert max(abs(spectrum[:6])) < 1.e-12
        assert spectrum[6] > 1.e-10
    finally:
        dense.destroy()
        matrix.destroy()


@pytest.mark.parametrize("reverse", [False, True])
def test_signed_bending_surfaces(reverse):
    from types import SimpleNamespace
    from agentfem.results._thin_structure import field_unit, section_fields

    domain, W, v, _ = roof(3, flat=True, distorted=True, operator=mitc4_operator)
    if reverse:
        domain.geometry.x[:, 1] *= -1
    op = _mitc4_plus_operator(ufl.TrialFunction(W), v, young=1200., poisson=0., thickness=.2)
    assert op.metadata["interpolation"] == "MITC4_Q1_Q1"
    state = fem.Function(W)
    state.sub(0).interpolate(lambda x: np.array([.001*x[0], 0*x[0], -.01*x[0]**2]))
    state.sub(1).interpolate(lambda x: np.array([0*x[0], .02*x[0], 0*x[0]]))
    step = SimpleNamespace(system=SimpleNamespace(stiffness=op),
                           result_units={"primary": "mm", "external_force_resultant": "N"})
    layers = section_fields(step, state, ("S_SP1", "S_SP2", "S_SP3"))
    for field, z in zip(layers, (-.1, 0., .1)):
        assert field_unit(step, field.name) == "(N)/(mm)^2"
        # The same physical +Z face changes section point when the normal flips.
        expected = np.zeros((9, 9))
        expected[:, 0] = 1200*(.001+.02*(-z if reverse else z))
        np.testing.assert_allclose(field.x.array.reshape(-1, 9), expected, atol=1.e-11)


def test_import_rejects_one_reversed_cell():
    from basix.ufl import element, mixed_element
    from agentfem import mesh

    comm = MPI.COMM_WORLD
    xyz = np.array([(i, j, 0.) for i in range(5) for j in range(2)])
    cells = np.array([[0, 2, 1, 3], [2, 4, 3, 5], [4, 5, 6, 7], [6, 8, 7, 9]])
    Q = element("P", "quadrilateral", 1, shape=(3,))
    domain = mesh.from_arrays(cells=cells if not comm.rank else cells[:0],
        coordinates=xyz if not comm.rank else xyz[:0], coordinate_element=ufl.Mesh(Q), comm=comm)
    W = fem.functionspace(domain, mixed_element([Q, Q]))
    with pytest.raises(ValueError, match="winding"):
        _mitc4_plus_operator(ufl.TrialFunction(W), ufl.TestFunction(W),
                             young=1., poisson=.3, thickness=.2)


def solve_warped(domain, path):
    from basix.ufl import element, mixed_element
    from dolfinx import mesh
    from agentfem import fields, models, operators, solvers, studies

    Q = element("P", "quadrilateral", 1, shape=(3,))
    W = fem.functionspace(domain, mixed_element([Q, Q]))
    study = studies.static_solid(dimension=3, assumption="shell")
    model = models.create(study=study, mesh=domain, name="Warped panel")
    target = model.field(fields.UnknownField(
        "generalized", W, fem.Function(W), ufl.TrialFunction(W), ufl.TestFunction(W)))
    op = _mitc4_plus_operator(target.trial, target.test, young=1.e6, poisson=.3, thickness=.02)
    assert op.metadata["interpolation"] == "MITC4_PLUS_Q1_Q1"
    facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.ones(x.shape[1], bool))
    clamp = fem.dirichletbc(fem.Function(W), fem.locate_dofs_topological(W, 1, facets))
    load = operators.from_ufl(ufl.split(target.test)[0][2]*ufl.dx, name="pressure_axis_z")
    step = model.step(target=target, K=op, F=load, constraints=[clamp], output=path,
                      solver_options=solvers.LinearSolverOptions(factor_solver_type="mumps"))
    result = step.solve_result(strict_output=True,
        field_variables=("SF", "SM", "SQ", "S_SP1", "S_SP2", "S_SP3"))
    for i, z in enumerate((-.01, 0., .01), start=1):
        metadata = result.fields[f"S_SP{i}"].processing
        assert metadata["section_point"] == i
        assert metadata["reference_offset"] == pytest.approx(z)
        assert metadata["measure"] == "in_plane_stress"
    assert abs(result.quantities["energy_balance_error"].value) < 1.e-8
    return result


def test_warped_import_and_recovery(tmp_path):
    pytest.importorskip("pyvista")
    from pathlib import Path
    from agentfem import mesh, results

    comm = MPI.COMM_WORLD
    base = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    domain, _, _ = saddle(4, comm=comm)
    mesh.write_xdmf_mesh(base/"input.xdmf", domain)
    imported = mesh.read_xdmf_mesh(base/"input.xdmf", comm=comm).domain
    path = base/"results.xdmf"
    solve_warped(imported, path)
    comm.barrier()
    error = None
    if comm.rank == 0:
        try:
            serial, _, _ = saddle(4)
            solve_warped(serial, base/"serial.xdmf")
            def read(file):
                grid = results.read_visualization_frame(file)
                if hasattr(grid, "combine"):
                    grid = grid.combine()
                assert grid.n_cells == 16
                out = {}
                for names, arrays, points in (
                        (("U", "UR"), grid.point_data, grid.points),
                        (("SF", "SM", "SQ", "S_SP1", "S_SP2", "S_SP3"),
                         grid.cell_data, grid.cell_centers().points)):
                    order = np.lexsort(np.round(points, 10).T)
                    for name in names:
                        data = arrays[name][order]
                        assert np.isfinite(data).all() and np.max(abs(data)) > 0
                        out[name] = data
                lo, mid, hi = (out[f"S_SP{i}"] for i in (1, 2, 3))
                np.testing.assert_allclose(.02*(lo+4*mid+hi)/6, out["SF"], atol=1.e-11)
                np.testing.assert_allclose(.02**2*(hi-lo)/12, out["SM"], atol=1.e-11)
                return out
            observed, expected = read(path), read(base/"serial.xdmf")
            for name in expected:
                np.testing.assert_allclose(observed[name], expected[name], rtol=1e-8, atol=1e-11)
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error is not None:
        pytest.fail(error)
