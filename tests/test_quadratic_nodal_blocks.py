# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent moments, flux balance and connectivity of edge-quadratic cells."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import mesh, operators, problems

pytestmark = pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial block solve")
block = operators.scalar_nodal_block
solve = problems.solve_nodal_blocks
SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]
CUBE = [(x, y, z) for z in (0, 1) for x, y in SQUARE]


@pytest.mark.parametrize("kind,vertices,volume,mean_x,mean_x2", [
    ("triangle6", SQUARE[:3], 1/2, 2/3, 1/2),
    ("quad8", SQUARE, 1, 1/2, 1/3),
    ("tetra10", [CUBE[i] for i in (0, 1, 3, 4)], 1/6, 1/4, 1/10),
    ("wedge15", [CUBE[i] for i in (0, 1, 3, 4, 5, 7)], 1/2, 1/3, 1/6),
    ("pyramid13", CUBE[:5], 1/3, 3/8, 1/5),
    ("hexahedron20", CUBE, 1, 1/2, 1/3),
])
def test_independent_moments_and_quadratic_gradient(kind, vertices, volume, mean_x, mean_x2):
    points, cells = mesh.quadratic_nodes(vertices, {kind: [np.arange(len(vertices))]})
    x = points[:, 0]
    op = block(kind, cells[kind], coordinates=points, conductivity=1, source=1)
    f, K = op.assemble_vector(), op.assemble_matrix()
    actual = [f.sum(), f@x, f@x**2, x@K@x, (x**2)@K@(x**2)]
    np.testing.assert_allclose(actual, volume*np.array([1, mean_x, mean_x2, 1, 4*mean_x2]),
                               rtol=2e-13, atol=0.)
    u, _, error = solve([block(kind, cells[kind], coordinates=points, reaction=2, source=2*x**2)],
                        coordinates=points, prescribed={})
    np.testing.assert_allclose(u, x**2, atol=2e-13, rtol=0)
    assert error < 1e-13


def test_mixed_volume_patch_load_from_exterior_faces(monkeypatch):
    import dolfinx

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(dolfinx.jit, "ffcx_jit", lambda *a, **kw: pytest.fail("runtime JIT"))
    # Attach a prism, pyramid and tetrahedron to a cube. The common
    # triangular and quadrilateral faces must transfer flux without a tie.
    X = np.array(CUBE+[(.5, .5, 2.), (.5, -.5, 2.), (2, 0, 0), (2, 0, 1)])
    volumes = {"hexahedron20": [tuple(range(8))], "pyramid13": [(4, 5, 6, 7, 8)],
               "tetra10": [(4, 5, 8, 9)], "wedge15": [(1, 10, 2, 5, 11, 6)]}
    faces = {
        "quad8": [(0, 3, 2, 1), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3),
                  (1, 10, 11, 5), (10, 2, 6, 11)],
        "triangle6": [(5, 6, 8), (6, 7, 8), (7, 4, 8),
                      (4, 5, 9), (5, 8, 9), (8, 4, 9), (1, 2, 10), (5, 11, 6)],
    }
    p, ids = mesh.quadratic_nodes(X, volumes | faces)
    grad = np.array([1., -2., 3.])
    ops = [block(t, ids[t], coordinates=p, conductivity=1.) for t in volumes]
    for t, rows in faces.items():
        for i, (a, b, c, *_) in enumerate(rows):
            normal = np.cross(X[b]-X[a], X[c]-X[a])
            flux = normal@grad / np.linalg.norm(normal)
            ops.append(block(t, ids[t][[i]], coordinates=p, source=flux))
    u, r, err = solve(ops, coordinates=p, prescribed={0: 2.})
    np.testing.assert_allclose(u, 2.+p@grad, atol=5e-13, rtol=0)
    assert abs(r[0]) < 1e-13 and err < 1e-13


@pytest.mark.parametrize("count", [1, 2])
def test_split_and_mixed_trace_policies_are_explicit(count):
    p, ids = mesh.quadratic_nodes(CUBE+[(.5, .5, 2.)], {
        "hexahedron20": [tuple(range(8))], "tetra10": [(4, 5, 6, 8), (4, 6, 7, 8)][:count]})
    parts = [block(t, rows, coordinates=p, conductivity=1) for t, rows in ids.items()]
    kws = dict(coordinates=p, prescribed={0: 1.})
    with pytest.raises(ValueError, match="AFM-BLOCK-TRACE"):
        solve(parts, **kws)
    with pytest.raises(ValueError, match="shared_nodes"):
        solve(parts, **kws, interface="vertices_only")
    with pytest.raises(ValueError, match="mix"):
        solve([*parts, (None, None, None)], **kws)
    np.testing.assert_allclose(solve(parts, **kws, interface="shared_nodes")[0], 1., atol=1e-13)


def test_no_proximity_merge_or_ambiguous_edge():
    p, ids = mesh.quadratic_nodes(SQUARE*2, {"quad8": [(0,1,2,3), (4,5,6,7)]})
    assert len(p) == 16
    terms = [block("quad8", ids["quad8"], coordinates=p, conductivity=1.)]
    with pytest.raises(ValueError, match="Each diffusion component"):
        solve(terms, coordinates=p, prescribed={0: 10.})
    u = solve(terms, coordinates=p, prescribed={0: 10., 4: 20.})[0]
    np.testing.assert_allclose(u[ids["quad8"]], np.repeat([[10.], [20.]], 8, axis=1))
    with pytest.raises(ValueError, match="coordinate table"):
        solve(terms, coordinates=p[::-1], prescribed={})
    p, ids = mesh.quadratic_nodes(SQUARE, {"triangle6": [(0, 1, 2), (0, 2, 3)]})
    p = np.vstack([p, p[ids["triangle6"][1, 3]]])
    ids["triangle6"][1, 3] = len(p)-1
    bad = block("triangle6", ids["triangle6"], coordinates=p, conductivity=1.)
    with pytest.raises(ValueError, match="midpoint ID"):
        solve([bad], coordinates=p, prescribed={0: 0.}, interface="shared_nodes")


@pytest.mark.parametrize("vertices", [
    [(0, 0), (1, 0), (.49, .49), (0, 1)],
    [(0, 0, 0), (1, 1, 0), (1, 0, 0), (0, 1, 0)],
])
def test_gauss_points_alone_can_miss_a_folded_face(vertices):
    p, ids = mesh.quadratic_nodes(vertices, {"quad8": [(0, 1, 2, 3)]})
    with pytest.raises(ValueError, match="Jacobian|normals"):
        block("quad8", ids["quad8"], coordinates=p, source=1.)


def test_reject_bad_geometry_or_loading():
    p, ids = mesh.quadratic_nodes(SQUARE, {"quad8": [(0,1,2,3)]})
    q = ids["quad8"]
    for kw in ({"source": np.nan}, {"source": np.ones(4)}, {"conductivity": -1.},
               {"source": 1., "quadrature_degree": 1}, {"reaction": 1.j}, {}):
        with pytest.raises(ValueError):
            block("quad8", q, coordinates=p, **kw)
    with pytest.raises(ValueError, match="Jacobian"):
        block("quad8", q, coordinates=p[:, ::-1], conductivity=1.)
    p[-1] += .01
    with pytest.raises(ValueError, match="midpoint"):
        block("quad8", q, coordinates=p, conductivity=1.)


def test_brick_interpolation_consistent_mass_and_axial_energy():
    import dolfinx
    import ufl
    from dolfinx import fem
    from agentfem import elements, fields

    if not dolfinx.has_petsc:
        pytest.skip("independent UFL reference on the JIT backend")
    grid = mesh.cuboid((0., 0., 0.), (2., 1., 1.), (2, 1, 1), comm=MPI.COMM_SELF)
    u = fields.displacement(grid, element=elements.hex20_displacement_element())
    assert len(u.space.tabulate_dof_coordinates()) == 32
    u.value.interpolate(lambda x: np.array([x[0]**2, 0*x[1], 0*x[2]]))
    dx = ufl.dx(degree=4)
    mass = fem.assemble_scalar(fem.form(ufl.inner(u.value, u.value)*dx))
    grad = ufl.sym(ufl.grad(u.value))
    energy = fem.assemble_scalar(fem.form(ufl.inner(grad, grad)*dx))
    np.testing.assert_allclose([mass, energy], [32/5, 32/3], atol=0., rtol=1.e-13)
