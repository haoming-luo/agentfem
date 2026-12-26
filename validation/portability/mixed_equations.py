# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Manufactured mixed systems. Same equations for PETSc and native serial."""
from math import pi

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import constraints, fields, mesh, operators, problems, results, solvers


def square(n):
    return mesh.rectangle((0., 0.), (1., 1.), (n, n), cell_type="triangle")


def walls(x):
    return np.any(np.isclose(x[:2], 0.) | np.isclose(x[:2], 1.), axis=0)


def system(pair, a, load, bcs, solver=None):
    return problems.linear_system(operators.from_ufl(a, name="K"),
                                  operators.from_ufl(load, name="F"), unknown=pair, constraints=bcs,
                                  solver_options=solver)


def coupled(n, *, coupling=1.):
    """Vector diffusion coupled to a scalar through gradient and divergence."""
    domain = square(n)
    pair = fields.mixed_unknown(domain, degrees={"A": 2, "b": 1}, vectors=("A",))
    u, p = ufl.split(pair.trial)
    v, q = ufl.split(pair.test)
    x, y = ufl.SpatialCoordinate(domain)
    wave = ufl.sin(pi*x)*ufl.sin(pi*y)
    vector = ufl.as_vector((wave, -wave))
    gx = pi*ufl.cos(pi*x)*ufl.sin(pi*y)
    gy = pi*ufl.sin(pi*x)*ufl.cos(pi*y)
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 10})
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(ufl.grad(p), ufl.grad(q)) + p*q
         + fem.Constant(domain, coupling)*(ufl.dot(ufl.grad(p), v) + ufl.div(u)*q))*dx
    load = (ufl.dot(2*pi**2*vector + ufl.as_vector((gx, gy)), v)
            + ((1+2*pi**2)*wave + gx-gy)*q)*dx
    bcs = [constraints.fixed(pair.value.sub(i), on=walls) for i in (0, 1)]
    return system(pair, a, load, bcs), (vector, wave), dx


def stokes(n, *, gauge=0., sign=1.):
    """No slip, divergence-free vortex; pressure at the centre fixes the constant."""
    domain = square(n)
    vp = fields.velocity_pressure(domain)
    u, p = vp.trial
    v, q = vp.test
    x, y = ufl.SpatialCoordinate(domain)
    sx, sy = ufl.sin(2*pi*x), ufl.sin(2*pi*y)
    cx, cy = ufl.cos(2*pi*x), ufl.cos(2*pi*y)
    exact = (ufl.as_vector(((1-cx)*sy/2, -(1-cy)*sx/2)), x*x-y*y + fem.Constant(domain, gauge))
    force = ufl.as_vector((2*pi**2*(1-2*cx)*sy + 2*x, -2*pi**2*(1-2*cy)*sx - 2*y))
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 10})
    a = (operators.viscous_flow_operator(u, v, 1.).expression
         + fem.Constant(domain, sign)*operators.pressure_coupling_operator(p, v).expression
         + operators.incompressibility_operator(u, q).expression)
    bcs = [constraints.fixed(vp.velocity, on=walls),
           constraints.pin(vp.pressure, at=(.5, .5), value=gauge)]
    return system(vp, a, ufl.inner(force, v)*dx, bcs, solvers.direct_solver(package="mumps")), exact, dx


def fourth(n, *, boundary=0.):
    """Navier data u=0, w=-Δu=0; changing w is a different boundary problem."""
    domain = square(n)
    pair = fields.mixed_scalar_unknown(domain, degrees={"u": 1, "w": 1})
    u, w = ufl.split(pair.trial)
    v, z = ufl.split(pair.test)
    x, y = ufl.SpatialCoordinate(domain)
    wave = ufl.sin(pi*x)*ufl.sin(pi*y)
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 10})
    a = (operators.split_laplacian_operator(u, v).expression - w*v*ufl.dx
         + operators.split_laplacian_operator(w, z).expression)
    bcs = [constraints.component_dirichlet(pair, i, walls, value=b) for i, b in enumerate((0., boundary))]
    return system(pair, a, 4*pi**4*wave*z*dx, bcs), (wave, 2*pi**2*wave), dx


def observables(values, exact, *, flow):
    errors = tuple(field-reference for field, reference in zip(values, exact, strict=True))
    if flow:
        divergence = ufl.div(values[0])
        return (*errors, divergence), (divergence,)
    return errors, ()


def ordered(field, n):
    """Match every P1/P2 node of this triangular grid, including edge midpoints."""
    space = field.function_space
    if space.mesh.comm.size != 1:
        raise ValueError("Cross-target nodal export requires a single rank.")
    m = n * space.ufl_element().degree
    xy = space.tabulate_dof_coordinates()[:, :2]
    return field.x.array.reshape(len(xy), -1)[square_order(xy, m)].ravel()


def square_order(xy, m):
    """Validate and match every lattice node by coordinates, never by value."""
    order = np.lexsort(np.rint(xy*m).T)
    grid = np.arange(m+1)/m
    expected = np.column_stack((np.tile(grid, m+1), np.repeat(grid, m+1)))
    np.testing.assert_allclose(xy[order], expected, atol=1e-13, rtol=0)
    return order


def measure(factory, n, *, snapshots=None, nodal=None, **options):
    problem, exact, dx = factory(n, **options)
    result = problem.solve_result()
    result.verify().require()
    values = tuple(result.field(name) for name in problem.unknown.component_names)
    if nodal is not None:
        nodal.extend(ordered(v, n) for v in values)
        path = factory.__name__ + ".xdmf"
        artifact = results.write_result_fields(result, path)
        assert not artifact.warp_compatible and artifact.warp_field is None
        frame = results.read_visualization_frame(path)
        assert set(frame.point_data) == set(result.fields)
        # The primary field defines the visualization grid. Compare its
        # actual values, including P2 midpoints, without reshaping scalars.
        order = np.lexsort(np.rint(frame.points[:, :2]*2*n).T)
        stored = frame.point_data[problem.unknown.component_names[0]][order]
        if values[0].ufl_shape:
            stored = stored[:, :2]
        np.testing.assert_allclose(stored.ravel(), ordered(values[0], n), atol=1e-12, rtol=0)
    if factory is stokes:
        # Include the continuity equation removed by the pressure pin.
        residual = problem.reaction_field().sub(1).collapse()
        peak = np.max(abs(residual.x.array), initial=0.)
        assert residual.function_space.mesh.comm.allreduce(float(peak), op=MPI.MAX) < 1e-11
    if snapshots is not None:
        snapshots.extend(v.x.array.copy() for v in values)
    norms, totals = observables(values, exact, flow=factory is stokes)
    return [results.l2_norm(e, measure=dx) for e in norms] + [
        results.integral(e, measure=dx) for e in totals]


def verify(*, nodal=None):
    """Demand convergence of each field, not just the coupled matrix solve."""
    data = {}
    limits = {coupled: ([1.9, 1.9], [1.2e-4, .0015]),
              stokes: ([2.8, 1.9, 1.8], [6e-5, .00015, .01]),
              fourth: ([1.9, 1.9], [.003, .03])}
    for factory, (minimum, maximum) in limits.items():
        rows = np.array([measure(factory, n, nodal=nodal if n == 32 else None) for n in (8, 16, 32)])
        if factory is stokes:
            assert np.all(abs(rows[:, -1]) < 1e-11), rows
        errors = rows[:, :len(minimum)]
        orders = np.log2(errors[:-1]/errors[1:])
        print(factory.__name__, "errors", errors, "orders", orders, flush=True)
        assert np.all(orders > minimum) and np.all(errors[-1] < maximum), rows
        data[factory.__name__] = rows.tolist()

    # Reuse the centre dof; a gauge change must affect pressure only.
    base, shifted = [], []
    measure(stokes, 8, snapshots=base)
    data["shift"] = measure(stokes, 8, gauge=3., snapshots=shifted)
    for a, b, offset in zip(base, shifted, (0., 3.), strict=True):
        np.testing.assert_allclose(b-a, offset, rtol=0., atol=1e-10)

    # Same mesh and sources; wrong equations can still converge.
    data["decoupled"] = measure(coupled, 32, coupling=0.)
    data["wrong_sign"] = measure(stokes, 32, sign=-1.)
    data["wrong_trace"] = measure(fourth, 32, boundary=1.)
    assert all(np.any(np.array(data[key][:2]) > limits[factory][1][:2])
               for key, factory in (("decoupled", coupled), ("wrong_sign", stokes),
                                    ("wrong_trace", fourth)))
    assert data["wrong_sign"][0] < limits[stokes][1][0] and data["wrong_sign"][1] > .8
    return data
