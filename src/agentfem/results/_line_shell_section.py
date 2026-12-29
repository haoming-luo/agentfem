# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-sided end recovery for straight two-node Kirchhoff line shells."""
from dataclasses import dataclass

import numpy as np

from ..operators.line_shell import _hermite, _section


@dataclass(frozen=True)
class LineShellSection:
    """Stress pairs in longitudinal and circumferential order (second zero on strips).

    Stress is the cell-local linear L2 projection at the selected end. Direct
    stress uses the exact endpoint kinematics. Neither includes contributions
    from adjacent cells. End equilibrium recovers the longitudinal component.
    """
    layer: float
    normal: tuple[float, float]
    displacement: tuple[float, float]
    curvature: float
    gauss_fractions: tuple[float, ...]
    gauss_stresses: tuple[tuple[float, float], ...]
    stress: tuple[float, float]
    direct_stress: tuple[float, float]
    axial_force: float | None = None
    bending_moment: float | None = None
    equilibrated_stress: float | None = None
    surface_stress: tuple[float, float] | None = None


def _incident(space, at, toward, tol):
    """Local cell and the two node blocks, oriented from the requested end."""
    coords = space.tabulate_dof_coordinates()[:, :2]
    count = space.mesh.topology.index_map(1).size_local
    pairs = space.dofmap.list[:count]
    cells, ends = np.nonzero(np.linalg.norm(coords[pairs]-at, axis=-1) <= tol)
    direction = toward-at
    direction /= np.linalg.norm(direction)
    found = []
    for cell, end in zip(cells, ends):
        i, j = pairs[cell, [end, 1-end]]
        edge = coords[j]-coords[i]
        along = edge @ direction
        if along > tol and np.linalg.norm(edge-along*direction) <= tol:
            found.append((cell, i, j, coords[[i, j]]))
    return found


def _end_work(K, F, solution, selected):
    """Internal minus distributed nodal actions from the selected cell only."""
    import ufl
    from dolfinx import fem
    from .quantities import _owned_loads

    space = solution.function_space
    domain = space.mesh
    mask = fem.Function(fem.functionspace(domain, ("DG", 0)))
    if selected:
        cell, i, _, _ = selected[0]
        mask.x.array[mask.function_space.dofmap.cell_dofs(cell)[0]] = 1.
    mask.x.scatter_forward()
    residual = ufl.action(K.expression, solution) - F.expression
    restricted = ufl.Form([term.reconstruct(integrand=mask*term.integrand())
                           for term in residual.integrals()])
    nodal = _owned_loads(restricted, space).reshape(-1, 3)
    # The incident cell and its selected vertex can have different owners.
    ids = space.dofmap.index_map
    local = int(ids.local_to_global(np.array([i], dtype=np.int32))[0]) if selected else -1
    index = max(domain.comm.allgather(local))
    lo, hi = ids.local_range
    return domain.comm.allreduce(nodal[index-lo] if lo <= index < hi else np.zeros(3))


def line_shell_section(stiffness, field, *, at, toward, layer, load=None, tolerance=None):
    """Sample a single incident segment without smoothing across a junction.

    Select the vertex *at* and a point *toward* on the desired outgoing ray.
    For unit tangent (a,b) from at toward that point, the positive normal is
    (b,-a). Layer is the signed fraction of half-thickness, from -1 to +1.
    Numbering does not determine the chosen side. On a shell of revolution,
    give coordinates in (radius, height); the vertex must be off the axis.

    surface_stress uses the physical midsurface measure (radius weighted for
    revolution). For layer_radius=True end forces and moments are returned
    but the classical linear stress reconstruction is not applicable.

    Supply the matching line_shell_load to also recover end force and moment
    per unit width by virtual work. No point loads are subtracted. Collective
    on the field communicator. Use the original primitive stiffness, not a sum.
    """
    from .. import fields
    from ..provenance import collective_call
    from .quantities import _require_collective_points

    solution = fields.unwrap(field)
    space = solution.function_space
    domain = space.mesh
    comm = domain.comm

    def validate():
        for op, kind in ((stiffness, "line_shell"), (load, "line_shell_load")):
            if op is None and kind == "line_shell_load":
                continue
            if (getattr(op, "kind", None) != kind or op.operation != "primitive" or
                    any(a.ufl_function_space() != space for a in op.expression.arguments())):
                raise ValueError(f"Expected a primitive {kind} on this same field space.")
        if load is not None and stiffness.metadata["axisymmetric"] != load.metadata["axisymmetric"]:
            raise ValueError("Load and stiffness must use the same axisymmetry.")
        xy = np.asarray([at, toward])
        if xy.shape != (2, 2) or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all():
            raise ValueError("Supply two finite coordinate pairs.")
        xy = xy.astype(float)
        if not np.isscalar(layer) or np.asarray(layer).dtype.kind not in "iuf" or not -1 <= layer <= 1:
            raise ValueError("Layer must be a signed fraction in [-1, 1].")
        tol = (64*np.finfo(float).eps*max(1., abs(xy).max()) if tolerance is None
               else float(tolerance))
        if not np.isfinite(tol) or tol < 0 or np.linalg.norm(xy[1]-xy[0]) <= tol:
            raise ValueError("Supply distinct points and a nonnegative finite tolerance.")
        return xy, tol

    xy, tol = collective_call(validate, comm=comm, label="AFM-SHELL-SECTION")
    if comm.size > 1:
        _require_collective_points(np.vstack((xy, [layer, tol], [float(load is not None), 0.])), comm)
    selected = _incident(space, *xy, tol)
    if comm.allreduce(len(selected)) != 1:
        raise ValueError("Exactly one incident cell must match at and toward.")
    solution.x.scatter_forward()
    sample = None
    if selected:
        _, i, j, points = selected[0]
        sample = points, solution.x.array.reshape(-1, 3)[[i, j]]
    points, values = next(v for v in comm.allgather(sample) if v is not None)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite line shell unknowns.")
    edge = points[1]-points[0]
    h = np.linalg.norm(edge)
    tangent = edge/h
    normal = np.array([tangent[1], -tangent[0]])
    data = stiffness.metadata
    ax = data["axisymmetric"]
    if ax and points[0, 0] <= 0:
        raise ValueError("End recovery at the revolution axis is singular.")
    E, nu, t = data["young"], data["poisson"], data["thickness"]
    u = values[:, :2]
    du = (u[1]-u[0])/h
    dw = normal @ du
    gauss, weights = np.polynomial.legendre.leggauss(3)
    x = np.r_[0., (gauss+1)/2]
    delta, slope, curvature = _hermite(x, h, dw, *(values[:, 2]+dw))
    hoop_e = hoop_k = 0.
    if ax:
        r = points[0, 0]+x*edge[0]
        hoop_e = (u[0, 0]+x*h*du[0]+delta*normal[0])/r
        hoop_k = tangent[0]*slope/r
    offset = .5*t*layer
    hoop = hoop_e-offset*hoop_k
    if data.get("layer_radius"):
        ratio = 1.+offset*normal[0]/r
        if np.any(ratio <= 0.):
            raise ValueError("Nonpositive layer radius in section recovery.")
        hoop = hoop/ratio
    strains = (du @ tangent-offset*curvature, hoop)
    stresses = np.column_stack(np.broadcast_arrays(*_section(strains, E, nu, 1., ax)))
    # Endpoint row of the linear mass inverse times the Gauss load vector.
    projected = (.5*weights*(1-3*gauss)) @ stresses[1:]
    surface = projected
    if ax:
        shape = np.column_stack((1-x[1:], x[1:]))
        weighted = shape.T * (weights*r[1:])
        surface = np.linalg.solve(weighted @ shape, weighted @ stresses[1:])[0]
    force = moment = balanced = None
    if load is not None:
        actions = _end_work(stiffness, load, solution, selected)
        width = 2*np.pi*points[0, 0] if ax else 1.
        force = float(-(actions[:2] @ tangent)/width)
        moment = float(actions[2]/width)
        if not data.get("layer_radius"):
            balanced = force/t - 6*layer*moment/t**2
    return LineShellSection(float(layer), tuple(normal), tuple(u[0]), float(curvature[0]),
                            tuple(x[1:]), tuple(map(tuple, stresses[1:])), tuple(projected),
                            tuple(stresses[0]), force, moment, balanced, tuple(surface))
