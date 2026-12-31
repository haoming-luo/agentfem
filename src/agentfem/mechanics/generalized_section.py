# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Serial, small-strain section analysis with imposed extension and bending.

Each control prescribes epsilon_zz(y) = extension + curvature*y. Parts share
only these controls; their in-plane fields are independent. A strip is a
straight membrane with its transverse motion suppressed, not a bending shell.
Inputs use SI units. Results include axial force and moment about y=0.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import block_diag, coo_matrix, csr_matrix

from .. import constitutive, fields
from ..backends._free_newton import check_free_policy, solve_free_newton
from ..constitutive.plasticity import UniaxialPlasticState
from ..elements._quad8 import quad8_displacement_element

__all__ = ("solid", "strip", "fibers", "Section", "StrainPath", "elastic_response", "ElasticSectionResponse")


@dataclass(frozen=True)
class ElasticSectionResponse:
    """Axial strain, two curvatures, condensed stiffness and recovered N,Mx,My.

    stress_zz is a UFL expression on the live in-plane displacement field.
    """
    amplitudes: np.ndarray
    stiffness: np.ndarray
    resultants: np.ndarray
    stress_zz: object


def elastic_response(model, *, target, axial_force, moments=(0., 0.), about=(0., 0.),
                     quadrature_degree=5):
    """Force-controlled generalized plane strain of a homogeneous elastic solid.

    Use a plane-strain displacement model with homogeneous supports removing
    rigid modes. The axial strain is e0 + kx*(y-y0) - ky*(x-x0). Three unit
    strain solutions determine a reusable 3x3 section stiffness. Reconstruct
    the in-plane field only after all unit solves and condensation succeed.
    """
    import ufl
    from .. import constraints, operators, results

    origin = np.asarray(about, dtype=float)
    loads = np.asarray([axial_force, *moments], dtype=float)
    if (origin.shape != (2,) or loads.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(loads).all() or type(quadrature_degree) is not int
            or quadrature_degree < 2):
        raise ValueError("Supply finite N, Mx, My, a planar origin and quadrature degree >= 2.")
    grid = model.domain
    u = fields.unwrap(target)
    if (model.study.analysis != "linear_static" or model.study.assumption != "plane_strain"
            or grid.topology.dim != 2
            or grid.geometry.dim != 2 or u.function_space.mesh is not grid
            or u.ufl_shape != (2,) or model.loads or model.eigenstrains or model.boundary_models
            or len(model.materials) != 1 or model.materials[0].region is not None
            or type(model.materials[0].item) is not constitutive.ElasticIsotropicProperties):
        raise ValueError("Use a plane-strain section with one uniform isotropic elastic material and no other loads.")
    bcs = model.bcs()
    saved = u.x.array.copy()
    mat = model.materials[0].item
    x, y = ufl.SpatialCoordinate(grid)
    basis = (ufl.as_ufl(1.), y-origin[1], origin[0]-x)
    dx = ufl.dx(domain=grid, degree=quadrature_degree)
    K = operators.elastic_stiffness(target, mat, study=model.study, measure=dx)

    def stress(pattern):
        e = ufl.sym(ufl.grad(u))
        eps = ufl.as_matrix(((e[0,0], e[0,1], 0.), (e[1,0], e[1,1], 0.), (0., 0., pattern)))
        return constitutive.stress_from_strain(eps, mat)[2,2]

    def forces(sigma):
        return np.array([results.integral(b*sigma, measure=dx) for b in basis])

    columns, modes = [], []
    try:
        u.x.array[:] = 0.
        constraints.apply_dirichlet_bcs(u, bcs)
        if not bcs or grid.comm.allreduce(int(np.any(u.x.array))):
            raise ValueError("Homogeneous supports are required for section superposition.")
        for pattern in basis:
            imposed = ufl.diag(ufl.as_vector((0., 0., pattern)))
            lateral = constitutive.stress_from_strain(imposed, mat)[0,0]
            F = operators.from_ufl(-lateral*ufl.div(target.test)*dx, name="poisson_coupling")
            target_step = model.step(target=target, K=K, F=F)
            target_step.solve()
            columns.append(forces(stress(pattern)))
            modes.append(u.x.array.copy())
        matrix = np.column_stack(columns)
        np.linalg.cholesky((matrix+matrix.T)/2)
        amplitudes = np.linalg.solve(matrix, loads)
        u.x.array[:] = amplitudes @ np.stack(modes)
        u.x.scatter_forward()
        zz = stress(sum(a*b for a,b in zip(amplitudes, basis, strict=True)))
        recovered = forces(zz)
        if not np.isfinite(recovered).all():
            raise ValueError("Nonfinite section response.")
        return ElasticSectionResponse(amplitudes, matrix, recovered, zz)
    except BaseException:
        u.x.array[:] = saved
        u.x.scatter_forward()
        raise


def _array_digest(*arrays):
    digest = sha256()
    for a in arrays:
        value = np.ascontiguousarray(a)
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class _Part:
    name: str
    control: str
    kind: str
    material: object
    y: np.ndarray
    weights: np.ndarray
    dofs: np.ndarray
    fixed: np.ndarray
    B: np.ndarray

    def __post_init__(self):
        if not all(isinstance(s, str) and s.isidentifier() for s in (self.name, self.control)):
            raise ValueError("Part and control names must be identifiers.")
        if not isinstance(self.material, constitutive.J2LinearIsotropicHardening):
            raise TypeError("Use a J2LinearIsotropicHardening material.")
        for a in (self.y, self.weights, self.dofs, self.fixed, self.B):
            if not np.isfinite(a).all():
                raise ValueError("Section inputs must be finite.")
            a.setflags(write=False)

    @property
    def ndof(self):
        return int(self.dofs.max(initial=-1)) + 1

    def initial(self):
        # Solid: 3-by-3 plastic strain followed by accumulated plastic strain.
        # Strip: engineering PE_yy, PE_zz, 2*PE_yz and PEEQ. Fiber: PE, PEEQ.
        return np.zeros((self.y.size, {"solid": 10, "strip": 4, "fibers": 2}[self.kind]))

    def summary(self):
        return dict(name=self.name, control=self.control, kind=self.kind, material=self.material.as_dict(),
                    area=float(self.weights.sum()), points=self.y.size, cells=len(self.y),
                    dofs=self.ndof, fixed=self.fixed.tolist(),
                    layout=_array_digest(self.y, self.weights, self.dofs, self.B))

    def trial(self, u, committed, control):
        eps0, kappa = control
        axial = (eps0 + kappa*self.y).ravel()
        state = np.empty_like(committed)
        if self.kind == "fibers":
            sigma = np.empty_like(axial)
            for i, value in enumerate(axial):
                sigma[i], s = constitutive.update_uniaxial(
                    value, self.material, UniaxialPlasticState(*committed[i]))
                state[i] = s.plastic_strain, s.equivalent_plastic_strain
            residual, K = np.empty(0), csr_matrix((0, 0))
        else:
            strain = np.einsum("cqij,cj->cqi", self.B, u[self.dofs]).reshape(len(axial), -1)
            if self.kind == "strip":
                strain[:, 1] = axial
                stress, tangent, pe, peeq = self.material.plane_stress_batch(
                    strain, committed[:, :3], committed[:, 3])
                state[:, :3], state[:, 3] = pe, peeq
                sigma = stress[:, 1]
            else:
                strain[:, 8] = axial
                stress = np.empty_like(strain)
                tangent = np.empty((len(strain), 9, 9))
                for i, eps in enumerate(strain):
                    old = constitutive.J2PlasticState(committed[i, :9].reshape(3, 3), committed[i, 9])
                    q = self.material.update(eps.reshape(3, 3), old)
                    stress[i] = q.stress.ravel()
                    tangent[i] = q.algorithmic_tangent.reshape(9, 9)
                    state[i, :9] = q.state.plastic_strain.ravel()
                    state[i, 9] = q.state.equivalent_plastic_strain
                sigma = stress[:, 8]
            # Shared virtual work B.T sigma and consistent B.T C B for both grids.
            c, q, n, _ = self.B.shape
            BT = self.B.swapaxes(-1, -2) * self.weights[..., None, None]
            local = np.einsum("cqji,cqi->cj", BT, stress.reshape(c, q, n))
            residual = np.bincount(self.dofs.ravel(), local.ravel(), minlength=self.ndof)
            matrices = (BT @ tangent.reshape(c, q, n, n) @ self.B).sum(axis=1)
            rows, cols = np.broadcast_arrays(self.dofs[:, :, None], self.dofs[:, None, :])
            K = coo_matrix((matrices.ravel(), (rows.ravel(), cols.ravel())),
                           shape=(self.ndof, self.ndof)).tocsr()
        weighted = self.weights.ravel()*sigma
        return residual, K, state, (weighted.sum(), weighted @ self.y.ravel())


def solid(domain, *, material, name, control, fixed):
    """Q8 continuum on a serial Q1 mesh. fixed maps (x,y) to 'x', 'y' or 'xy'."""
    import basix

    cell = basix.CellType.quadrilateral
    if (domain.comm.size != 1 or domain.geometry.dim != 2
            or domain.basix_cell() != cell
            or domain.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("A serial bilinear quadrilateral mesh in 2D is required.")
    space = fields.displacement(domain, element=quad8_displacement_element()).space
    xy = space.tabulate_dof_coordinates()[:, :2]
    nodes = space.dofmap.list
    indices = []
    for point, components in fixed.items():
        if np.shape(point) != (2,) or components not in ("x", "y", "xy"):
            raise ValueError("Use fixed={(x,y): 'x', ...} with x, y or xy components.")
        hits = np.flatnonzero(np.all(np.isclose(xy, point, rtol=0., atol=1.e-11), axis=1))
        if len(hits) != 1:
            raise ValueError("Each fixed point must select exactly one section node.")
        indices.extend(2*hits[0] + "xy".index(a) for a in components)
    rigid = np.zeros((2*len(xy), 3))
    rigid[::2, 0], rigid[1::2, 1] = 1., 1.
    rigid[::2, 2], rigid[1::2, 2] = -xy[:, 1], xy[:, 0]
    if len(indices) < 3 or np.linalg.matrix_rank(rigid[indices]) != 3:
        raise ValueError("Fixed components must remove all three planar rigid motions.")
    # The same Basix element and local ordering as the displacement factory.
    points, weights = basix.make_quadrature(cell, 5, rule=basix.QuadratureType.gauss_jacobi)
    basis = space.element.basix_element
    values = basis.tabulate(1, points)[..., 0]
    grad = values[1:].transpose(1, 2, 0)
    J = np.einsum("cni,qnj->cqij", xy[nodes], grad)
    det = np.linalg.det(J)
    # On a bilinear physical mesh det(J) is affine. Test the corners too;
    # a folded corner need not contain even one integration point.
    corners = basis.tabulate(1, basix.cell.geometry(cell))[1:, ..., 0]
    corner_det = np.linalg.det(np.einsum("cni,jqn->cqij", xy[nodes], corners))
    if not np.all((corner_det > 0.).all(axis=1) | (corner_det < 0.).all(axis=1)):
        raise ValueError("Singular or folded quadrilateral in section.")
    dx, dy = np.moveaxis(grad @ np.linalg.inv(J), -1, 0)
    B = np.zeros((*det.shape, 9, 16))
    B[..., 0, ::2], B[..., 4, 1::2] = dx, dy
    B[..., 1, ::2], B[..., 1, 1::2] = .5*dy, .5*dx
    B[..., 3, :] = B[..., 1, :]
    dofs = (2*nodes[..., None] + np.arange(2)).reshape(len(nodes), -1)
    return _Part(name, control, "solid", material, xy[nodes, 1] @ values[0].T,
                 np.abs(det)*weights, dofs, np.unique(indices), B)


def strip(y, *, width, fixed, material, name, control):
    """Vertical membrane, transverse motion suppressed; fix UY at named node indices."""
    y = np.asarray(y, dtype=float)
    fixed = np.asarray(fixed)
    if (y.ndim != 1 or y.size < 2 or not np.isfinite(y).all()
            or not (np.all(np.diff(y) > 0.) or np.all(np.diff(y) < 0.))
            or not np.isfinite(width) or width <= 0.):
        raise ValueError("A strip needs ordered distinct ordinates and positive finite width.")
    if (fixed.ndim != 1 or not fixed.size or fixed.dtype.kind not in "iu"
            or fixed.min() < 0 or fixed.max() >= y.size):
        raise ValueError("Fix UY at one or more valid strip nodes.")
    xi, weights = np.polynomial.legendre.leggauss(3)
    delta = np.diff(y)[:, None]
    B = np.zeros((len(delta), len(xi), 3, 2))
    B[:, :, 0, :] = (np.array([-1., 1.])/delta)[:, None, :]
    return _Part(name, control, "strip", material, y[:-1, None]+delta*(1+xi)/2,
                 width*np.abs(delta)*weights/2, np.arange(len(delta))[:, None]+[0, 1],
                 np.unique(fixed).astype(np.intp), B)


def fibers(y, *, area, material, name, control):
    """Independent uniaxial points. area is per point, scalar or one value each."""
    y = np.array(y, dtype=float)
    area = np.broadcast_to(np.asarray(area, dtype=float), y.shape).copy()
    if y.ndim != 1 or not y.size or not np.all(area > 0.):
        raise ValueError("Specify one or more fibers with positive areas.")
    return _Part(name, control, "fibers", material, y[:, None], area[:, None],
                 np.empty((len(y), 0), dtype=int), np.empty(0, dtype=int), np.empty(0))


@dataclass(frozen=True, kw_only=True)
class StrainPath:
    """Total axial strain at y=0 and curvature (1/m), scalar or per station."""
    extension: object = 0.
    curvature: object = 0.

    def _values(self, size):
        values = np.column_stack([np.broadcast_to(np.asarray(x, dtype=float), (size,))
                                  for x in (self.extension, self.curvature)])
        if not np.isfinite(values).all():
            raise ValueError("Every strain and curvature must be finite.")
        return values


@dataclass(frozen=True)
class Section:
    """Independent in-plane parts driven by named generalized strains."""
    parts: tuple

    def __post_init__(self):
        parts = tuple(self.parts)
        if not parts or not all(isinstance(p, _Part) for p in parts):
            raise ValueError("Provide solid, strip or fibers parts.")
        if len({p.name for p in parts}) != len(parts):
            raise ValueError("Each section part needs a unique name.")
        object.__setattr__(self, "parts", parts)

    def step(self, *, stations, controls, solver_options=None):
        """Prepare one prescribed path. Coordinates increase; loads may reverse."""
        from ..solvers import newton

        s = np.array(stations, dtype=float)
        if (s.ndim != 1 or not s.size or not np.isfinite(s).all()
                or not np.all(np.diff(s) > 0.)):
            raise ValueError("Section stations must be finite and strictly increasing.")
        if (set(controls) != {p.control for p in self.parts}
                or not all(isinstance(path, StrainPath) for path in controls.values())):
            raise ValueError("Supply exactly one StrainPath for every named control.")
        paths = {k: controls[k]._values(len(s)) for k in sorted(controls)}
        options = newton() if solver_options is None else solver_options
        check_free_policy(options)
        return _SectionStep(self.parts, s, paths, options)


class _SectionStep:
    def __init__(self, parts, stations, paths, policy):
        self.parts, self.stations, self.paths = parts, stations, paths
        self.policy = policy
        self.offset = np.cumsum([0] + [p.ndof for p in parts])
        self.fixed = np.concatenate([i+p.fixed for i, p in zip(self.offset, parts)])
        self.free = np.setdiff1d(np.arange(self.offset[-1]), self.fixed)

    def _assemble(self, i, u, old):
        blocks = [p.trial(u[start:end], state, self.paths[p.control][i])
                  for p, state, start, end in zip(self.parts, old, self.offset, self.offset[1:])]
        residuals, matrices, new, reactions = zip(*blocks)
        return (np.concatenate(residuals), block_diag(matrices, format="csr"),
                (new, np.asarray(reactions)))

    def _identity(self, count):
        return json.dumps(dict(
            schema=("agentfem.generalized_section.v2" if any(p.kind == "strip" for p in self.parts)
                    else "agentfem.generalized_section.v1"),
            parts=[p.summary() for p in self.parts],
            path_prefix=_array_digest(self.stations[:count], *(x[:count] for x in self.paths.values())),
            controls=list(self.paths),
        ), sort_keys=True)

    def _restore(self, path):
        with np.load(path, allow_pickle=False) as data:
            expected = {"u", "identity", "digest", "history"} | {
                f"state_{i}" for i in range(len(self.parts))}
            if set(data.files) != expected:
                raise ValueError("Section checkpoint does not match the declared parts.")
            u, rows = data["u"], data["history"]
            states = tuple(data[f"state_{i}"] for i in range(len(self.parts)))
            if rows.ndim != 2:
                raise ValueError("Damaged section checkpoint history.")
            count = len(rows)
            if not 1 <= count <= len(self.stations) or data["identity"].item() != self._identity(count):
                raise ValueError("Section layout, material, supports or accepted path changed.")
            if (u.shape != (self.offset[-1],) or np.any(u[self.fixed])
                    or rows.shape != (count, 2*len(states)+2)
                    or any(a.shape != p.initial().shape for a, p in zip(states, self.parts))
                    or any(a.dtype != np.dtype(float) or not np.isfinite(a).all()
                           for a in (u, rows, *states))
                    or data["digest"].item() != _array_digest(data["identity"], u, rows, *states)):
                raise ValueError("Damaged or incompatible section checkpoint.")
        return u, states, list(rows)

    def solve_result(self, *, checkpoint=None, restart_from=None, output=None):
        """Resume a compatible path prefix and return the full accepted history.

        checkpoint=(station, path) saves the accepted state before continuing.
        output optionally writes the same engineering histories as a CSV table.
        """
        from ..checkpointing import atomic_savez
        from ..results import SimulationResult

        if restart_from is not None:
            u, old, rows = self._restore(restart_from)
        else:
            u, old, rows = np.zeros(self.offset[-1]), tuple(p.initial() for p in self.parts), []
        start = len(rows)
        if checkpoint is not None and (not isinstance(checkpoint, tuple) or len(checkpoint) != 2
                                       or checkpoint[0] not in self.stations[start:]):
            raise ValueError("Specify checkpoint=(station, path) on the remaining path.")
        files = [Path(p).resolve() for p in (restart_from, output,
                 None if checkpoint is None else checkpoint[1]) if p is not None]
        if len(set(files)) != len(files):
            raise ValueError("Use distinct paths for the original checkpoint, new checkpoint and CSV.")
        for i in range(start, len(self.stations)):
            trial, outcome = solve_free_newton(
                self.policy, initial=u, free=self.free,
                assemble=lambda x, station=i, committed=old: self._assemble(station, x, committed))
            if not outcome.converged:
                raise RuntimeError(f"Section failed at station {self.stations[i]}: "
                                   f"{outcome.rejection_reason}, residual={outcome.residual_norm:g}")
            candidate, reactions = outcome.payload
            if not all(np.isfinite(a).all() for a in (reactions, *candidate)):
                raise ValueError("Nonfinite trial response; section increment rejected.")
            # Commit the whole section together, never a partially converged part.
            u, old = trial, candidate
            rows.append(np.r_[reactions.ravel(), outcome.residual_norm, outcome.iterations])
            if checkpoint is not None and self.stations[i] == checkpoint[0]:
                history = np.asarray(rows)
                identity = self._identity(i+1)
                atomic_savez(checkpoint[1], identity=identity, u=u, history=history,
                             digest=_array_digest(identity, u, history, *old),
                             **{f"state_{j}": x for j, x in enumerate(old)})
        data = np.asarray(rows)
        result = SimulationResult("Generalized plane strain section", metadata={
            "section": [p.summary() for p in self.parts], "resumed_stations": start,
            "resumed_from": float(self.stations[start-1]) if start else None,
            "state_convention": "independent in-plane fields, epsilon_zz=extension+y*curvature",
            "solver": self.policy.summary(), "final_state_sha256": _array_digest(u, *old)})
        values = {"free_residual": data[:, -2], "iterations": data[:, -1]}
        units = {"free_residual": "N", "iterations": "1"}
        for key, path in self.paths.items():
            values[f"extension_{key}"], values[f"curvature_{key}"] = path.T
            units[f"extension_{key}"], units[f"curvature_{key}"] = "1", "1/m"
        for i, p in enumerate(self.parts):
            values[f"Nz_{p.name}"], values[f"Mx_{p.name}"] = data[:, 2*i:2*i+2].T
            units[f"Nz_{p.name}"], units[f"Mx_{p.name}"] = "N", "N*m"
        for label, unit in (("Nz", "N"), ("Mx", "N*m")):
            # The reactions work-conjugate to each imposed control are separate,
            # even when two controls happen to share an identical loading path.
            for key in self.paths:
                column = f"control_{key}_{label}"
                values[column] = sum(values[f"{label}_{p.name}"] for p in self.parts if p.control == key)
                units[column] = unit
            values[label] = sum(values[f"control_{key}_{label}"] for key in self.paths)
            units[label] = unit
            result.add_quantity(label+"_final", float(values[label][-1]), unit=unit)
        result.add_histories(self.stations, values, units=units,
                             abscissa_name="station", abscissa_unit="1")
        if checkpoint is not None:
            result.add_artifact("restart", checkpoint[1])
        if output is not None:
            np.savetxt(output, np.column_stack([self.stations, *values.values()]), delimiter=",",
                       header="station," + ",".join(values), comments="")
            result.add_artifact("path", output)
        return result
