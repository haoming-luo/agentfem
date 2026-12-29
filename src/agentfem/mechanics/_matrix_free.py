# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research-only static elasticity. No stiffness matrices or Step registration.

The owner holds the Krylov vectors. Each shard holds its local mesh, computes
unassembled cell forces and reduces incident nodes before returning them.
A batch shares geometry, the diagonal and reductions across independent RHS.
"""

from dataclasses import dataclass

import numpy as np

from ..constitutive._resident_material import bind_material
from ..dependencies import CudaUnavailable, cuda_torch
from ..elements._local_assembly import NodalSum
from ..elements._resident_elements import bind_elements
from ..materials.properties import ElasticIsotropicProperties


def _devices(device, count):
    if device == "cpu":
        return np, (None,) * count
    if device == "torch-cpu":
        import torch
        return torch, (torch.device("cpu"),) * count
    if isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit():
        if count != 1:
            raise ValueError("A named CUDA device requires a single shard.")
        torch = cuda_torch("matrix-free elasticity")
        index = int(device[5:])
        if index >= torch.cuda.device_count():
            raise CudaUnavailable(f"Requested CUDA device {index} is unavailable.")
        return torch, (torch.device("cuda", index),)
    if device != "cuda":
        raise ValueError("Expected cpu, torch-cpu or cuda.")
    torch = cuda_torch("matrix-free elasticity")
    if torch.cuda.device_count() < count:
        raise CudaUnavailable(f"Requested {count} distinct CUDA devices for matrix-free shards.")
    return torch, tuple(torch.device("cuda", i) for i in range(count))


def _copy(xp, value, target):
    if xp is np:
        return np.array(value, copy=True, order="C")
    return xp.tensor(value, device=target)


def _move(value, target):
    return value if target is None or value.device == target else value.to(target)


def _dot(a, b):
    return (a*b).sum(axis=(1, 2))


def _column_scale(xp, value, floor=0.):
    """A positive binary scale per load, even for a zero column."""
    peak = xp.amax(xp.abs(value), axis=(1, 2))
    peak = xp.where(peak < floor, floor, peak)
    exponent = xp.frexp(xp.where(peak == 0., 1., peak))[1]
    return xp.ldexp(xp.ones_like(peak), exponent - 1)


class _Shard:
    def __init__(self, owner, target, xyz, cells, selection, material):
        self.xp, self.target = owner.xp, target
        self.selection = selection
        nodes, inverse = np.unique(cells, return_inverse=True)
        self.nodes = owner.upload(nodes)
        self.global_nodes = nodes

        def put(array):
            return _copy(self.xp, array, target)

        # Density plays no role in the static residual.
        op = self.elements = bind_elements(xyz[nodes], inverse.reshape(cells.shape), 1., self.xp, put)
        self.material = bind_material(material, self.xp, put, op.npoints)
        self.reduce = NodalSum(self.xp, put, op.incidence, len(nodes))
        if self.xp is not np:
            self._batch_force = self.xp.vmap(self._local_force)
        # Tet4 and Hex8 both pack the quadrature/axis pair on the last
        # dimension. For basis N_a e_i the diagonal integrand is
        # mu |grad N_a|² + (lambda+mu) (dN_a/dx_i)².
        g2 = op.gradient.reshape(*cells.shape, -1, 3)**2
        values = material.mu * g2.sum(axis=3, keepdims=True) + (material.lambda_ + material.mu)*g2
        self.diagonal = (op.volume.reshape(len(cells), 1, -1, 1) * values).sum(axis=2)

    def _local_force(self, u):
        grad = self.elements.displacement_gradient(u)
        strain = .5 * (grad + grad.swapaxes(1, 2))
        stress, _, _ = self.material.update(strain, (), 1.)
        return self.elements.force(stress).reshape(self.diagonal.shape)

    def forces(self, u):
        local = _move(u[:, self.nodes], self.target)
        if self.xp is np:
            return np.stack([self._local_force(v) for v in local])
        return self._batch_force(local)

    def sum(self, local, scale):
        # One stable nodal reduction for all three components of every RHS.
        weighted = local * scale[None, :, None, None]
        rows = weighted.reshape(len(local), -1, 3).swapaxes(0, 1)
        return self.reduce(rows.reshape(len(rows), -1))

    def work(self, v, u):
        local = _move(v[:, self.nodes], self.target)
        return (local[:, self.elements.cells] * self.forces(u)).sum(axis=(2, 3))


@dataclass(frozen=True)
class Solution:
    displacement: object
    reaction: object
    residual_norm: object
    iterations: object


class Elasticity:
    """Fixed geometry with variable positive cell factors multiplying Young's modulus.

    Vectors are FP64 (loads, nodes, 3), including a batch of one. Nodal
    constraints have host bool shape (nodes, 3). Use upload to place inputs
    on the owner. Only real 3D isotropic, small-strain elasticity is admitted.
    """

    def __init__(self, xyz, cells, material, fixed, *, device="cpu", shards=1):
        xyz, cells, fixed = map(np.asarray, (xyz, cells, fixed))
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "fiu"
                or cells.ndim != 2 or cells.shape[1] not in (4, 8)
                or cells.dtype.kind not in "iu" or cells.size == 0 or cells.min() < 0
                or cells.max() >= len(xyz) or len(np.unique(cells)) != len(xyz)):
            raise ValueError("Expected a Tet4 or Hex8 mesh using all nodes.")
        if fixed.dtype != np.bool_ or fixed.shape != xyz.shape:
            raise ValueError("Expected boolean component constraints on all nodes.")
        if type(material) is not ElasticIsotropicProperties:
            raise TypeError("Matrix-free research supports isotropic linear elasticity.")
        if type(shards) is not int or not 1 <= shards <= len(cells):
            raise ValueError("Expected one to the number of cells nonempty shards.")
        self.xp, self.targets = _devices(device, shards)
        self.owner = self.targets[0]
        self.shape, self.count = xyz.shape, len(cells)
        self.fixed = self.upload(fixed)
        self.parts = []
        for ids, target in zip(np.array_split(np.arange(self.count), shards), self.targets, strict=True):
            selection = slice(int(ids[0]), int(ids[-1]) + 1)
            self.parts.append(_Shard(self, target, xyz, cells[selection], selection, material))
        incidence = np.concatenate([p.global_nodes for p in self.parts])
        self.merge = NodalSum(self.xp, self.upload, incidence, len(xyz)) if shards > 1 else None
        self.node_copies = len(incidence)
        self.anchored = _anchored(xyz, cells, fixed)

    def upload(self, array):
        return _copy(self.xp, np.asarray(array), self.owner)

    def _check(self, value, shape):
        xp = self.xp
        if (not isinstance(value, np.ndarray if xp is np else xp.Tensor)
                or value.shape != shape or value.dtype != xp.float64
                or (xp is not np and value.device != self.owner)):
            raise ValueError(f"Expected owner FP64 array of shape {shape}.")

    def _batch(self, u):
        if getattr(u, "ndim", None) != 3 or len(u) == 0:
            raise ValueError("Expected a nonempty (loads, nodes, 3) batch.")
        self._check(u, (len(u), *self.shape))

    def _weights(self, scale):
        self._check(scale, (self.count,))
        if not bool((self.xp.isfinite(scale) & (scale > 0.)).all()):
            raise ValueError("Every cell requires a finite positive stiffness factor.")
        return [_move(scale[part.selection], part.target) for part in self.parts]

    def _apply(self, u, weights):
        # u=None requests the Jacobi diagonal. The same gather and reduction
        # order is used for the diagonal and the action on a batch.
        rows = []
        for part, scale in zip(self.parts, weights, strict=True):
            values = part.diagonal[None] if u is None else part.forces(u)
            rows.append(part.sum(values, scale))
        rows = [_move(row, self.owner) for row in rows]
        merged = rows[0] if self.merge is None else self.merge(self.xp.concatenate(rows, axis=0))
        return merged.reshape(self.shape[0], -1, 3).swapaxes(0, 1)

    def matvec(self, u, scale):
        """Unconstrained physical K u. Krylov vectors have no strain-amplitude limit."""
        self._batch(u)
        return self._apply(u, self._weights(scale))

    def diagonal(self, scale):
        return self._apply(None, self._weights(scale))[0]

    def _work(self, v, u):
        local = [part.work(v, u) for part in self.parts]
        return self.xp.concatenate([_move(x, self.owner) for x in local], axis=1)

    def energy(self, u, scale):
        """One total strain energy per load, also differentiable through Torch."""
        self._batch(u)
        self._weights(scale)
        return .5 * (self._work(u, u)*scale).sum(axis=1)

    def solve(self, load, scale, prescribed=None, *, rtol=1.e-10, atol=0., maxiter=1000):
        """Independent Jacobi-PCG recurrences with a shared constrained operator."""
        self._batch(load)
        xp = self.xp
        if prescribed is None:
            prescribed = xp.zeros_like(load)
        self._check(prescribed, load.shape)
        self._check(scale, (self.count,))
        if xp is not np and xp.is_grad_enabled() and any(
                a.requires_grad for a in (load, scale, prescribed)):
            raise ValueError("Use differentiable_solve for implicit differentiation.")
        if (type(maxiter) is not int or maxiter < 1
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in (rtol, atol))
                or not 0. < rtol < 1. or atol < 0.):
            raise ValueError("Invalid PCG tolerance or iteration budget.")
        if not bool((xp.isfinite(load) & xp.isfinite(prescribed)
                     & (self.fixed | (prescribed == 0.))).all()):
            raise ValueError("Expected finite data and prescribed motion only at fixed DOFs.")
        weights = self._weights(scale)
        return self._pcg(load, prescribed, lambda u: self._apply(u, weights), rtol, atol, maxiter)

    def _pcg(self, load, prescribed, action, rtol, atol, maxiter):
        """Use one owner for the recurrence, including distributed action probes."""
        if self.anchored is None:
            raise ValueError("Cannot certify rigid modes of this large point/edge joint cluster.")
        if not self.anchored:
            raise ValueError("Dirichlet constraints leave rigid modes in a mesh component.")
        xp = self.xp
        diagonal = action(None)[0]
        if not bool((xp.isfinite(diagonal) & (diagonal > 0.)).all()):
            raise ValueError("Invalid Jacobi diagonal.")

        def project(value):
            return xp.where(self.fixed, 0., value)

        # Solve for a scaled correction. A stable norm alone would still let
        # the PCG products underflow or overflow on very small or large loads.
        r = project(load - action(prescribed))
        scale = _column_scale(xp, r, atol)
        r = r / scale[:, None, None]
        x = xp.zeros_like(r)
        initial = xp.sqrt(_dot(r, r))
        tolerance = xp.full_like(scale, atol)/scale + rtol*initial
        if not bool(xp.isfinite(tolerance).all()):
            raise FloatingPointError("Nonfinite scaled load.")
        p = r / diagonal
        rho = _dot(r, p)
        active = initial > tolerance
        iterations = xp.zeros_like(rho, dtype=xp.int64)
        for _ in range(maxiter):
            if not bool(active.any()):
                break
            p = xp.where(active[:, None, None], p, 0.)
            ap = project(action(p))
            curvature = _dot(p, ap)
            if not bool((~active | ((curvature > 0.) & xp.isfinite(curvature))).all()):
                raise ArithmeticError("PCG encountered nonpositive or nonfinite curvature.")
            step = rho / xp.where(active, curvature, 1.)
            x = x + step[:, None, None]*p
            r = r - step[:, None, None]*ap
            iterations = iterations + active
            z = r / diagonal
            next_rho = _dot(r, z)
            p = z + (next_rho / xp.where(active, rho, 1.))[:, None, None]*p
            rho = next_rho
            active = active & (xp.sqrt(_dot(r, r)) > tolerance)
        # Recompute in physical units and normalize the true residual using
        # its own magnitude. This also preserves tiny absolute-tolerance exits.
        x = prescribed + x*scale[:, None, None]
        residual = action(x) - load
        free = project(residual)
        magnitude = _column_scale(xp, free)
        free = free / magnitude[:, None, None]
        norm = magnitude*xp.sqrt(_dot(free, free))
        if not bool((xp.isfinite(residual).all() & xp.isfinite(norm).all()
                     & (norm/scale <= tolerance).all())):
            raise ArithmeticError("PCG failed the true residual tolerance.")
        return Solution(x, xp.where(self.fixed, residual, 0.), norm, iterations)

    def adjoint(self, u, scale, gradient, **options):
        """Pull back a displacement objective to loads, cell factors and support motion."""
        self._batch(u)
        self._check(gradient, u.shape)
        dual = self.solve(gradient, scale, **options).displacement
        support = self.xp.where(self.fixed, gradient - self.matvec(dual, scale), 0.)
        return dual, -self._work(dual, u).sum(axis=0), support

    def differentiable_solve(self, load, scale, prescribed=None, **options):
        """Torch first-order implicit differentiation without storing PCG iterations."""
        if self.xp is np:
            raise TypeError("Torch is required for automatic differentiation. NumPy supports adjoint().")
        from torch.autograd import Function
        from torch.autograd.function import once_differentiable

        operator = self

        class Equilibrium(Function):
            @staticmethod
            def forward(ctx, force, factors, imposed):
                u = operator.solve(force, factors, imposed, **options).displacement
                ctx.save_for_backward(u, factors)
                return u

            @staticmethod
            @once_differentiable
            def backward(ctx, gradient):
                u, factors = ctx.saved_tensors
                return operator.adjoint(u, factors, gradient, **options)

        if prescribed is None:
            prescribed = self.xp.zeros_like(load)
        return Equilibrium.apply(load, scale, prescribed)


def _components(count, left, right):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(left), bool), (left, right)), shape=(count, count))
    return connected_components(graph, directed=False)


def _face_patches(cells):
    """Cells sharing a full face must have the same rigid motion."""
    if cells.shape[1] == 4:
        facets = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    else:
        import basix
        facets = basix.cell.topology(basix.CellType.hexahedron)[2]
    faces = cells[:, facets].reshape(-1, len(facets[0]))
    faces.sort(axis=1)
    order = np.lexsort(faces.T)
    faces = faces[order]
    same = np.all(faces[:-1] == faces[1:], axis=1)
    owners = order // len(facets)
    return _components(len(cells), owners[:-1][same], owners[1:][same])


def _modes(points):
    x = points - points[0]
    x /= np.abs(x).max() or 1.
    axes = np.eye(3)
    rotation = np.cross(axes[None], x[:, None]).swapaxes(1, 2)
    return np.concatenate((np.broadcast_to(axes, rotation.shape), rotation), axis=2)


def _cluster_rank(xyz, fixed, nodes, patches):
    """Constrain each patch and equate its motion at shared nodes."""
    shared = nodes[1:] == nodes[:-1]
    keep = fixed[nodes].any(axis=1)
    keep[1:] |= shared
    keep[:-1] |= shared
    nodes = nodes[keep]
    if not len(nodes):
        return False
    labels, patch = np.unique(patches[keep], return_inverse=True)
    joints = np.flatnonzero(nodes[1:] == nodes[:-1])
    supports = fixed[nodes]
    width = 6*len(labels)
    if supports.sum() + 3*len(joints) < width:
        return False
    if not len(joints):
        return np.linalg.matrix_rank(_modes(xyz[nodes])[supports]) == 6
    # Sort by patch once. Compress even a very large support to six rows.
    order = np.argsort(patch, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(patch[order])) + 1)
    joint_rows = np.empty((len(nodes), 3, 6))
    blocks = []
    for ids in groups:
        modes = _modes(xyz[nodes[ids]])
        joint_rows[ids] = modes
        blocks.append(np.linalg.qr(modes[supports[ids]], mode="r"))
    if all(len(b) == 6 and np.linalg.matrix_rank(b) == 6 for b in blocks):
        return True
    # Bound workspace on pathological networks of point or edge joints.
    height = width + 3*len(joints)
    if width > 384 or width*height > 2**21:
        return None
    constraints = np.zeros((height, width))
    for i, block in enumerate(blocks):
        constraints[6*i:6*i+len(block), 6*i:6*i+6] = block
    cols = np.arange(6)
    rows = width + 3*np.arange(len(joints))[:, None] + np.arange(3)
    for ids, sign in ((joints, 1.), (joints+1, -1.)):
        constraints[rows[:, :, None], 6*patch[ids, None, None]+cols] = sign*joint_rows[ids]
    return np.linalg.matrix_rank(constraints) == width


def _anchored(xyz, cells, fixed):
    """Check piecewise rigid motions on the full owner mesh before solving."""
    if fixed.sum() < 6:
        return False
    xyz = np.asarray(xyz, float)
    count, patch = _face_patches(cells)
    if count == 1:
        support = fixed.any(axis=1)
        return np.linalg.matrix_rank(_modes(xyz[support])[fixed[support]]) == 6

    # Unique (node, patch) pairs, ordered by node. Adjacent pairs suffice
    # even when many patches meet at one node. Fully fixed nodes need no tie.
    pairs = np.unique(cells.astype(np.int64, copy=False)*count + patch[:, None])
    nodes, body = np.divmod(pairs, count)
    shared = (nodes[1:] == nodes[:-1]) & ~fixed[nodes[:-1]].all(axis=1)
    _, group = _components(count, body[:-1][shared], body[1:][shared])
    cluster = group[body]
    order = np.argsort(cluster, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(cluster[order])) + 1):
        anchored = _cluster_rank(xyz, fixed, nodes[ids], body[ids])
        if not anchored:
            return anchored
    return True
