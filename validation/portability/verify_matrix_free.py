# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research gate for matrix-free elasticity against independent SciPy assembly."""

import argparse
from itertools import product
import json
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from agentfem import constitutive
from agentfem.mechanics._matrix_free import Elasticity


def problem(element, n, loads):
    """A mildly distorted 2 x 1 x 1 bar with spatially varying stiffness."""
    if element not in ("tet4", "hex8") or min(n, loads) < 1:
        raise ValueError("Expected tet4 or hex8, positive subdivisions and load count.")
    rng = np.random.default_rng(304)
    z, y, x = np.indices((n+1, n+1, 2*n+1))
    ids = np.arange(x.size).reshape(x.shape)
    xyz = np.stack([x, y, z], axis=-1).reshape(-1, 3) / n
    xyz[:, 2] += .045*xyz[:, 1]*np.sin(xyz[:, 0])
    starts = ids[:-1, :-1, :-1].reshape(-1)
    offsets = ids[:2, :2, :2].ravel()
    cells = starts[:, None] + offsets
    if element == "tet4":
        ring = np.array([1, 3, 2, 6, 4, 5, 1])
        tets = np.column_stack((np.zeros(6, int), ring[:-1], ring[1:], np.full(6, 7)))
        cells = cells[:, tets].reshape(-1, 4)
    fixed = np.repeat(xyz[:, :1] == 0., 3, axis=1)
    right = xyz[:, 0] == 2.
    force = np.zeros((loads, len(xyz), 3))
    force[:, right] = rng.normal(size=(loads, 1, 3)) / right.sum()
    lift = np.zeros_like(force)
    lift[-1, fixed] = rng.normal(scale=.003, size=fixed.sum())
    material = constitutive.isotropic_elastic(young=120., poisson=.26, density=2.)
    scale = rng.uniform(.7, 1.3, len(cells))
    return xyz, cells, material, fixed, force, scale, lift


def _rule(vertices):
    if len(vertices) == 4:
        affine = np.column_stack((np.ones(4), vertices))
        yield np.linalg.inv(affine)[1:].T, np.linalg.det(affine)/6.
        return
    # Scalar Q1 derivatives in [-1,1]^3, independent of the Basix rule.
    signs = np.array(list(product((-1., 1.), repeat=3)))[:, ::-1]
    for point in product((-1./np.sqrt(3.), 1./np.sqrt(3.)), repeat=3):
        factors = 1. + signs*point
        derivative = signs * factors.prod(axis=1, keepdims=True) / (8.*factors)
        jacobian = vertices.T @ derivative
        yield derivative @ np.linalg.inv(jacobian), np.linalg.det(jacobian)


class Reference:
    """Assemble B.T D B in engineering shear notation and factor the free CSR block."""

    def __init__(self, xyz, cells, material, fixed):
        self.free = np.flatnonzero(~fixed.ravel())
        self.size = xyz.size
        dofs = (3*cells[:, :, None] + np.arange(3)).reshape(len(cells), -1)
        self.rows = np.broadcast_to(dofs[:, :, None], (len(cells), dofs.shape[1], dofs.shape[1]))
        self.local = np.zeros(self.rows.shape)
        d = np.diag([2., 2., 2., 1., 1., 1.])*material.mu
        d[:3, :3] += material.lambda_
        for i, nodes in enumerate(cells):
            for grad, weight in _rule(xyz[nodes]):
                b = np.zeros((6, dofs.shape[1]))
                for axis in range(3):
                    b[axis, axis::3] = grad[:, axis]
                for row, (a, c) in enumerate(((1, 2), (0, 2), (0, 1)), 3):
                    b[row, a::3], b[row, c::3] = grad[:, c], grad[:, a]
                self.local[i] += weight * b.T @ d @ b

    def assemble(self, scale):
        values = self.local * scale[:, None, None]
        indices = (self.rows.ravel(), self.rows.swapaxes(1, 2).ravel())
        return sparse.coo_matrix((values.ravel(), indices), shape=(self.size, self.size)).tocsr()

    def solve(self, load, scale, lift):
        matrix = self.assemble(scale)
        u = lift.reshape(len(load), -1).T.copy()
        rhs = load.reshape(len(load), -1).T - matrix @ u
        u[self.free] = splu(matrix[self.free][:, self.free].tocsc()).solve(rhs[self.free])
        return u.T.reshape(load.shape)


def _host(value):
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


def _error(actual, reference, *, rtol=2.e-8, atol=3.e-10):
    value = _host(actual)
    np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, equal_nan=False)
    return float(np.max(np.abs(value - reference)))


def _sensitivity(operator, oracle, data, solution):
    """Check d(1/2 sum |u|²) against three independent sparse directional differences."""
    if operator.xp is np:
        gradients = operator.adjoint(solution, data[1], solution)
        mode = "implicit_adjoint"
    else:
        xp = operator.xp
        variables = tuple(x.detach().requires_grad_() for x in data)
        displacement = operator.differentiable_solve(*variables)
        gradients = xp.autograd.grad(.5*(displacement**2).sum(), variables)
        mode = "torch_implicit_backward"
    rng = np.random.default_rng(12)
    host = tuple(map(_host, data))
    h = 1.e-5
    checks = {}
    for index, name in enumerate(("force", "stiffness_factor", "prescribed")):
        direction = rng.normal(size=host[index].shape)
        if index == 2:
            direction *= _host(operator.fixed)
        direction /= np.linalg.norm(direction)

        def objective(step, index=index, direction=direction):
            args = list(host)
            args[index] = host[index] + step*direction
            u = oracle.solve(*args)
            return .5*np.sum(u*u)

        fd = (objective(h) - objective(-h)) / (2*h)
        value = float(np.sum(_host(gradients[index])*direction))
        np.testing.assert_allclose(value, fd, rtol=2.e-6, atol=2.e-9, equal_nan=False)
        checks[name] = dict(adjoint=value, difference=fd, abs_error=abs(value-fd))
    return dict(mode=mode, centered_step=h, directions=checks)


def qualify(*, element="tet4", n=1, loads=3, device="cpu", shards=1):
    xyz, cells, material, fixed, force, scale, lift = problem(element, n, loads)
    start = perf_counter()
    op = Elasticity(xyz, cells, material, fixed, device=device, shards=shards)
    data = tuple(map(op.upload, (force, scale, lift)))
    if device == "cuda":
        for target in op.targets:
            op.xp.cuda.synchronize(target)
    setup = perf_counter() - start
    start = perf_counter()
    result = op.solve(*data)
    if device == "cuda":
        for target in op.targets:
            op.xp.cuda.synchronize(target)
    elapsed = perf_counter() - start

    start = perf_counter()
    oracle = Reference(xyz, cells, material, fixed)
    reference_setup = perf_counter() - start
    start = perf_counter()
    ref = oracle.solve(force, scale, lift)
    reference_solve = perf_counter() - start
    matrix = oracle.assemble(scale)
    # Compare explicit stores, not process peaks. Count only the two
    # quadrature arrays on the action side. Neither sum includes indices
    # outside the CSR, temporary vectors, preconditioners or factors.
    storage = dict(reference_csr=matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
                   quadrature_gradient_and_volume=sum(int(p.elements.gradient.nbytes)
                                                      + int(p.elements.volume.nbytes) for p in op.parts))

    def apply(batch):
        return (matrix @ batch.reshape(loads, -1).T).T.reshape(batch.shape)

    field = np.random.default_rng(97).normal(size=ref.shape)
    errors = dict(action=_error(op.matvec(op.upload(field), data[1]), apply(field)),
                  diagonal=_error(op.diagonal(data[1]), matrix.diagonal().reshape(xyz.shape)),
                  displacement=_error(result.displacement, ref),
                  reaction=_error(result.reaction, np.where(fixed, apply(ref)-force, 0.)),
                  energy=_error(op.energy(result.displacement, data[1]),
                                .5*(ref*apply(ref)).sum(axis=(1, 2))))
    # Run the scale check outside timing. Normalize back to the original
    # physical units to prevent an absolute tolerance from hiding a zero solve.
    unit = np.resize([1.e-170, 1., 1.e170], loads)[:, None, None]
    scaled = op.solve(op.upload(force * unit), data[1], op.upload(lift * unit))
    errors["rescaled_displacement"] = _error(_host(scaled.displacement) / unit, ref)
    errors["rescaled_reaction"] = _error(_host(scaled.reaction) / unit,
                                         np.where(fixed, apply(ref)-force, 0.))
    derivatives = _sensitivity(op, oracle, data, result.displacement)
    return dict(status="passed", scope="research_linear_elasticity", backend=device,
                devices=[str(t) if t is not None else "numpy" for t in op.targets],
                element=element, nodes=len(xyz), cells=len(cells), shards=shards,
                extra_interface_nodes=op.node_copies-len(xyz), loads=loads, reference_nnz=matrix.nnz,
                iterations=_host(result.iterations).tolist(),
                residual_norm=_host(result.residual_norm).tolist(), max_abs=errors,
                derivatives=derivatives, selected_storage_bytes=storage,
                single_run_seconds=dict(setup=setup, solve=elapsed, reference_setup=reference_setup,
                                        reference_assemble_and_solve=reference_solve))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "torch-cpu", "cuda"), default="cpu")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--element", choices=("tet4", "hex8"), default="tet4")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--loads", type=int, default=3)
    try:
        report = qualify(**vars(parser.parse_args()))
    except Exception as exc:
        print(json.dumps(dict(status="failed", error=type(exc).__name__,
                              code=getattr(exc, "agentfem_code", None), detail=str(exc))))
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
