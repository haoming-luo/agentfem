# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-reference FP64 elements for resident explicit windows.

Kinematics and work-conjugate stress are full tensors, in cell-major quadrature order.
Internal forces are positive energy gradients, in cell-major local node order.
Only preparation sees host geometry. The caller owns the nodal reduction,
material history, trial acceptance and time integration.
"""

import numpy as np

from ._local_assembly import tiny_product


def _inputs(xyz, cells, density):
    xyz, cells, rho = map(np.asarray, (xyz, cells, density))
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "fiu"
            or cells.ndim != 2 or cells.shape[1] not in (4, 8) or not len(cells)
            or cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(xyz)):
        raise ValueError("Expected real 3D coordinates and integer Tet4 or Hex8 connectivity.")
    xyz = np.asarray(xyz, float)
    if not np.isfinite(xyz).all():
        raise ValueError("Expected finite mesh coordinates.")
    if rho.dtype.kind not in "fiu" or rho.shape not in ((), (len(cells),)):
        raise ValueError("Expected scalar density or one real density per cell.")
    rho = np.broadcast_to(np.asarray(rho, float), (len(cells),))
    if not np.all(np.isfinite(rho) & (rho > 0.)):
        raise ValueError("Expected positive finite density.")
    return xyz, np.asarray(cells, np.int64), rho


def _mass(count, cells, local):
    mass = np.zeros(count)
    np.add.at(mass, cells, local)
    if (not np.all(np.isfinite(local) & (local > 0.))
            or not np.all(np.isfinite(mass) & (mass > 0.))
            or not np.isfinite(1. / mass).all()):
        raise ValueError("Every node needs positive finite lumped mass and inverse mass.")
    return mass


def _tet_geometry(xyz, cells, rho):
    points = xyz[cells]
    edges = points[:, 1:] - points[:, :1]
    jac = np.linalg.det(edges)
    scale = np.linalg.norm(edges, axis=2).prod(axis=1)
    if not np.all(np.isfinite(jac) & (jac > 128 * np.finfo(float).eps * scale)):
        raise ValueError("Expected positively oriented, nondegenerate tetrahedra.")
    rest = np.linalg.inv(edges).swapaxes(1, 2)
    gradient = np.concatenate((-rest.sum(axis=1, keepdims=True), rest), axis=1)
    volume = jac / 6.
    mass = _mass(len(xyz), cells, (volume * (rho / 4.))[:, None])
    return gradient, volume, mass


def _geometry(xyz, cells, density):
    """The original Tet4 host preparation, also usable by numerical controls."""
    xyz, cells, rho = _inputs(xyz, cells, density)
    if cells.shape[1] != 4:
        raise ValueError("Expected tetrahedral mesh.")
    return _tet_geometry(xyz, cells, rho)


class _Elements:
    def __init__(self, cells, mass, gradient, volume, factor, xp, upload):
        if not np.isfinite(factor) or factor <= 0.:
            raise ValueError("Invalid elastic stiffness bound.")
        self.stiffness_factor = float(factor)
        self.npoints = volume.size
        self.mass = mass
        self.incidence = cells.flatten()
        self.incidence.setflags(write=False)
        self.mass.setflags(write=False)
        self.xp = xp
        self.cells = upload(cells)
        self.gradient = upload(gradient)
        self.volume = upload(volume.reshape(-1, 1, 1))

    def displacement_gradient(self, u):
        """Return grad_X u, with no constitutive or amplitude restrictions."""
        self._check_field(u, (len(self.mass), 3))
        return self._gradient(u[self.cells])

    def kinematics(self, measure, xyz, upload):
        if measure == "small_strain":
            return self.strain
        if measure != "finite_strain":
            raise ValueError("Unknown material kinematics.")
        eye = upload(np.eye(3))
        certify = self._orientation(xyz, upload)

        def deformation(u):
            self._check_field(u, (len(self.mass), 3))
            local = u[self.cells]
            f = eye + self._gradient(local - local[:, :1])
            return f, certify(local, f)
        return deformation

    def _check_field(self, value, shape):
        xp = self.xp
        if (not isinstance(value, np.ndarray if xp is np else xp.Tensor)
                or value.shape != shape or value.dtype != xp.float64
                or (xp is not np and value.device != self.gradient.device)):
            raise ValueError(f"Expected resident FP64 field of shape {shape}.")


class _Tet4(_Elements):
    def __init__(self, xyz, cells, rho, xp, upload):
        gradient, volume, mass = _tet_geometry(xyz, cells, rho)
        factor = np.max(4 * (gradient**2).sum(axis=(1, 2)) / rho)
        super().__init__(cells, mass, gradient, volume, factor, xp, upload)

    def _gradient(self, local):
        return tiny_product(local.swapaxes(1, 2), self.gradient)

    def _orientation(self, xyz, upload):
        return lambda local, f: (_determinant(self.xp, f) > 0.).all()

    def strain(self, u):
        du = self.displacement_gradient(u)
        # ||grad u||_F < 1 suffices for orientation preservation.
        ok = ((du * du).sum(axis=(1, 2)) < 1.).all()
        return .5 * (du + du.swapaxes(1, 2)), ok

    def force(self, stress):
        self._check_field(stress, (self.npoints, 3, 3))
        body = self.volume * tiny_product(self.gradient, stress.swapaxes(1, 2))
        return body.reshape(-1, 3)


def _determinant(xp, matrix):
    # Avoid synchronization from a general-purpose LU on the device.
    cross = np.cross if xp is np else xp.linalg.cross
    return (matrix[..., 0, :] * cross(matrix[..., 1, :], matrix[..., 2, :])).sum(axis=-1)


def _hex_geometry(points, rho):
    # Keep Tet4 synthetic controls independent of finite-element packages.
    import basix
    from ._hex_validity import _coordinate_edges, require_positive_hex_jacobian

    lower = require_positive_hex_jacobian(points)
    cell = basix.CellType.hexahedron
    basis = basix.create_element(
        basix.ElementFamily.P, cell, 1, basix.LagrangeVariant.equispaced)
    locations, weights = basix.make_quadrature(cell, 3)
    if len(weights) != 8:
        raise RuntimeError("Expected the 2 x 2 x 2 Hex8 Gauss rule.")
    table = basis.tabulate(1, locations)
    shape = table[0, :, :, 0]
    reference = table[1:4, :, :, 0].transpose(1, 2, 0)
    centered = points - points.mean(axis=1, keepdims=True)
    jacobian = np.einsum("cai,qaj->cqij", centered, reference)
    measure = weights * np.linalg.det(jacobian)
    if not np.all(np.isfinite(measure) & (measure > 0.)):
        raise ValueError("Invalid Hex8 integration measure.")
    gradient = reference @ np.linalg.inv(jacobian)
    # Strain uses displacements relative to node zero. Enforce the same
    # partition-of-unity identity in the adjoint force contraction.
    gradient[:, :, 0] = -gradient[:, :, 1:].sum(axis=2)
    local_mass = rho[:, None] * (measure @ shape)

    # Each column of J is a convex combination of four parallel-reference
    # edges. Cofactors are cross products of the other two columns. Thus
    # ||grad u||_F <= sum_i max_edge_i ||delta u|| * bound_i everywhere,
    # including between Gauss points. Inconclusive trials must be rejected.
    low, high = _coordinate_edges().transpose(2, 0, 1).copy()
    lengths = np.linalg.norm(points[:, high] - points[:, low], axis=-1).max(axis=-1)
    bound = lengths[:, [1, 2, 0]] * lengths[:, [2, 0, 1]] / lower[:, None]
    if not np.all(np.isfinite(bound) & (bound > 0.)):
        raise ValueError("Invalid Hex8 orientation bound.")
    return gradient, measure, local_mass, low, high, bound


class _Hex8(_Elements):
    """Full Gauss integration. No reduced integration or hourglass terms."""

    def __init__(self, xyz, cells, rho, xp, upload):
        gradient, measure, local, low, high, bound = _hex_geometry(xyz[cells], rho)
        mass = _mass(len(xyz), cells, local)
        # Weighted Cauchy-Schwarz at each point bounds ||grad u||_F^2 by
        # sum_a(m_a |u_a|^2) * sum_a(|grad N_a|^2 / m_a). Integrate the
        # latter factor, then maximize across cells before nodal assembly.
        squared = (gradient * gradient).sum(axis=-1)
        point_factor = (squared / local[:, None, :]).sum(axis=2)
        factor = np.max((point_factor * measure).sum(axis=1))
        # Pack (point, spatial axis) together. One product per cell suffices
        # in each direction, without replicating nodal data at eight points.
        packed = gradient.swapaxes(1, 2).reshape(len(cells), 8, 24)
        super().__init__(cells, mass, packed, measure, factor, xp, upload)
        self.low, self.high, self.bound = upload(low), upload(high), upload(bound)

    def _gradient(self, local):
        # Contract in quadrature-major order, avoiding a point-sized
        # transpose and materialization of all 72 values per cell.
        du = tiny_product(self.gradient.swapaxes(1, 2), local - local[:, :1])
        return du.reshape(-1, 3, 3).swapaxes(1, 2)

    def _orientation(self, xyz, upload):
        # det(dx/dxi) is triquadratic. Its Bernstein coefficients bound
        # the entire cell, including corners outside the Gauss-point hull.
        # Reject an inconclusive bound, without host subdivision during replay.
        from ._hex_validity import _bernstein, _derivative_matrix

        reference = xyz[self.incidence.reshape(-1, 8)]
        nodes = upload(reference - reference[:, :1])
        derivatives = upload(_derivative_matrix())
        bernstein = upload(_bernstein(np.eye(27).reshape(27, 3, 3, 3)).reshape(27, 27))
        xp = self.xp

        def certify(local, f):
            current = nodes + (local - local[:, :1])
            jac = (current.swapaxes(1, 2) @ derivatives).reshape(-1, 3, 27, 3).swapaxes(1, 2)
            coeff = _determinant(xp, jac) @ bernstein
            margin = (1024 * np.finfo(float).eps) * xp.amax(abs(current), (1, 2))**3
            return (coeff > margin[:, None]).all() & xp.isfinite(coeff).all()
        return certify

    def strain(self, u):
        self._check_field(u, (len(self.mass), 3))
        if self.xp is np:
            local = u.take(self.cells, axis=0)
            # Stream along cells in each of the twelve edge differences.
            coords = local.transpose(1, 2, 0).copy()
            edge = coords[self.high] - coords[self.low]
            squared = np.einsum("ijkn,ijkn->ijn", edge, edge)
            change = np.sqrt(squared.max(axis=1).T)
        else:
            local = u[self.cells]
            edge = local[:, self.high] - local[:, self.low]
            change = self.xp.sqrt(self.xp.amax((edge * edge).sum(axis=-1), -1))
        ok = ((change * self.bound).sum(axis=1) < 1. - 1024 * np.finfo(float).eps).all()
        du = self._gradient(local)
        return .5 * (du + du.swapaxes(1, 2)), ok & self.xp.isfinite(du).all()

    def force(self, stress):
        self._check_field(stress, (self.npoints, 3, 3))
        weighted = self.volume * stress.swapaxes(1, 2)
        return tiny_product(self.gradient, weighted.reshape(-1, 24, 3)).reshape(-1, 3)


def bind_elements(xyz, cells, density, xp, upload):
    """Bind one homogeneous connectivity with scalar or per-cell density.

    Tet4 needs positive orientation. Hex8 nodes use DOLFINx/Basix Q1 order
    (000, 100, 010, 110, 001, 101, 011, 111), points use Basix Gauss order.
    Multiply stiffness_factor by the material's elastic modulus bound to
    obtain an upper bound for the mass-scaled body stiffness eigenvalues.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        xyz, cells, rho = _inputs(xyz, cells, density)
        kind = _Tet4 if cells.shape[1] == 4 else _Hex8
        return kind(xyz, cells, rho, xp, upload)
