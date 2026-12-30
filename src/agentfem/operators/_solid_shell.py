# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Linear eight-node continuum shell on orthogonal, possibly tapered layers."""

import numpy as np
import ufl

from ..backends._coefficients import live_scalars
from ..elements._hex_validity import require_positive_hex_jacobian
from ..materials.properties import ElasticIsotropicProperties
from ..provenance import collective_call
from .core import OperatorForm


def _check(mesh, axes):
    # Opposite faces must be rectangular, with a common pair of in-plane
    # axes and the same normal line through both centres.
    import basix

    r, s, t = (2 * basix.cell.geometry(basix.CellType.hexahedron) - 1).T[list(axes)]
    count = mesh.topology.index_map(3).size_local
    for start in range(0, count, 1024):
        x = mesh.geometry.x[mesh.geometry.dofmaps[0][start : min(count, start + 1024)]]
        require_positive_hex_jacobian(x)
        coeff = (
            np.stack([r, s, t, r * t, s * t, r * s, r * s * t])
            @ (x - x.mean(axis=1, keepdims=True))
            / 8
        )
        unit = coeff[:, :3] / np.linalg.norm(coeff[:, :3], axis=-1, keepdims=True)
        size = np.linalg.norm(coeff[:, :3], axis=-1).max(axis=1)
        if (
            np.max(abs(unit @ unit.transpose(0, 2, 1) - np.eye(3))) > 1e-8
            or np.any(np.linalg.norm(coeff[:, 5:], axis=2) > 1e-10 * size[:, None])
            or np.any(
                np.linalg.norm(np.cross(unit[:, :2], coeff[:, 3:5]), axis=2)
                > 1e-10 * size[:, None]
            )
        ):
            raise ValueError(
                "Use aligned rectangular layers; skew and twist are unsupported."
            )


def solid_shell_stiffness(displacement, material, *, thickness_axis=2):
    """Small-strain, isotropic Hex8 with 1 x 1 x 5 thickness integration.

    The local reference direction thickness_axis joins opposite skin faces.
    Use on fixed, aligned rectangular layers with optional linear taper.
    Plane stress in the skins, independent normal modulus E. Linear stiffness
    only; neither a full triaxial law nor ordinary solid stress recovery.
    """
    mesh = displacement.space.mesh
    el = displacement.space.ufl_element()
    if (
        mesh.topology.cell_name() != "hexahedron"
        or mesh.geometry.dim != 3
        or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
        or el.family_name != "P"
        or el.embedded_superdegree != 1
        or el.discontinuous
        or el.reference_value_shape != (3,)
    ):
        raise ValueError("Continuum shell needs continuous vector Q1 on Hex8.")
    if type(material) is not ElasticIsotropicProperties:
        raise TypeError("Use homogeneous isotropic elasticity for the continuum shell.")
    if type(thickness_axis) is not int or thickness_axis not in (0, 1, 2):
        raise ValueError("Select reference thickness_axis 0, 1 or 2.")
    i, j, k = axes = (
        (thickness_axis + 1) % 3,
        (thickness_axis + 2) % 3,
        thickness_axis,
    )
    collective_call(
        lambda: _check(mesh, axes), comm=mesh.comm, label="solid shell layers"
    )
    u, v = displacement.trial, displacement.test
    E, nu = live_scalars(u, material.young, material.poisson)
    G = E / (2 * (1 + nu))
    J = ufl.Jacobian(mesh)
    h = [ufl.sqrt(ufl.dot(J[:, a], J[:, a])) for a in axes]
    x, y, n = [J[:, a] / length for a, length in zip(axes, h)]
    P = ufl.Identity(3) - ufl.outer(n, n)
    e, f = ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))
    en, fn = ufl.dot(n, e * n), ufl.dot(n, f * n)
    work = (
        2 * G * ufl.inner(e, f)
        + (E - 2 * G) * en * fn
        + E * nu / (1 - nu**2) * ufl.inner(e, P) * ufl.inner(f, P)
    )

    # The centre line misses the two in-plane alternating patterns.
    # Tie transverse shear to director gradients: penalising transverse
    # twist alone would lock the Kirchhoff bending mode.
    def fluctuations(w):
        D = ufl.grad(w) * J
        Di = ufl.grad(D[:, i]) * J
        Dij = Di[:, j]

        # Subtract affine motion for the tapered reference map.
        def slope(a):
            return (
                ufl.grad(D[:, a]) * J[:, k] - ufl.grad(w) * ufl.grad(J[:, a]) * J[:, k]
            ) / 4

        q = Dij / 4
        return (
            ufl.dot(x, q) / h[0],
            ufl.dot(y, q) / h[1],
            ufl.dot(n, q) / h[0] + ufl.dot(x, slope(j)) / h[2],
            ufl.dot(n, q) / h[1] + ufl.dot(y, slope(i)) / h[2],
            ufl.dot(n, ufl.grad(Dij) * J[:, k]) / (8 * h[2]),
        )

    a, b = fluctuations(u), fluctuations(v)
    # Centred signs on [-1,1]: mixed derivative coefficients divide by
    # 4 and 8. Their unresolved squared gradients average to 4/3 and 4/9.
    work += (4.0 / 3.0) * (
        E / (1 - nu**2) * (a[0] * b[0] + a[1] * b[1])
        + G * (a[2] * b[2] + a[3] * b[3])
        + E / 3 * a[4] * b[4]
    )
    z, w = np.polynomial.legendre.leggauss(5)
    pts = np.full((5, 3), 0.5)
    pts[:, k] += z / 2
    dx = ufl.dx(
        metadata={
            "quadrature_rule": "custom",
            "quadrature_points": pts,
            "quadrature_weights": w / 2,
        }
    )
    return OperatorForm(
        name="K",
        kind="solid_shell",
        role="matrix",
        family="elasticity",
        expression=work * dx,
        metadata={"thickness_axis": k, "thickness_points": 5},
    )
