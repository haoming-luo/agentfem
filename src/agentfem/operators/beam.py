# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small-rotation straight Timoshenko beam contribution on a 3D line mesh.

This operator supplies stiffness, not a separate solver or a shell formulation.
Section stiffnesses are supplied explicitly in a right-handed principal frame.
"""

from __future__ import annotations

import numpy as np
import ufl

from .core import OperatorForm


def timoshenko_beam_operator(
    trial,
    test,
    *,
    frame,
    rigidities,
    name="K_beam",
) -> OperatorForm:
    """Build a straight P1/P1 beam's six-channel elastic stiffness.

    ``trial`` and ``test`` are six-component UFL arguments, ordered as global
    translation then infinitesimal rotation. Rows of ``frame`` are tangent,
    first section axis and second section axis. ``rigidities`` are positive
    ``(EA, GA1, GA2, GJ, EI1, EI2)``; shear areas include correction factors.
    Shear alone uses one-point integration. Other terms use exact integration.
    Constant principal-section properties and affine straight cells are required.
    """
    basis = np.asarray(frame, dtype=float)
    stiffness = np.asarray(rigidities, dtype=float)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), rtol=0, atol=1e-12)
            or np.linalg.det(basis) < 0):
        raise ValueError("Beam frame must be a right-handed orthonormal 3x3 matrix.")
    if (stiffness.shape != (6,) or not np.isfinite(stiffness).all()
            or np.any(stiffness <= 0)):
        raise ValueError("Beam rigidities (EA, GA1, GA2, GJ, EI1, EI2) must be positive.")
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain or trial.ufl_shape != (6,) or test.ufl_shape != (6,):
        raise ValueError("Beam trial/test require six components on the same mesh.")
    mesh = domain.ufl_cargo()
    if mesh.topology.dim != 1 or mesh.geometry.dim != 3:
        raise ValueError("Beam operator requires a line mesh embedded in 3D.")
    for argument in (trial, test):
        element = argument.ufl_function_space().ufl_element()
        if (element.embedded_superdegree != 1 or element.discontinuous
                or element.family_name != "P"):
            raise ValueError("Reduced beam shear requires the admitted P1/P1 interpolation.")
    if domain.ufl_coordinate_element().embedded_superdegree != 1:
        raise ValueError("Beam operator requires affine geometry.")
    # Check every owned cell before admitting the fixed material frame. The
    # orientation of connectivity is immaterial; physical tangent is declared.
    n = mesh.topology.index_map(1).size_local
    geometry = mesh.geometry.x[mesh.geometry.dofmaps[0][:n]]
    chords = geometry[:, 1] - geometry[:, 0]
    lengths = np.linalg.norm(chords, axis=1)
    valid = np.all(lengths > 0) and np.all(
        np.linalg.norm(np.cross(chords, basis[0]), axis=1) <= 1e-12 * lengths)
    if not all(mesh.comm.allgather(bool(valid))):
        raise ValueError("All beam cells must be parallel to the declared tangent.")

    tangent, axis1, axis2 = tuple(ufl.as_vector(row) for row in basis)

    def measures(field):
        translation = ufl.as_vector([field[i] for i in range(3)])
        rotation = ufl.as_vector([field[i] for i in range(3, 6)])
        du = ufl.dot(ufl.grad(translation), tangent)
        dr = ufl.dot(ufl.grad(rotation), tangent)
        shear = du - ufl.cross(rotation, tangent)
        return (ufl.dot(du, tangent), ufl.dot(shear, axis1),
                ufl.dot(shear, axis2), ufl.dot(dr, tangent),
                ufl.dot(dr, axis1), ufl.dot(dr, axis2))

    strain, virtual = measures(trial), measures(test)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
    dx_shear = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 0})
    expression = sum(stiffness[i] * strain[i] * virtual[i] *
                     (dx_shear if i in (1, 2) else dx) for i in range(6))
    return OperatorForm(
        name=name, expression=expression, kind="timoshenko_beam", role="matrix",
        family="elastic_beam",
        metadata={"kinematics": "infinitesimal_rotation", "frame": basis.tolist(),
                  "rigidities": stiffness.tolist(),
                  "rigidity_order": ["EA", "GA1", "GA2", "GJ", "EI1", "EI2"],
                  "shear_integration": "one_point", "scope": "straight_P1_P1"},
    )


__all__ = ["timoshenko_beam_operator"]
