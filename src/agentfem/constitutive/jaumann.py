# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit, total-reference plane-stress rate integration at material points."""

from dataclasses import dataclass

import numpy as np

from ..materials.properties import ElasticIsotropicProperties


def _real_array(values):
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise TypeError("Expected real-valued data.")
    return np.asarray(arr, dtype=np.float64)


@dataclass(frozen=True)
class JaumannPlaneStress:
    """Isotropic Jaumann rate of Kirchhoff stress, pulled back to the reference.

    Explicit, first-order endpoint approximation; reduce increments for large
    rotations. This is not hyperelasticity or a finite-step exact rotation.
    Plane stress eliminates the thickness strain rate. Default 'schur'
    uses C43*C43/C33 (shear index 4 = 12). Opt-in 'legacy_mixed' replaces
    only this term with C43*C44/C33 for old data comparisons; it is not a
    consistent condensation and should not be used for new analyses.
    """

    material: ElasticIsotropicProperties
    shear: str = "schur"

    def __post_init__(self):
        if type(self.material) is not ElasticIsotropicProperties:
            raise TypeError("Expected constant isotropic elasticity.")
        if self.shear not in ("schur", "legacy_mixed"):
            raise ValueError("Choose schur or legacy_mixed shear.")
        if not 0 < self.material.mu < np.inf:
            raise ValueError("Invalid shear modulus.")

    def summary(self):
        return dict(
            law="jaumann_plane_stress",
            shear=self.shear,
            kinematics="endpoint_rate",
            material=self.material.as_dict(),
            variables=["S11", "S22", "S12", "E33"],
        )

    def update(self, F_old, F_new, state=None):
        """Return new [S11,S22,S12,E33] without mutating committed history.

        F is the in-plane deformation gradient (..., 2, 2); S is second
        Piola (tensor shear), E33 is Green strain. With no prior history the
        input state is stress-free with unit thickness stretch. No broadcasting.
        """
        old, new = _real_array(F_old), _real_array(F_new)
        if old.shape != new.shape or old.shape[-2:] != (2, 2) or not old.size:
            raise ValueError("Expected matching nonempty (..., 2, 2) gradients.")
        shape = old.shape[:-2] + (4,)
        accepted = np.zeros(shape) if state is None else _real_array(state)
        if accepted.shape != shape:
            raise ValueError("Need four state components per point.")
        return self._advance(old, new, new - old, accepted)

    def _advance(self, old, new, delta, accepted):
        # Independent tensor formulation for NumPy and standalone points.
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            if (
                not np.isfinite(accepted).all()
                or not np.isfinite(old).all()
                or not np.isfinite(new).all()
                or np.any(np.linalg.det(old) <= 0)
                or np.any(np.linalg.det(new) <= 0)
            ):
                raise FloatingPointError(
                    "Expected finite states and orientation-preserving gradients."
                )
            thickness2 = 1 + 2 * accepted[..., 3]
            if np.any(thickness2 <= 0):
                raise FloatingPointError("Non-positive squared thickness stretch.")
            Ft = new.swapaxes(-2, -1)
            C = Ft @ new
            if np.any(np.linalg.det(C) <= 0):
                raise FloatingPointError("Singular in-plane metric.")
            B = np.linalg.inv(C)
            G = Ft @ delta
            dE = 0.5 * (G + G.swapaxes(-2, -1))
            S = accepted[..., [[0, 2], [2, 1]]]
            q = B @ dE
            trace = np.trace(q, axis1=-2, axis2=-1)
            mu, nu = self.material.mu, self.material.poisson
            shrink = (nu / (1 - nu)) * trace
            transport = q @ S
            stress = S + 2 * mu * (q @ B + shrink[..., None, None] * B)
            stress -= transport + transport.swapaxes(-2, -1)
            shear = stress[..., 0, 1]
            if self.shear == "legacy_mixed":
                lam = 2 * mu * nu / (1 - 2 * nu)
                z = B[..., 0, 1]
                c44 = (mu + lam) * z * z + mu * B[..., 0, 0] * B[..., 1, 1]
                shear = shear + 2 * dE[..., 0, 1] * (nu / (1 - nu)) * z * (
                    lam * z - thickness2 * c44
                )
            result = np.stack(
                (
                    stress[..., 0, 0],
                    stress[..., 1, 1],
                    shear,
                    accepted[..., 3] - thickness2 * shrink,
                ),
                axis=-1,
            )
            if not np.isfinite(result).all() or np.any(1 + 2 * result[..., 3] <= 0):
                raise FloatingPointError("Invalid plane stress trial.")
            return result
