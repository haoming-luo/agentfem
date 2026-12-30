# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference-area, constant-gradient plane triangles for serial explicit work."""

import numpy as np

from .._resident_field_records import _freeze
from ..constitutive.jaumann import JaumannPlaneStress, _real_array
from ._local_assembly import NodalSum


def _geometry(X, cells, thickness):
    # Either triangle orientation is legal; only the measure has absolute sign.
    x, y = X[cells].transpose(2, 0, 1)
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )
    if np.any(det == 0):
        raise ValueError("Degenerate triangle.")
    dx = np.roll(x, -1, axis=1) - np.roll(x, 1, axis=1)
    dy = np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1)
    grad = np.stack([dy, -dx], axis=-1).reshape(-1, 6) / det[:, None]
    data = np.c_[grad, np.abs(det) * 0.5 * thickness]
    if not np.isfinite(data).all() or np.any(data[:, 6] <= 0):
        raise ValueError("Invalid triangle reference geometry.")
    return _freeze(data)


class PlaneStressTriangle:
    """Serial P1 internal-force operator, one material point per triangle.

    Supply input-node coordinates (n,2), integer cells (m,3) and optionally
    the permutation from input node to block of two displacement DOFs. Force
    uses the same flat interleaved order. Thickness scales the force only:
    use the same reference thickness for mass, traction and other operators.
    All geometry is in the reference configuration. This operator owns no
    load, constraint, integrator, time-step choice or distributed assembly.

    The fused kernel implements JaumannPlaneStress. Other plane-stress
    laws can use the array path by declaring integer state_width >= 3,
    summary() and update(F_old, F_new, state). Zero-initialized rows start
    with second Piola S11, S22, S12 (tensor shear); extra entries are
    law-owned. Return the complete trial array without committing it.
    """

    required_assumption = "plane_stress"

    def __init__(
        self, coordinates, cells, law, *, block_dofs=None, thickness=1.0, backend="auto"
    ):
        X, cells = _real_array(coordinates), np.asarray(cells)
        if (
            X.ndim != 2
            or X.shape[1] != 2
            or len(X) < 3
            or not np.isfinite(X).all()
            or len(X) > np.iinfo(np.int32).max
        ):
            raise ValueError("Expected finite XY coordinates for at least three nodes.")
        if (
            cells.ndim != 2
            or cells.shape[1] != 3
            or not len(cells)
            or cells.dtype.kind not in "iu"
            or cells.min() < 0
            or cells.max() >= len(X)
        ):
            raise ValueError(
                "Expected integer three-node triangles in input node range."
            )
        blocks = np.arange(len(X)) if block_dofs is None else np.asarray(block_dofs)
        if blocks.dtype.kind not in "iu" or not np.array_equal(
            np.sort(blocks), np.arange(len(X))
        ):
            raise ValueError("block_dofs must permute all input node indices.")
        fused = type(law) is JaumannPlaneStress
        width = 4 if fused else getattr(law, "state_width", None)
        if (not isinstance(width, (int, np.integer)) or width < 3
                or not callable(getattr(law, "update", None))
                or not callable(getattr(law, "summary", None))):
            raise TypeError("Expected a plane-stress update with stress-first state rows.")
        if not fused and backend == "native":
            raise ValueError("Only JaumannPlaneStress has fused triangle arithmetic.")
        if not np.isscalar(thickness) or not 0 < float(thickness) < np.inf:
            raise ValueError("Expected a positive finite reference thickness.")
        self._law, self._thickness = law, float(thickness)
        self._blocks = _freeze(blocks[cells].astype(np.int32))
        self._geom = _geometry(X, cells, self._thickness)
        self._state = np.zeros((len(cells), width))
        self._trial = np.empty_like(self._state)
        self._force = np.empty(2 * len(X))
        self._pending = False
        if backend not in ("auto", "numpy", "native"):
            raise ValueError("Choose auto, numpy or native.")
        self._native = None
        if backend != "numpy" and fused:
            try:
                from .. import _plane_triangle

                self._native = _plane_triangle.assemble
            except ImportError as exc:
                if backend == "native":
                    raise RuntimeError(
                        "Plane triangle arithmetic not installed."
                    ) from exc
        if self._native is None:
            self._sum = NodalSum(np, np.asarray, self._blocks, len(X))

    @property
    def state(self):
        """Immutable [S11, S22, S12, ...] rows; fourth value is E33 for Jaumann."""
        return _freeze(self._state)

    @property
    def gradients(self):
        """Reference shape gradients (cells, local node, direction)."""
        return self._geom[:, :6].reshape(-1, 3, 2)

    def summary(self):
        return dict(
            element="P1_triangle",
            assumption="plane_stress",
            cells=len(self._blocks),
            thickness=self._thickness,
            law=self._law.summary(),
            backend="native" if self._native is not None else "numpy",
        )

    def _array(self, u):
        value = _real_array(u)
        if value.shape != self._force.shape or not np.isfinite(value).all():
            raise ValueError("Expected two finite displacement components per block.")
        if np.shares_memory(value, self._force):
            raise ValueError("Do not alias the force buffer with displacements.")
        return np.require(value, requirements=["C", "A"])

    def _grad(self, u):
        return u.reshape(-1, 2)[self._blocks].transpose(0, 2, 1) @ self.gradients

    def deformation_gradient(self, u):
        """Compute F for a specified flat displacement vector in block order."""
        return np.eye(2) + self._grad(self._array(u))

    def first_piola(self, u):
        """P = F S from accepted stresses; supply the matching accepted u."""
        return self.deformation_gradient(u) @ self._state[:, [[0, 2], [2, 1]]]

    def internal(self, old, new):
        """Evaluate from committed history. Force workspace expires on next call."""
        self.rollback()
        old, new = self._array(old), self._array(new)
        if self._native is not None:
            m = self._law.material
            self._native(
                self._blocks,
                self._geom,
                old,
                new,
                self._state,
                self._trial,
                self._force,
                m.mu,
                m.poisson,
                self._law.shear == "legacy_mixed",
            )
        else:
            F = np.eye(2) + self._grad(new)
            delta = self._grad(new - old)
            if type(self._law) is JaumannPlaneStress:
                self._trial[:] = self._law._advance(F - delta, F, delta, self._state)
            else:
                if np.any(np.linalg.det(F) <= 0):
                    raise FloatingPointError("Inverted plane triangle.")
                values = _real_array(self._law.update(F - delta, F.copy(), self.state))
                if values.shape != self._state.shape or not np.isfinite(values).all():
                    raise ValueError("Invalid trial state from plane-stress law.")
                self._trial[:] = values
            P = F @ self._trial[:, [[0, 2], [2, 1]]]
            local = self._geom[:, 6, None, None] * (
                self.gradients @ P.transpose(0, 2, 1)
            )
            self._force[:] = self._sum(local.reshape(-1, 2)).ravel()
            if not np.isfinite(self._force).all():
                raise FloatingPointError("Non-finite internal force.")
        self._pending = True
        return self._force

    def commit(self):
        """Promote a valid trial only after global acceptance."""
        if not self._pending:
            raise RuntimeError("No valid plane stress trial to commit.")
        self._state, self._trial = self._trial, self._state
        self._pending = False

    def rollback(self):
        """Discard a pending trial, including after failure on another operator."""
        self._pending = False
