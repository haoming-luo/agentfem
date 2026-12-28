# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local energy-controlled failure of isotropic matrices or reference fibers."""

from dataclasses import dataclass

import numpy as np

from .hyperelasticity import NeoHookeanProperties


def _real(value, name):
    data = np.asarray(value)
    if (np.ma.isMaskedArray(value) or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()):
        raise ValueError(f"{name} requires finite real values.")
    return data.astype(float)


def _limits(modulus, onset, failure):
    with np.errstate(all="ignore"):
        start = np.sqrt(2. * np.asarray(onset) / modulus)
        end = start * (np.asarray(failure) / onset)
        valid = (np.isfinite(end) & (start >= np.finfo(float).eps)
                 & (end > start * (1. + 64. * np.finfo(float).eps)))
    if not valid.all():
        raise ValueError("Expected representable strain thresholds with failure_energy > onset_energy.")
    return start, end


@dataclass(frozen=True)
class MatrixDamageProperties:
    """Isotropic degradation driven by the undamaged energy per reference volume.

    The equivalent strain sqrt(2 psi / mu) equals absolute engineering shear
    under simple shear. The scalar secant degrades the entire tensile,
    compressive and shear response. Complete failure leaves no stiffness.
    This local model has no crack-length regularization or deletion.
    """

    matrix: NeoHookeanProperties
    onset_energy: float
    failure_energy: float
    name: str = "isotropic matrix damage"

    def __post_init__(self):
        if type(self.matrix) is not NeoHookeanProperties:
            raise TypeError("Matrix damage requires a 3D compressible Neo-Hookean matrix.")
        if self.matrix.poisson < 0.:
            raise ValueError("A nonnegative Poisson ratio ensures nonnegative driving energy.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Matrix damage requires a nonempty name.")
        for name in ("onset_energy", "failure_energy"):
            data = _real(getattr(self, name), name)
            if data.ndim or data <= 0.:
                raise ValueError(f"{name} must be positive and scalar.")
            object.__setattr__(self, name, float(data))
        self.strain_limits()

    @property
    def density(self):
        return self.matrix.density

    def strain_limits(self):
        """Equivalent strains at damage onset and complete matrix failure."""
        return _limits(self.matrix.mu, self.onset_energy, self.failure_energy)

    def as_dict(self):
        return dict(name=self.name, model="matrix_damage", kinematics="finite_strain",
                    matrix=self.matrix.as_dict(), density=self.density,
                    onset_energy=self.onset_energy, failure_energy=self.failure_energy,
                    energy_measure="per_reference_volume")


def matrix_damage(*, matrix, onset_energy, failure_energy,
                  name="isotropic matrix damage") -> MatrixDamageProperties:
    """Specify the onset and total dissipated energy densities of the matrix."""
    return MatrixDamageProperties(matrix, onset_energy, failure_energy, name)


@dataclass(frozen=True)
class FiberDamageProperties:
    """Compressible Neo-Hookean matrix with independent tensile fibers.

    For unit reference direction a, use e = max(0, (|F a|² - 1)/2). A family
    stores (1-d) k e²/2 per reference volume. Its work-conjugate scalar
    stress rises linearly to k e0, then softens linearly to zero at ef.
    The loading envelope fixes onset_energy = k e0²/2 and failure_energy
    = k e0 ef/2. Both are energy *densities* in the model's stress unit.

    The maximum e controls irreversible secant unloading and reloading.
    At failure the family remains inactive. The matrix and other families
    persist. This local law has no crack-length regularization or deletion.
    """

    matrix: NeoHookeanProperties
    directions: tuple[tuple[float, float, float], ...]
    stiffness: tuple[float, ...]
    onset_energy: tuple[float, ...]
    failure_energy: tuple[float, ...]
    name: str = "tensile fiber damage"

    def __post_init__(self):
        if type(self.matrix) is not NeoHookeanProperties:
            raise TypeError("Fiber damage requires a 3D compressible Neo-Hookean matrix.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Fiber damage requires a nonempty name.")
        axes = _real(self.directions, "directions")
        if (axes.ndim != 2 or axes.shape[1] != 3 or not len(axes)
                or np.max(np.abs(axes)) > 1. + 1.e-12
                or not np.allclose(np.linalg.norm(axes, axis=1), 1., atol=1.e-12, rtol=0.)):
            raise ValueError("Expected one or more unit reference directions of shape (families, 3).")
        axes = axes / np.linalg.norm(axes, axis=1)[:, None]
        object.__setattr__(self, "directions", tuple(tuple(row) for row in axes.tolist()))
        for name in ("stiffness", "onset_energy", "failure_energy"):
            data = _real(getattr(self, name), name)
            if data.shape != (len(axes),) or np.any(data <= 0.):
                raise ValueError(f"{name} needs one positive value per fiber family.")
            object.__setattr__(self, name, tuple(data.tolist()))
        self.strain_limits()

    @property
    def density(self):
        return self.matrix.density

    def strain_limits(self):
        """Green strains at damage onset and complete tensile failure."""
        return _limits(self.stiffness, self.onset_energy, self.failure_energy)

    def as_dict(self):
        return dict(name=self.name, model="fiber_damage", kinematics="finite_strain",
                    matrix=self.matrix.as_dict(), density=self.density,
                    directions=self.directions, stiffness=self.stiffness,
                    onset_energy=self.onset_energy, failure_energy=self.failure_energy,
                    energy_measure="per_reference_volume")


def fiber_damage(*, matrix, directions, stiffness, onset_energy, failure_energy,
                 name="tensile fiber damage") -> FiberDamageProperties:
    """Give one unit reference direction, modulus and two energy densities per family."""
    return FiberDamageProperties(matrix, directions, stiffness, onset_energy, failure_energy, name)
