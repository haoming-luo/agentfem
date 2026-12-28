# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local fixed-plane Mode I response. No mesh regularization or crack tracking."""
from dataclasses import dataclass
import numpy as np

from ._invariant_material import DEV, VOL, W, InvariantMaterial, moduli
from .small_strain_user_material import _symmetric_voigt
from .user_material import MaterialStateSchema, MaterialStateVariable


@dataclass(frozen=True, kw_only=True)
class FixedPlaneTension(InvariantMaterial):
    """Linear tensile softening in series with isotropic elasticity.

    The inelastic strain is opening_strain * n ⊗ n. Unloading freezes
    that strain. No closure, shear degradation or post-rupture behavior.
    Supply an opening *strain*, not a displacement or fracture energy.
    """
    young: float
    poisson: float
    strength: float
    failure_strain: float
    normal: tuple[float, float, float]
    stress_unit: str = "Pa"
    name = "Fixed-plane tensile softening"
    state_schema = MaterialStateSchema("fixed_plane_tension", (
        MaterialStateVariable("OPENING_STRAIN", unit="1"),), version="1")

    def __post_init__(self):
        n = np.asarray(self.normal, dtype=float)
        if n.shape != (3,) or not np.isclose(np.linalg.norm(n), 1., rtol=1.e-10, atol=1.e-12):
            raise ValueError("Expected a unit crack normal with three components.")
        object.__setattr__(self, "normal", tuple(map(float, n)))
        self._define(("young", "strength"), ("poisson", "failure_strain"),
                     extra=[(f"normal_{i}", v, "1") for i, v in enumerate(self.normal)])
        moduli(self.young, self.poisson)
        if self.strength <= 0 or self.failure_strain <= self.strength / self.young:
            raise ValueError("Require positive strength and failure_strain > strength / young.")

    def update(self, point):
        strain = self._strain(point)
        bulk, shear = moduli(self.young, self.poisson)
        C = bulk * VOL + 2 * shear * DEV
        direction = _symmetric_voigt(np.outer(self.normal, self.normal))
        projection = W * direction
        column = C @ direction
        trial = C @ strain
        normal_stress = projection @ trial
        stiffness = projection @ column
        opening = float(point.state_old[0])
        if not 0 <= opening <= self.failure_strain:
            raise ValueError("Invalid accepted crack opening strain.")
        slope = self.strength / self.failure_strain
        if normal_stress - stiffness * opening > self.strength - slope * opening:
            opening = (normal_stress - self.strength) / (stiffness - slope)
            C -= np.outer(column, projection @ C) / (stiffness - slope)
        stress = trial - column * opening
        if opening > self.failure_strain or (opening > 0 and projection @ stress < -1.e-12*self.strength):
            raise ValueError("Crack closure and post-rupture response are unsupported.")
        return self._response(stress, C, np.array([opening]))
