# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-point Q4 blank. The mixed space describes supports, not restart state."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class DirectorBlank:
    kind = "shell"

    domain: object
    material: object
    _field: object
    thickness: float
    layers: int
    hourglass: float
    shear_factor: float
    contact_damping: float
    penetration_limit: float | None
    contact_thickness_limit: str | None
    membrane_stabilization: str

    @property
    def space(self):
        """Mixed space for supports and initial translation/angular velocity."""
        return self._field.space

    @property
    def displacement(self):
        return self._field.displacement

    @property
    def rotation(self):
        return self._field.rotation


def director_shell(model, *, thickness, hourglass, layers=7, shear_factor=5./6,
                   contact_damping=0., penetration_limit=None, contact_thickness_limit=None,
                   membrane_stabilization="uniform"):
    """Select the explicit one-point director Q4, not the tied-shear MITC4.

    Use one flat XY blank, an isotropic Hill48 table and an odd number of
    Simpson layers. The table supplies incremental corotational J2, not a
    finite-strain plastic gradient. The director has no drilling rotation.
    Choose a positive dimensionless hourglass stiffness and verify artificial
    energy. With membrane_stabilization="enhanced" this coefficient sets a
    floor for the condensed in-plane bending correction. Contact diameter
    may be limited to the reference facet or median dual width ("facet"
    or "dual"); neither alters section thickness.
    Use displacement and rotation for homogeneous supports only, e.g.
    fix rotation y,z on an x symmetry edge. Read results from the Step.
    """
    from .. import fields
    from ..constitutive import Hill48Plasticity

    domain = model.domain
    if (model.study.assumption != "shell" or model.study.dimension != 3
            or domain.comm.size != 1 or domain.topology.cell_name() != "quadrilateral"
            or domain.geometry.x.dtype != np.float64 or np.ptp(domain.geometry.x[:, 2]) != 0.):
        raise ValueError("Director shells need a serial, flat XY quadrilateral shell in FP64.")
    if len(model.materials) != 1 or model.materials[0].region is not None:
        raise ValueError("Assign one material without a region or orientation.")
    material = model.materials[0].item
    if type(material) is not Hill48Plasticity or material.as_dict()["ratios"] != [1.]*6:
        raise ValueError("Director shells require an isotropic Hill48Plasticity table (all ratios one).")
    return DirectorBlank(domain, material, fields.shell(domain), thickness, layers,
                         hourglass, shear_factor, contact_damping, penetration_limit, contact_thickness_limit,
                         membrane_stabilization)
