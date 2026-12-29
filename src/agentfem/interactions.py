# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable contact properties. Bindings return the existing boundary assets."""
from dataclasses import dataclass
from math import isfinite

from .boundary_models import (
    DeformableContactPair, ForceControlledTranslation, RigidContactPair,
    ShellProfileContact, deformable_contact_pair, rigid_contact_pair,
)
from .boundary_models.shell_surface import ShellSurfaceContact
from .boundary_models.contact_friction import PenaltyCoulombFrictionLaw

__all__ = (
    "ContactProperty", "ShellContact", "ShellSurfaceContact", "ForceControlledTranslation",
    "RigidContactPair", "rigid_contact_pair", "DeformableContactPair",
    "deformable_contact_pair", "ShellProfileContact",
)


@dataclass(frozen=True, kw_only=True)
class ContactProperty:
    """Share local laws across boundaries, never tool motion or contact history.

    Use shell_surface to bind a 3D tool to the top or bottom face. Choose
    prescribed translation or one ForceControlledTranslation with fixed or adaptive increments.
    """

    normal: object
    friction: PenaltyCoulombFrictionLaw | None = None

    def __post_init__(self):
        if not all(
            callable(getattr(self.normal, key, None)) for key in ("pressure", "stored_energy")
        ):
            raise TypeError("Expected a rigid penalty law or a shell pressure/stored_energy law.")
        if self.friction is not None and not isinstance(self.friction, PenaltyCoulombFrictionLaw):
            raise TypeError("Expected a penalty Coulomb friction law or None.")

    def shell_surface(self, surface, *, name, side, motion=None, translation=None, region=None,
                      rim=None, initial_penetration_limit=0., force_control=None,
                      thickness_mode="fixed_nominal", quadrature_degree=4) -> ShellSurfaceContact:
        """Bind an oriented three-dimensional tool to a physical shell face.

        Set side to top (+director) or bottom (-director). For a triangle
        mesh orient normals toward the sheet and specify rim='leave' or
        'reject'. Supply a motion schedule or translation=(ax, ay, az)
        with three physical-time displacement amplitudes, including reversals.
        Alternatively pass one ForceControlledTranslation with a 3D axis
        on a monotone travel interval. For nearly incompressible sheets,
        thickness_mode="isochoric" updates the face offset from the trial
        midsurface area. "fixed_nominal" retains the initial half thickness.
        On Q1 sheets, raise quadrature_degree for a narrow contact band.
        This changes only contact sampling, not material points or thickness
        layers. Use the same degree on restart and compare force and moment.
        """
        from .boundary_models import rigid_body
        return ShellSurfaceContact(name=name, side=side, region=region, rim=rim,
            body=rigid_body(surface, motion_schedule=motion), law=self.normal,
            friction=self.friction, translation=translation, force_control=force_control,
            thickness_mode=thickness_mode, quadrature_degree=quadrature_degree,
            initial_penetration_limit=initial_penetration_limit)

    def rigid_pair(self, boundary, body, *, name, initial_penetration_limit=None):
        """Bind a rigid penalty pair. Its provider checks the supported law."""
        return RigidContactPair(slave_boundary=boundary, rigid_body=body, name=name,
                                law=self.normal, friction=self.friction,
                                initial_penetration_limit=initial_penetration_limit)


@dataclass(frozen=True, kw_only=True)
class ShellContact:
    """Bind profiles in an ordered plane. Offset is measured from the midsurface.

    The consuming stage supplies the shell. Include half-thickness in the
    offset or in the law clearance only once. Tool names identify histories.
    """

    property: ContactProperty
    plane: str
    signed_offset: float
    track_work: bool = False

    def __post_init__(self):
        if not isinstance(self.property, ContactProperty):
            raise TypeError("Expected a ContactProperty.")
        if not isinstance(self.plane, str) or self.plane not in ("xy", "yx", "yz", "zy", "zx", "xz"):
            raise ValueError("Choose two distinct ordered axes, e.g. plane='xz'.")
        if not isfinite(self.signed_offset) or type(self.track_work) is not bool:
            raise ValueError("Expected a finite signed_offset and boolean track_work.")

    def tool(self, profile, *, motion=None, force_control=None, name=None) -> ShellProfileContact:
        """Create a stationary, prescribed-motion or force-controlled contact."""
        return ShellProfileContact.from_profile(
            profile, axes=tuple("xyz".index(c) for c in self.plane),
            law=self.property.normal, friction=self.property.friction,
            signed_offset=self.signed_offset, track_work=self.track_work,
            motion=motion, force_control=force_control, name=name,
        )
