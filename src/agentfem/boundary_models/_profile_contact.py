# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Weak contact frame for a translated profile extruded normal to its plane."""
from dataclasses import dataclass
from math import isfinite

import ufl

from .rigid_body import RigidBody


@dataclass(frozen=True)
class ShellProfileContact:
    """Normal contact on a shell face against a fixed or translating 2D rigid profile.

    signed_offset locates the face relative to the oriented midsurface. The
    law measures its gap there: do not include half the thickness twice.
    The tool's own rigid-body schedule is evaluated in physical time.
    """
    body: RigidBody
    law: object
    axes: tuple[int,int]
    signed_offset: float
    name: str

    def __post_init__(self):
        if not isinstance(self.body,RigidBody) or self.body.dimension != 2:
            raise TypeError("Expected a two-dimensional rigid profile body.")
        if not callable(getattr(self.body.surface,"signed_gap_form",None)):
            raise TypeError("Expected a plane or rounded corner with a signed gap.")
        if not callable(getattr(self.law,"pressure",None)) or not callable(getattr(self.law,"stored_energy",None)):
            raise TypeError("Shell profile contact needs a pressure and stored-energy law.")
        if not isfinite(self.signed_offset) or not str(self.name).strip():
            raise ValueError("Expected a finite signed face offset and a boundary name.")
        axes = tuple(self.axes)
        if len(axes)!=2 or len(set(axes))!=2 or any(type(i) is not int or not 0<=i<=2 for i in axes):
            raise ValueError("Choose two different coordinate axes in 3D.")
        object.__setattr__(self,"axes",axes)
        schedule = self.body.motion_schedule
        if schedule is not None and any(schedule.motion.rotation):
            raise NotImplementedError("Shell profile contact supports rigid translation, not tool rotation.")

    def frame(self, position, *, translation=(0.,0.)):
        return translated_profile_frame(self.body.surface,position,axes=self.axes,translation=translation)

    def summary(self):
        describe = getattr(self.law,"summary",None)
        return dict(kind="shell_profile_contact",name=self.name,axes=self.axes,
                    signed_offset=self.signed_offset,body=self.body.summary(),
                    normal_law=describe() if callable(describe) else {"type":type(self.law).__name__})


@dataclass(frozen=True)
class ProfileContactFrame:
    gap: object
    normal: object
    tangent: object


def translated_profile_frame(surface, position, *, axes, translation=(0.,0.)):
    """Map a 2D tool profile into a 3D physical frame at a trial position.

    Axes are ordered coordinate indices of the profile plane. A positive
    signed slip uses tangent (n_second, -n_first) in that plane. Translation
    follows the tool; the other coordinate is the extrusion direction.
    Nothing here advances material state or chooses a contact pressure law.
    """
    axes = tuple(axes)
    if (getattr(position,"ufl_shape",None) != (3,) or surface.dimension != 2 or
            len(axes) != 2 or any(type(i) is not int or i not in (0,1,2) for i in axes)
            or axes[0] == axes[1]):
        raise ValueError("Expected a 3D position and two different physical axes for a 2D profile.")
    if not callable(getattr(surface,"signed_gap_form",None)):
        raise TypeError("Contact profile must supply a differentiable signed gap.")
    point = ufl.variable(position)
    i,j = axes
    gap = surface.signed_gap_form((point[i], point[j]),translation=translation)
    normal = ufl.diff(gap,point)
    tangent = [0.,0.,0.]
    tangent[i],tangent[j] = normal[j],-normal[i]
    return ProfileContactFrame(gap,normal,ufl.as_vector(tangent))
