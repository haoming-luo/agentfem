# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Weak contact frame for a translated profile extruded normal to its plane."""
from dataclasses import dataclass
from math import hypot, isclose, isfinite

import ufl

from .rigid_body import RigidBody
from .contact_friction import PenaltyCoulombFrictionLaw
from .. import amplitudes


@dataclass(frozen=True)
class ForceControlledTranslation:
    """Positive force on the sheet along a unit tool axis, in physical time.

    Travel is measured from the body's original position. The bounds select
    a single monotone branch; initial_travel is an initial guess on that branch.
    """
    direction: tuple[float,...]
    target: float | amplitudes.Amplitude
    travel_bounds: tuple[float,float]
    initial_travel: float
    force_atol: float

    def __post_init__(self):
        direction = tuple(map(float,self.direction))
        bounds = tuple(map(float,self.travel_bounds))
        if len(direction) not in (2,3) or not isclose(hypot(*direction),1.,rel_tol=1.e-9 if len(direction)==2 else 0.,abs_tol=1.e-12):
            raise ValueError("Tool direction must be a 2D or 3D unit vector.")
        if (len(bounds)!=2 or not all(map(isfinite,bounds)) or bounds[0]>=bounds[1]
                or not bounds[0]<=self.initial_travel<=bounds[1]):
            raise ValueError("Initial tool travel must lie inside finite ordered bounds.")
        if not isfinite(self.force_atol) or self.force_atol<=0:
            raise ValueError("Tool force tolerance must be positive and finite.")
        if not isinstance(self.target,amplitudes.Amplitude) and (
                not isfinite(self.target) or self.target<=0):
            raise ValueError("Tool force target must be positive and finite.")
        object.__setattr__(self,"direction",direction)
        object.__setattr__(self,"travel_bounds",bounds)
        object.__setattr__(self,"target",amplitudes.as_amplitude(self.target))

    def summary(self):
        return dict(direction=self.direction,target=self.target.summary(),travel_bounds=self.travel_bounds,
                    initial_travel=self.initial_travel,force_atol=self.force_atol)


@dataclass(frozen=True)
class ShellProfileContact:
    """Contact on a shell face against a fixed or translating 2D rigid profile.

    signed_offset locates the face relative to the oriented midsurface. The
    law measures its gap there: do not include half the thickness twice.
    Prescribed motion and force targets use physical time. Optional Coulomb
    shear acts along the profile tangent, not along the extrusion direction.
    """
    body: RigidBody
    law: object
    axes: tuple[int,int]
    signed_offset: float
    name: str
    force_control: ForceControlledTranslation | None = None
    friction: PenaltyCoulombFrictionLaw | None = None
    track_work: bool = False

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
        if type(self.track_work) is not bool:
            raise TypeError("track_work must be a boolean.")
        if self.friction is not None and not isinstance(self.friction,PenaltyCoulombFrictionLaw):
            raise TypeError("Expected a penalty Coulomb friction law.")
        if self.force_control is not None and not isinstance(self.force_control,ForceControlledTranslation):
            raise TypeError("Expected ForceControlledTranslation.")
        if self.force_control is not None and len(self.force_control.direction)!=2:
            raise ValueError("A profile requires a 2D tool direction.")
        if self.force_control is not None and schedule is not None:
            raise ValueError("Choose prescribed motion or tool force, not both.")
        if schedule is not None and any(schedule.motion.rotation):
            raise NotImplementedError("Shell profile contact supports rigid translation, not tool rotation.")

    @classmethod
    def from_profile(cls, profile, *, axes, law, signed_offset, motion=None, force_control=None,
                     friction=None, track_work=False, name=None):
        """Attach a named rigid surface to a shell, in ordered physical axes.

        Pass a motion schedule or force control, never both. Leave both unset
        for a stationary tool. Offset and normal-law clearance are independent.
        """
        from .rigid_body import rigid_body
        return cls(body=rigid_body(profile, motion_schedule=motion), axes=axes,
                   name=profile.name if name is None else name, law=law, signed_offset=signed_offset,
                   friction=friction, track_work=track_work, force_control=force_control)

    def frame(self, position, *, translation=(0.,0.)):
        return translated_profile_frame(self.body.surface,position,axes=self.axes,translation=translation)

    def summary(self):
        describe = getattr(self.law,"summary",None)
        return dict(kind="shell_profile_contact",name=self.name,axes=self.axes,
                    signed_offset=self.signed_offset,body=self.body.summary(),
                    force_control=self.force_control.summary() if self.force_control else None,
                    friction=self.friction.summary() if self.friction else None,
                    track_work=self.track_work,
                    normal_law=describe() if callable(describe) else {"type":type(self.law).__name__})


@dataclass(frozen=True)
class ProfileContactFrame:
    gap: object
    normal: object
    tangent: object


class _ProfileFrictionHistory:
    """Accepted scalar shear in a transported tangent; no mutation during assembly."""

    def __init__(self,domain,*,degree=4):
        from ..constitutive.quadrature import MaterialQuadratureState
        from ..constitutive.user_material import MaterialStateSchema, MaterialStateVariable
        schema = MaterialStateSchema("profile_friction", (MaterialStateVariable("shear"),))
        self.state = MaterialQuadratureState.create(domain,schema,degree=degree)

    def bind(self,law,frame,pressure,relative_increment):
        from ..constitutive.quadrature import _QuadratureExpressionEvaluator
        field = self.state.committed["shear"]
        response = law.planar_trial(accepted_shear=field.function,pressure=pressure,
            tangential_increment=ufl.dot(frame.tangent,relative_increment))
        evaluator = _QuadratureExpressionEvaluator.create(response.shear,field,value_shape=())
        return pressure*frame.normal-response.shear*frame.tangent,response,evaluator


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
    return _frame(gap, point, i, j)


def _frame(gap, point, i, j):
    normal = ufl.diff(gap,point)
    tangent = [0.,0.,0.]
    tangent[i],tangent[j] = normal[j],-normal[i]
    return ProfileContactFrame(gap,normal,ufl.as_vector(tangent))
