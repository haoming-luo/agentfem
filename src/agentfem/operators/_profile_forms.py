# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Parameter-independent profile kernels; share geometry and laws with JIT."""

from dolfinx import fem
import numpy as np
import ufl

from ..boundary_models._profile_contact import _frame
from ..boundary_models._rounded_corner import RoundedCorner, _corner_distance
from ..boundary_models._soft_pressure import ExponentialPressureOverclosure, _pressure_from_penetration
from ..boundary_models.contact_friction import PenaltyCoulombFrictionLaw


def profile_fields(boundary, face, travel, direction, old_face, old_motion, shear):
    """One signature per geometry family, independent of tool pose and coefficients."""
    from ..backends._compiled_forms import UnsupportedForm

    surface, law, friction = boundary.body.surface, boundary.law, boundary.friction
    if (type(surface) is not RoundedCorner or type(law) is not ExponentialPressureOverclosure
            or type(friction) is not PenaltyCoulombFrictionLaw
            or np.ndim(friction.tangential_penalty) != 0
            or boundary.signed_offset != 0. or boundary.axes != (0, 2)):
        raise UnsupportedForm("Expected a midsurface XZ fillet with exponential pressure and scalar Coulomb law.")

    domain = shear.function_space.mesh
    i, j = boundary.axes
    axis = fem.Constant(domain, np.asarray(direction, dtype=float))
    motion = axis * travel
    point = ufl.variable(face)
    center = fem.Constant(domain, np.asarray(surface.center))
    basis = fem.Constant(domain, np.asarray(surface.outward_axes))
    local = ufl.dot(basis, ufl.as_vector((point[i], point[j])) - motion - center)
    stop = None if surface.backstop is None else fem.Constant(domain, float(surface.backstop))
    gap = _corner_distance(local[0], local[1], fem.Constant(domain, float(surface.radius)), stop)
    frame = _frame(gap, point, i, j)
    penetration = ufl.max_value(1 - gap / fem.Constant(domain, float(law.clearance)), 0.)
    pressure = _pressure_from_penetration(penetration, fem.Constant(domain, float(law.pressure_at_touch)))
    delta = [0., 0., 0.]
    delta[i], delta[j] = motion[0] - old_motion[0], motion[1] - old_motion[1]
    slip = ufl.dot(frame.tangent, face - old_face - ufl.as_vector(delta))
    trial = friction._planar_response(shear, slip, pressure,
                                     fem.Constant(domain, float(friction.tangential_penalty)),
                                     fem.Constant(domain, float(friction.coefficient)))
    traction = pressure * frame.normal - trial.shear * frame.tangent
    return frame, pressure, traction, trial.shear, axis
