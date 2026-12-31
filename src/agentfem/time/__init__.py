# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Time-integration kernels for finite-element transient solves."""

from __future__ import annotations

import numpy as np

from ..kernel import dofs
from ..input_effects import (
    TimeInputEffect,
    TimeInputPlan,
    TimeInputUpdate,
    compose as compose_inputs,
    effects_of as input_effects,
    summary_of as input_summary,
    update as input_update,
)
from . import _explicit_arrays
from .runtime import ProgressPrinter, TimeStep, TimeStepper, format_duration, format_quantity
from .substeps import ExplicitSubstepPolicy
from ._resident_policy import ResidentExecution, recommend_resident
from .mass_scaling import (
    FixedMassScaling, InitialMassScaling, TargetIncrementMassScaling, MassScalingBounds, MassScalingRequest,
)
from .stability import (
    ExplicitStabilityContribution,
    ExplicitStabilityEstimate,
    combine_explicit_stability,
)

__all__ = [
    "FixedMassScaling",
    "InitialMassScaling",
    "TargetIncrementMassScaling",
    "MassScalingBounds",
    "MassScalingRequest",
    "ExplicitSubstepPolicy",
    "ResidentExecution",
    "recommend_resident",
    "ProgressPrinter",
    "TimeStep",
    "TimeStepper",
    "TimeInputEffect",
    "TimeInputPlan",
    "TimeInputUpdate",
    "ExplicitStabilityContribution",
    "ExplicitStabilityEstimate",
    "acceleration_from_residual",
    "central_difference_update_midstep_velocity",
    "central_difference_correct_velocity",
    "central_difference_predict_displacement",
    "central_difference_update_velocity",
    "explicit",
    "implicit",
    "GeneralizedAlphaParameters",
    "generalized_alpha",
    "newmark",
    "nonlinear_newmark",
    "format_duration",
    "format_quantity",
    "error_step_factor",
    "compose_inputs",
    "input_effects",
    "input_summary",
    "input_update",
    "combine_explicit_stability",
]


try:
    from .._hex_native import _explicit_update
except ImportError:
    _explicit_update = None


def _direct_update(target, dt, *sources):
    """Use the destination as scratch only for disjoint, like-typed real fields."""
    return type(dt) in (float, np.float64) and _disjoint_real_fields(target, *sources)


def _disjoint_real_fields(target, *sources):
    return (type(target) is np.ndarray and target.dtype == np.float64
            and target.size >= 4096 and target.flags.c_contiguous and target.flags.writeable
            and all(mode in ("warn", "ignore") for mode in np.geterr().values())
            and all(type(a) is np.ndarray and a.dtype == target.dtype
                    and a.shape == target.shape and not np.may_share_memory(a, target)
                    for a in sources))


def _streamable(dispatch, *arrays):
    """Check the requested operation: the two native extensions are independent."""
    return (dispatch is not None and np.geterr()["under"] == "ignore"
            and all(a.flags.c_contiguous and a.flags.aligned for a in arrays))


def central_difference_predict_displacement(u_next, u, velocity, acceleration, dt: float) -> None:
    """Predict displacement with the explicit central-difference/Newmark formula."""

    dst, x, v, a = u_next.x.array, u.x.array, velocity.x.array, acceleration.x.array
    if _direct_update(dst, dt, x, v, a):
        coefficient = 0.5 * dt**2
        if not (_streamable(_explicit_update, dst, x, v, a)
                and _explicit_update(dst, x, v, dt, a, coefficient)):
            _explicit_arrays.predict_into(np, dst, x, v, a, dt)
    else:
        dst[:] = _explicit_arrays.predict(x, v, a, dt)
    u_next.x.scatter_forward()


def acceleration_from_residual(acceleration, residual, inv_mass: np.ndarray) -> None:
    """Set acceleration from residual and inverse lumped mass.

    The conventional elastodynamic residual here is internal-force-like, so the
    explicit acceleration update is ``a = -M^{-1} r``.
    """

    _assign_acceleration(acceleration, residual.array, inv_mass)


def _assign_acceleration(target, residual, inverse):
    from .. import fields

    dst = dofs.owned_array(target)
    if (_disjoint_real_fields(dst, residual, inverse)
            and _streamable(_explicit_update, dst, residual, inverse)
            and _explicit_update(dst, residual, inverse)):
        fields.unwrap(target).x.scatter_forward()
    else:
        dofs.assign_owned(target, _explicit_arrays.acceleration(residual, inverse))


def _velocity_half_step(target, source, acceleration, dt):
    dst, v, a = target.x.array, source.x.array, acceleration.x.array
    if _direct_update(dst, dt, v, a):
        if not (_streamable(_explicit_update, dst, v, a) and _explicit_update(dst, v, a, 0.5 * dt)):
            _explicit_arrays.half_step_into(np, dst, v, a, dt)
    else:
        dst[:] = _explicit_arrays.half_step(v, a, dt)
    target.x.scatter_forward()


def central_difference_update_midstep_velocity(velocity_mid, velocity, acceleration, dt: float) -> None:
    """Update the central-difference mid-step velocity."""

    _velocity_half_step(velocity_mid, velocity, acceleration, dt)


def central_difference_correct_velocity(
    velocity_next, velocity, acceleration, acceleration_next, dt: float
) -> None:
    """Correct velocity with the explicit central-difference/Newmark formula."""

    velocity_next.x.array[:] = velocity.x.array + 0.5 * dt * (
        acceleration.x.array + acceleration_next.x.array
    )
    velocity_next.x.scatter_forward()


def central_difference_update_velocity(
    velocity_next, velocity_mid, acceleration_next, dt: float
) -> None:
    """Update whole-step velocity from mid-step velocity and new acceleration."""

    _velocity_half_step(velocity_next, velocity_mid, acceleration_next, dt)


from . import explicit
from . import implicit
from .implicit import GeneralizedAlphaParameters, generalized_alpha, newmark, nonlinear_newmark


def error_step_factor(error, tolerance, *, order=1, safety=0.9,
                      minimum=0.5, maximum=2.0):
    """Bounded proportional step-size factor for a local error estimate.

    For an order-p integrator use h_new/h = safety*(tol/error)**(1/(p+1)).
    The caller owns acceptance, rollback and physical step bounds.
    """
    import math
    values = (error, tolerance, safety, minimum, maximum)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Step controller inputs must be finite.")
    if error < 0 or tolerance <= 0 or not 0 < safety <= 1:
        raise ValueError("Require error >= 0, tolerance > 0 and 0 < safety <= 1.")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("Integrator order must be a positive integer.")
    if not 0 < minimum <= 1 <= maximum:
        raise ValueError("Require 0 < minimum <= 1 <= maximum.")
    factor = maximum if error == 0 else safety * (tolerance / error)**(1.0/(order+1))
    return min(maximum, max(minimum, factor))
