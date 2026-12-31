# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reduced thermoelastic contact of planar patches, one uniform transfer mode.

Face averages are conjugate to uniform pressure and heat flux. This is not
pointwise nonmatching contact. Only heat transmission couples back into the
heat equation; reversible heating and frictional dissipation are excluded.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from ..backends._thermal_trace import condense
from .runtime import TimeStepper

__all__ = ["face_response", "solve", "ContactHistory"]


def face_response(
    displacement, temperature, *, material, study, on, supports, controlled
):
    """Condense a solid to one normal and one thermal boundary response.

    Use separate nodal fields on the same serial solid, a static plane or 3D
    study, constant thermoelastic properties and homogeneous displacement
    constraints. Supply an exchange face and a prescribed-temperature face;
    unlisted thermal boundaries are insulated. Responses snapshot the forms.
    """
    import ufl

    from .. import constraints, operators
    from ..materials.properties import (
        ThermoElasticIsotropicProperties,
        constant_volumetric_heat_capacity,
    )

    u, T = displacement, temperature
    domain = T.space.mesh
    dim = domain.geometry.dim
    study.require(analysis="linear_static", physics="solid_mechanics")
    if (
        domain.comm.size != 1
        or dim != domain.topology.dim
        or study.dimension != dim
        or not (
            (dim == 2 and study.assumption in ("plane_strain", "plane_stress"))
            or (dim == 3 and study.assumption is None)
        )
    ):
        raise ValueError("Use serial planar or three-dimensional solid elements.")
    if (
        u.space.mesh is not domain
        or on.domain is not domain
        or controlled.domain is not domain
        or u.value.ufl_shape != (dim,)
        or T.value.ufl_shape != ()
    ):
        raise ValueError("Fields and both faces must belong to one solid.")
    if not isinstance(material, ThermoElasticIsotropicProperties):
        raise ValueError("Constant isotropic thermoelastic properties required.")
    fixed = []
    for item in constraints.constraint_assets(supports):
        if (
            not isinstance(item, constraints.DirichletConstraint)
            or not u.space._cpp_object.contains(item.bc.function_space)
            or getattr(item.value, "value", None) is None
            or not np.all(np.asarray(item.value.value) == 0)
        ):
            raise ValueError(
                "Only homogeneous displacement supports on this body are supported."
            )
        dofs = item.bc.dof_indices()[0]
        if not len(dofs):
            raise ValueError("Empty support.")
        fixed.extend(dofs)
    if not fixed:
        raise ValueError("Mechanical support is required.")
    controlled.audit(strict=True)
    audit = on.audit(strict=True)
    area = audit["measure"]
    normal = np.asarray(audit["integrated_normal"]) / area
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1.0e-11, rtol=0.0):
        raise ValueError("A planar face with consistent outward normal is required.")

    coupling = None
    if material.thermal_expansion:
        rhs = operators.thermal_expansion_vector(u, T.value, material, study=study)
        coupling = operators.from_ufl(
            ufl.derivative(rhs.expression, T.value, T.trial),
            name="thermal_load_derivative",
        )
    return condense(
        area=area,
        normal=normal,
        coords=T.space.tabulate_dof_coordinates()[:, :dim],
        reference=material.reference_temperature,
        capacity=operators.heat_capacity_operator(
            T, constant_volumetric_heat_capacity(material)
        ),
        conduction=operators.conduction_operator(T, material.conductivity),
        stiffness=operators.elastic_stiffness(u, material, study=study),
        coupling=coupling,
        load=operators.boundary_force_vector(
            target=u, value=ufl.as_vector(normal), location=on
        ),
        flux=operators.flux_vector(1.0, T, location=on),
        fixed=fixed,
        tdofs=constraints.fixed(T, on=controlled).bcs[0].dof_indices()[0],
    )


@dataclass(frozen=True)
class ContactHistory:
    """Accepted SI history. Heat flux is positive from first to second."""

    time: np.ndarray
    gap: np.ndarray
    first_temperature: np.ndarray
    second_temperature: np.ndarray
    pressure: np.ndarray
    heat_flux: np.ndarray
    competing_trial: np.ndarray


def _law(value):
    if isinstance(value, str) and value == "perfect":
        return None
    if isinstance(value, Real):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Conductance must be finite and nonnegative.")
        return np.array([0.0]), np.array([float(value)])
    table = np.asarray(value, dtype=float)
    if (
        table.ndim != 2
        or table.shape[0] != 2
        or table.shape[1] < 2
        or not np.all(np.isfinite(table))
        or table[0, 0] != 0
        or np.any(np.diff(table[0]) <= 0)
        or np.any(table[1] < 0)
    ):
        raise ValueError(
            "Expected a finite (pressures, conductances) table starting at zero pressure."
        )
    p, h = table
    slopes = np.diff(h) / np.diff(p)
    if (
        not np.isfinite(slopes).all()
        or np.any(slopes < 0)
        or np.any(np.diff(slopes) > 0)
    ):
        raise ValueError("Use a nondecreasing concave conductance curve.")
    return p.copy(), h.copy()


def _also_closed(law, intercept, rise, resistance):
    # For an insulating open solution (intercept<=0), can a closed
    # solution coexist? x=q/q_tie, p=intercept+rise*x. On p>0 the
    # residual R*h(p)*(1-x)-x is piecewise quadratic, negative at x=1.
    if intercept + rise <= 0:
        return False
    if law is None:
        return True
    p, h = law
    edge = -intercept / rise
    knots = np.r_[edge, (p[1:][p[1:] < intercept + rise] - intercept) / rise, 1.0]
    heights = resistance * np.interp(intercept + rise * knots, p, h)
    values = heights * (1 - knots) - knots
    if values[0] > 0 or np.any(values[1:] >= 0):
        return True
    for a, b, start, stop in zip(knots[:-1], knots[1:], heights[:-1], heights[1:]):
        if stop > start and b > a:
            slope = (stop - start) / (b - a)
            x = (1 + a - (start + 1) / slope) / 2
            if a < x < b and (start + slope * (x - a)) * (1 - x) >= x:
                return True
    return False


def _clearance(a, b):
    if (
        a.normal.shape != b.normal.shape
        or not np.isclose(a.area, b.area, rtol=1.0e-9, atol=0.0)
        or np.linalg.norm(a.normal + b.normal) > 1.0e-8
    ):
        raise ValueError("Exchange faces must have equal measure and opposite normals.")
    distance = b.center - a.center
    gap = float(a.normal @ distance)
    tolerance = 1.0e-9 * a.area ** (1 / (len(a.normal) - 1))
    if gap < -tolerance or np.linalg.norm(distance - gap * a.normal) > tolerance:
        raise ValueError(
            "Align the patch centroids along the outward normal without penetration."
        )
    return max(gap, 0.0)


def _value(boundary, t):
    temp = float(boundary(t) if callable(boundary) else boundary)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("Use positive, finite boundary temperatures in kelvin.")
    return temp


def solve(
    first,
    second,
    *,
    temperatures,
    conductance,
    dt,
    steps,
    max_splits=0,
    branch="strict",
):
    """Integrate one unilateral thermoelastic interface with backward Euler.

    Each body starts stress free at its material reference temperature. The
    geometric clearance follows from opposing surface centroids. Temperatures
    at controlled faces are kelvin scalars or pure functions of seconds.
    Closed faces use "perfect", constant conductance (W/m²/K) or a concave
    nondecreasing (Pa, W/m²/K) table with constant high-pressure extension.
    Open faces are insulating. Use matching patch footprints; centroid, area
    and normal checks do not establish full geometric matching.

    Bisect an interval at most max_splits levels on switching, competing
    insulated/tied trial signs or loss of a consistent active set. With
    branch="strict" an unresolved competing trial rejects the step. Explicit
    "open_first" preserves the open solution when both may be possible.
    No caller fields are mutated, including on failure.
    """
    from scipy.optimize import brentq

    if (
        not isinstance(steps, int)
        or steps < 1
        or not isinstance(max_splits, int)
        or not 0 <= max_splits <= 20
        or not np.isfinite(dt)
        or dt <= 0
        or branch not in ("strict", "open_first")
    ):
        raise ValueError(
            "Check positive dt/steps, 0..20 event splits and the branch policy."
        )
    left, right = temperatures
    law = _law(conductance)
    gap0 = _clearance(first, second)
    compliance = first.compliance + second.compliance
    t1, t2 = first.reference, second.reference
    rows = [(0.0, gap0, t1, t2, 0.0, 0.0, False)]

    def advance(state, end, depth):
        start = rows[-1][0]
        a, g1 = first.advance(state[0], _value(left, end) - t1, end - start)
        b, g2 = second.advance(state[1], _value(right, end) - t2, end - start)
        jump = t1 - t2 + first.trace @ a - second.trace @ b
        resistance = first.trace @ g1 + second.trace @ g2
        if not np.isfinite(resistance) or resistance <= 0:
            raise ArithmeticError("Invalid thermal response.")
        # p(q) is affine before projection. q_tie is the maximum magnitude
        # admissible heat flux, also valid for reversed heat flow.
        q_tie = jump / resistance
        overlap = first.expansion @ a + second.expansion @ b - gap0
        slope = second.expansion @ g2 - first.expansion @ g1
        tied = overlap + slope * q_tie
        competing = overlap <= 0 < tied and _also_closed(
            law, overlap / compliance, slope * q_tie / compliance, resistance
        )
        # If conductance jumps from zero to h(0)>0, even the smallest
        # closed-branch flux can destroy the supposed contact.
        minimum = (
            1.0
            if law is None
            else resistance * law[1][0] / (1 + resistance * law[1][0])
        )
        incompatible = overlap > 0 and overlap + slope * q_tie * minimum <= 0
        switched = (overlap > 0) != (rows[-1][4] > 0)
        if depth < max_splits and (switched or competing or incompatible):
            mid = advance(state, (start + end) / 2, depth + 1)
            return advance(mid, end, depth + 1)
        if incompatible or (competing and branch == "strict"):
            raise ArithmeticError(f"Unresolved contact branch at t={end:g}; reduce dt.")
        q = 0.0
        if overlap > 0:
            if law is None:
                q = q_tie
            else:
                # A concave increasing h and positive open-trial overlap
                # give one admissible crossing between zero and tied flux.
                def mismatch(x):
                    p = max(0.0, (overlap + slope * x) / compliance)
                    return x - np.interp(p, *law) * resistance * (q_tie - x)

                q = brentq(mismatch, min(0.0, q_tie), max(0.0, q_tie))
        penetration = overlap + slope * q
        pressure = max(0.0, penetration / compliance)
        gap = max(0.0, -penetration)
        a = a - g1 * q
        b = b + g2 * q
        Ta = t1 + first.trace @ a
        Tb = t2 + second.trace @ b
        if not np.isfinite([gap, pressure, q, Ta, Tb]).all() or (
            pressure == 0 and q != 0
        ):
            raise ArithmeticError("Inconsistent thermal contact state.")
        rows.append((end, gap, Ta, Tb, pressure, q, competing))
        return a, b

    state = np.zeros_like(first.trace), np.zeros_like(second.trace)
    for step in TimeStepper(total_steps=steps, dt=dt, save_every=1):
        state = advance(state, step.time, 0)
    return ContactHistory(*(np.asarray(column) for column in zip(*rows)))
