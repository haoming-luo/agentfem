# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private operator-row mass planner; State and Procedure remain external.

For symmetric PSD stiffness K and lagged-velocity damping C, a sufficient
fixed-coefficient central-difference condition is h^2 K + 2 h C < 4 M.
Absolute unscaled assembled row bounds give a diagonal majorant. This planner
does not derive or certify these operator bounds, or admit a softening model.
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np


@dataclass(frozen=True)
class NodalInertiaPlan:
    nodal_factors: np.ndarray
    physical_nodal_mass: np.ndarray
    numerical_nodal_mass: np.ndarray
    target_increment: float
    safety_factor: float
    stiffness_names: tuple[str, ...]
    damping_names: tuple[str, ...]

    def __post_init__(self):
        for name in ("nodal_factors", "physical_nodal_mass", "numerical_nodal_mass"):
            value = np.array(getattr(self, name), copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def summary(self):
        return {
            "kind": "combined_operator_row_inertia_plan",
            "target_increment": self.target_increment,
            "safety_factor": self.safety_factor,
            "stiffness_contributions": list(self.stiffness_names),
            "damping_contributions": list(self.damping_names),
            "added_mass_ratio": float(
                self.numerical_nodal_mass.sum() / self.physical_nodal_mass.sum() - 1
            ),
            "maximum_nodal_factor": float(self.nodal_factors.max()),
            "nodes_scaled": int(np.count_nonzero(self.nodal_factors > 1)),
            "scope": "supplied_fixed_symmetric_PSD_operator_diagonal_majorants",
            "nonlinear_path_certified": False,
        }


def _required_mass(k, c, h):
    # Re-select the controlling component at every h. Damping scales as h
    # and stiffness as h², so even the controlling direction can change.
    return np.max((h * h * k + 2 * h * c) / 4, axis=1)


def _increment_costs(mass, k, c, policy):
    """Counterfactual initial plans; no projection, material call or mass update."""
    total = float(mass.sum())
    costs = []
    for factor in (1., 1.1, 1.25, 1.5, 2.):
        dt = factor * policy.target_increment
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            needed = _required_mass(k, c, dt / policy.safety_factor)
            value = float(np.maximum(mass, needed).sum()) / total - 1
        # A hypothetical larger step must not invalidate a usable base plan.
        if not np.isfinite(dt) or not np.isfinite(value):
            break
        costs.append({
            "target_increment": dt,
            "nodes_scaled": int(np.count_nonzero(needed > mass)),
            "added_mass_ratio": value,
            "exceeds_added_mass_budget": value > policy.maximum_added_mass_ratio,
        })
    return costs


def diagnose_nodal_increment(
    nodal_mass, *, stiffness_rows, damping_rows=None,
    requested_increment, safety_factor=0.8, top_count=10, initial_policy=None,
    _regions=None,
):
    """Explain a fixed-coefficient row bound, without changing mass or state.

    This only diagnoses supplied symmetric PSD stiffness / lagged damping
    majorants. Missing operators and evolving nonlinear validity are the
    caller's responsibility; no complete-path stability claim is made.
    Node indices use the supplied ordering, not global mesh identifiers.
    """
    if isinstance(top_count, bool) or not isinstance(top_count, int) or top_count < 1:
        raise ValueError("top_count must be a positive integer.")
    # Reuse the planner's finite, shape, name and scalar validation contract.
    plan = plan_nodal_inertia(
        nodal_mass, stiffness_rows=stiffness_rows, damping_rows=damping_rows,
        target_increment=requested_increment, safety_factor=safety_factor,
    )
    mass = plan.physical_nodal_mass.astype(float)
    groups = (stiffness_rows, {} if damping_rows is None else damping_rows)
    shape = np.asarray(next(iter(stiffness_rows.values()))).shape
    k = sum((np.asarray(v, dtype=float) for v in groups[0].values()), np.zeros(shape))
    c = sum((np.asarray(v, dtype=float) for v in groups[1].values()), np.zeros(shape))
    # Work in mass-normalized units. hypot avoids squaring large damping.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a, b = k / mass[:, None], c / mass[:, None]
        denominator = np.hypot(b, 2 * np.sqrt(a)) + b
        limits = np.full(shape, np.inf)
        np.divide(4 * safety_factor, denominator, out=limits, where=denominator > 0)
        h = float(requested_increment) / safety_factor
        demand = (h * h * a + 2 * h * b) / 4
    if (not np.isfinite(demand).all() or not np.isfinite(denominator).all()
            or np.any(limits <= 0)):
        raise ValueError("Increment diagnostic overflowed/underflowed.")
    node_limits = limits.min(axis=1)
    order = np.argsort(node_limits, kind="stable")[:top_count]
    controllers = []
    for node in order:
        if not np.isfinite(node_limits[node]):
            continue
        component = int(np.argmin(limits[node]))
        shares = {}
        for group, coefficient in zip(groups, (h * h / 4, h / 2)):
            for name, values in group.items():
                shares[name] = float(coefficient * np.asarray(values)[node, component] / mass[node])
        controllers.append({
            "node_index": int(node), "component": component,
            "selected_increment": float(node_limits[node]),
            "requested_demand_ratio": float(demand[node, component]),
            "contribution_demand_ratios": shares,
        })
    selected = float(node_limits.min())
    finite = node_limits[np.isfinite(node_limits)]
    # Report rounding at the boundary separately, never as a stability pass.
    band = 32 * np.finfo(float).eps * (sum(len(g) for g in groups) + 1)
    per_node_demand = demand.max(axis=1)
    maximum_demand = float(per_node_demand.max())
    classification = (
        "outside_supplied_bound" if maximum_demand > 1 + band else
        "roundoff_boundary" if maximum_demand >= 1 - band else
        "inside_supplied_bound"
    )
    report = {
        "schema": "agentfem.fixed_operator_increment_diagnostic.v1",
        "scope": "supplied_fixed_symmetric_PSD_operator_diagonal_majorants",
        "nonlinear_path_certified": False,
        "operator_coverage_certified": False,
        "requested_increment": float(requested_increment),
        "safety_factor": float(safety_factor),
        "selected_increment": selected if np.isfinite(selected) else None,
        "requested_within_supplied_bound": bool(np.all(demand <= 1)),
        "classification": classification,
        "maximum_demand_ratio": maximum_demand,
        "roundoff_classification_band": float(band),
        "roundoff_boundary_nodes": int(np.count_nonzero(abs(per_node_demand - 1) <= band)),
        "nodes_above_roundoff_band": int(np.count_nonzero(per_node_demand > 1 + band)),
        "nodes_exceeding_supplied_bound": int(np.count_nonzero(np.any(demand > 1, axis=1))),
        "node_count": len(mass),
        "unbounded_nodes": int(np.count_nonzero(~np.isfinite(node_limits))),
        "finite_node_increment_quantiles": (
            dict(zip(("minimum", "p01", "p10", "median", "p90", "maximum"),
                     np.quantile(finite, (0, .01, .1, .5, .9, 1)).tolist()))
            if finite.size else {}
        ),
        "controllers": controllers,
    }
    if initial_policy is not None:
        report["initial_mass_costs"] = _increment_costs(mass, k, c, initial_policy)
    if _regions is not None:
        from ._regional_explicit import screen_regions
        report["regional_screen"] = screen_regions(
            node_limits, *_regions, float(requested_increment))
    return report


def plan_nodal_inertia(
    physical_nodal_mass,
    *,
    stiffness_rows,
    damping_rows=None,
    target_increment,
    safety_factor=0.8,
    minimum_nodal_factors=None,
):
    """Plan isotropic nodal inertia from additive *unscaled* operator row bounds.

    Each mapping entry is (nodes, dimension), with stable distinct names and
    nonnegative diagonal majorants of K or C (absolute row sums suffice).
    Operator-derived Loewner diagonal majorants are also admissible. Do not supply
    previously mass-scaled spectral estimates or take maxima across sources.
    Three components share one nodal mass. Existing accepted mass is a lower
    bound; this function never reduces it or mutates a live State. The owning
    VariableScaledInertia separately enforces its added-mass budget and ledger.
    """
    physical = np.asarray(physical_nodal_mass)
    if (
        physical.dtype.kind not in "fiu"
        or physical.ndim != 1
        or not physical.size
        or not np.isfinite(physical).all()
        or np.any(physical <= 0)
    ):
        raise ValueError("Physical nodal masses must be positive finite real values.")
    for value in (target_increment, safety_factor):
        raw = np.asarray(value)
        if (
            raw.ndim != 0
            or raw.dtype.kind not in "fiu"
            or not np.isfinite(raw)
            or raw <= 0
        ):
            raise ValueError("Invalid increment or safety factor.")
    if safety_factor > 1:
        raise ValueError("Safety factor cannot exceed one.")
    groups = [stiffness_rows, {} if damping_rows is None else damping_rows]
    if any(not isinstance(group, Mapping) for group in groups) or not stiffness_rows:
        raise ValueError("Named stiffness row contributions are required.")
    names = [name for group in groups for name in group]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("Operator row contribution names must be nonempty and unique.")
    shape = None
    totals = []
    for group in groups:
        total = None
        for value in group.values():
            row = np.asarray(value)
            if (
                row.dtype.kind not in "fiu"
                or row.ndim != 2
                or row.shape[0] != physical.size
                or row.shape[1] not in (2, 3)
                or not np.isfinite(row).all()
                or np.any(row < 0)
            ):
                raise ValueError(
                    "Operator rows must be finite nonnegative (nodes,dimension)."
                )
            if shape is not None and row.shape != shape:
                raise ValueError("Operator row layouts differ.")
            shape = row.shape
            total = row.astype(float).copy() if total is None else total + row
        totals.append(np.zeros(shape) if total is None else total)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        h = float(target_increment) / float(safety_factor)
        needed = _required_mass(*totals, h)
        numerical = np.maximum(physical, needed)
    if minimum_nodal_factors is not None:
        previous = np.asarray(minimum_nodal_factors)
        if (
            previous.dtype.kind not in "fiu"
            or previous.shape != physical.shape
            or not np.isfinite(previous).all()
            or np.any(previous < 1)
        ):
            raise ValueError(
                "Previous nodal factors must be finite, compatible and at least one."
            )
        numerical = np.maximum(numerical, physical * previous)
    factors = numerical / physical
    if (
        not np.isfinite(numerical).all()
        or not np.isfinite(factors).all()
        or not np.isfinite(h)
        or h == 0
    ):
        raise ValueError("Combined inertia planning overflowed/underflowed.")
    return NodalInertiaPlan(
        factors,
        physical,
        numerical,
        float(target_increment),
        float(safety_factor),
        tuple(groups[0]),
        tuple(groups[1]),
    )
