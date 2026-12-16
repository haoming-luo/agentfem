# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Conservative outside-to-outside gap guard, not continuous collision detection.

For a linearly interpolated point and valid Q1 solid boundary, relative path
speed is bounded by point travel plus maximum facet-node travel. If a path
touches the solid, its two positive endpoint distances sum to at most that
bound. Reject unresolved paths instead of accepting a possible tunnel.
Self-intersecting/inverting surfaces and curved temporal trajectories are not
certified here. Negative/zero endpoint gaps require the ordinary contact law.
"""

import numpy as np


class ContactPathResolutionError(ValueError):
    """A discrete increment cannot resolve its swept contact path."""

    def __init__(self, indices):
        self.diagnostic = {
            "code": "contact_path_unresolved",
            "query_indices": tuple(int(i) for i in indices),
            "retry": "reduce_increment",
        }
        super().__init__(
            "Potential missed contact crossing: outside endpoints do not "
            "resolve the swept path; reduce the increment or use a "
            "validated continuous-contact procedure."
        )


def outside_gap_lower_bounds(gaps_old, secondary_increment, primary_increment):
    """Distance lower bounds for a closed boundary under linear nodal motion.

    An initially positive signed distance can decrease by at most relative
    point travel plus maximum boundary-node travel (Q1 has convex weights).
    Positive returned values certify separation THROUGH the increment, not
    exact endpoint distances. Nonpositive bounds request fresh narrow phase.
    """
    motion = _PathMotion(secondary_increment, primary_increment)
    return motion.lower_bounds(gaps_old)


def unresolved_outside_paths(
    gaps_old, gaps_new, secondary_increment, primary_increment
):
    motion = _PathMotion(secondary_increment, primary_increment)
    return motion.unresolved(gaps_old, gaps_new)


def _norm3(rows):
    """Vectorize over points, preserving the three-term binary64 sum."""
    if rows.dtype != np.float64:
        return np.linalg.norm(rows, axis=1)
    x, y, z = rows.T
    return np.sqrt(x*x + y*y + z*z)


class _PathMotion:
    """One linear increment, shared by screening and the final crossing check."""

    def __init__(self, secondary, primary, *, _kernel=None):
        self.regionally_clear = None
        secondary, primary = np.asarray(secondary), np.asarray(primary)
        if any(np.iscomplexobj(x) or not np.isfinite(x).all() for x in (secondary, primary)):
            raise ValueError("Contact path guard requires finite real geometry.")
        if (secondary.ndim != 2 or secondary.shape[1] != 3 or primary.ndim != 2
                or primary.shape[1] != 3 or not len(primary)):
            raise ValueError("Contact path guard geometry layout differs.")
        translation = primary.mean(axis=0)
        if _kernel is not None:
            result = _kernel(secondary, primary, translation)
            if result is not None:
                self.travel, self.scale = result
                return
        self.travel = _norm3(secondary - translation) + _norm3(primary - translation).max()
        x, y, z = secondary.T
        secondary_scale = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z))
        self.scale = np.maximum(np.max(np.abs(primary)), secondary_scale)

    def _gaps(self, values):
        gaps = np.asarray(values)
        if np.iscomplexobj(gaps) or not np.isfinite(gaps).all():
            raise ValueError("Contact path guard requires finite real geometry.")
        if gaps.shape != self.travel.shape:
            raise ValueError("Contact path guard geometry layout differs.")
        return gaps

    def lower_bounds(self, gaps_old):
        gaps = self._gaps(gaps_old)
        scale = np.maximum(np.maximum(np.abs(gaps), self.travel), self.scale)
        lower = gaps - self.travel - 128 * np.finfo(float).eps * scale
        if not np.isfinite(lower).all():
            raise ValueError("Contact separation bound overflowed.")
        return lower

    def unresolved(self, gaps_old, gaps_new):
        old, new = self._gaps(gaps_old), self._gaps(gaps_new)
        pad = 128 * np.finfo(float).eps * np.maximum(self.travel, old + new)
        pending = (old > 0) & (new > 0) & (self.travel + pad >= old + new)
        if self.regionally_clear is not None:
            pending[self.regionally_clear] = False
        return pending


class AnchoredSeparationBounds:
    """Disposable closed-surface certificate, not physical contact history.

    Q1 convex weights bound surface travel by vertex travel. With a common
    translation removed, point travel plus maximum vertex travel is convex
    along a linear increment. Its maximum is therefore at an endpoint.
    Both endpoints are measured from one immutable certified anchor, not by
    summing travel over old oscillations. Positive minima certify the current
    whole segment; no force, normal or projection is reused by this object.
    Valid non-self-intersecting closed surfaces remain a prerequisite.
    """

    def __init__(self, gaps, secondary, primary):
        from ._resident_field_records import _freeze
        # Reuse shape/finite admission before storing the immutable certificate.
        outside_gap_lower_bounds(gaps, np.zeros_like(secondary), np.zeros_like(primary))
        self.gaps = _freeze(np.asarray(gaps))
        self.secondary = _freeze(np.asarray(secondary))
        self.primary = _freeze(np.asarray(primary))

    def bounds(self, old_secondary, old_primary, new_secondary, new_primary):
        old = outside_gap_lower_bounds(self.gaps,
            np.asarray(old_secondary)-self.secondary, np.asarray(old_primary)-self.primary)
        new = outside_gap_lower_bounds(self.gaps,
            np.asarray(new_secondary)-self.secondary, np.asarray(new_primary)-self.primary)
        return np.minimum(old, new)
