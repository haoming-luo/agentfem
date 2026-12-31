# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Normal traction on one reference trace and independent segment observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundary_models.contact_trace import ContactTrace
from .boundary_models.rigid import _readonly_array
from .interfaces import _finite_array
from ._observations import _require_unmasked


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_)) or not np.isscalar(value)
            or not np.isfinite(float(value)) or float(value) <= 0):
        raise ValueError(f"{name} must be a finite positive scalar.")
    return float(value)


def _stations(values):
    x = _finite_array(values, name="path_coordinate")
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Provide increasing path coordinates at two or more nodes.")
    return _readonly_array(x)


@dataclass(frozen=True, kw_only=True)
class ExponentialNormalLaw:
    """Reversible normal traction T = peak_traction * z * exp(1-z).

    z is signed opening divided by peak_opening. Unloading retraces the
    same curve, including its compressive branch. There is no irreversible
    damage or element deletion. For a half-model, specify the opening of
    the simulated face at peak traction, not the total two-face jump.
    """

    peak_traction: float
    peak_opening: float

    def __post_init__(self):
        for name in ("peak_traction", "peak_opening"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))

    def traction_at_ratio(self, ratio):
        """Signed traction (stress units) at dimensionless opening."""
        z = _finite_array(ratio, name="opening ratio")
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return self.peak_traction * z * np.exp(1.0 - z)

    def traction(self, opening):
        """Signed traction at dimensional opening."""
        return self.traction_at_ratio(_finite_array(opening, name="opening") / self.peak_opening)

    def summary(self):
        return dict(kind="exponential_normal", peak_traction=self.peak_traction,
                    peak_opening=self.peak_opening, reversible=True)


class P1NormalBoundary:
    """One-sided normal residual on an ordered 2D P1 boundary, per reference thickness.

    Specify one unit opening direction or one per segment, perpendicular
    to the reference edges. The first `start` segments remain traction free.
    The signed gap is n dot u relative to a fixed support. No factor of two,
    rotating normals, contact search or implicit damage history is inferred.
    A replacement law supplies peak_opening and traction_at_ratio(z) in
    stress units. Block DOFs address interleaved x,y components on one rank.
    """

    @classmethod
    def from_region(cls, on, *, field, origin, direction, start_distance=0.,
                    tolerance=1e-12, **options):
        """Bind a straight trace to a blocked P1 vector field, starting at an existing node."""
        from numbers import Real
        from .spaces import InputNodeMap
        if any(isinstance(value, bool) or not isinstance(value, Real)
               or not np.isfinite(value) or value < 0 for value in (start_distance, tolerance)):
            raise ValueError("Start distance and tolerance must be finite nonnegative real scalars.")
        space = field.space
        if space.mesh is not on.domain or space.dofmap.index_map_bs != 2:
            raise ValueError("Use the selected mesh and a two-component field.")
        ids, xy, s = on.straight_path(origin=origin, direction=direction, tolerance=tolerance)
        matches = np.flatnonzero(abs(s-start_distance) <= tolerance)
        if matches.size != 1:
            raise ValueError("Start distance must select a unique path node.")
        trace = cls(coordinates=xy, block_dofs=InputNodeMap(space, ids).blocks,
                    start=int(matches[0]), path_coordinate=s, **options)
        trace.input_nodes = _readonly_array(ids, dtype=np.int64)
        return trace

    def __init__(self, *, coordinates, block_dofs, law, normal, quadrature_order=2,
                 start=0, path_coordinate=None, thickness=1.0):
        x = _finite_array(coordinates, name="coordinates")
        if x.ndim != 2 or x.shape[1] != 2 or len(x) < 2:
            raise ValueError("Expected an ordered (nodes, 2) boundary.")
        blocks = np.asarray(block_dofs)
        if (blocks.shape != (len(x),) or blocks.dtype.kind not in "iu"
                or blocks.min() < 0 or int(blocks.max()) > np.iinfo(np.int64).max
                or len(np.unique(blocks)) != len(blocks)):
            raise ValueError("Each path node needs a distinct nonnegative integer block DOF.")
        for name, value in (("start", start), ("quadrature_order", quadrature_order)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer.")
        if not 0 <= start < len(x)-1 or quadrature_order < 1:
            raise ValueError("Need at least one active segment and a positive Gauss order.")
        self.start = int(start)
        self.law = law
        _positive(law.peak_opening, "peak_opening")
        if not callable(getattr(law, "traction_at_ratio", None)):
            raise TypeError("A normal law must provide traction_at_ratio(z).")
        edges = np.diff(x, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("Each segment needs positive finite reference length.")
        if path_coordinate is None:
            path_coordinate = np.r_[0.0, lengths.cumsum()]
        self.stations = _stations(path_coordinate)
        if len(self.stations) != len(x):
            raise ValueError("Provide one path coordinate per node.")
        normals = _finite_array(normal, name="normal")
        if normals.shape == (2,):
            normals = np.broadcast_to(normals, edges.shape)
        if (normals.shape != edges.shape
                or np.any(abs(np.linalg.norm(normals, axis=1)-1) > 1e-10)
                or np.any(abs((normals*edges).sum(axis=1)) > 1e-10*lengths)):
            raise ValueError("Require one perpendicular unit normal per segment.")
        self._normals = _readonly_array(normals)
        self._blocks = _readonly_array(blocks, dtype=np.int64)
        self._size = 2*(int(self._blocks.max())+1)
        self.thickness = _positive(thickness, "thickness")

        g, w = np.polynomial.legendre.leggauss(quadrature_order)
        N = np.column_stack((1-g, 1+g))/2
        nodes = np.column_stack((blocks[:-1], blocks[1:]))[self.start:]
        # Use the same stable, positive, partition-of-unity trace as contact;
        # no fabricated opposing facet is needed for a one-sided boundary.
        self.trace = ContactTrace(
            point_ids=np.arange(len(nodes)*len(g)),
            node_ids=np.repeat(nodes, len(g), axis=0),
            shape_values=np.tile(N, (len(nodes), 1)),
            weights=(lengths[self.start:, None]*w*self.thickness/2).ravel(),
            source="one_sided_p1_normal",
        )
        self._N = self.trace.shape_values[:len(g)]
        self._weights = self.trace.weights.reshape(len(nodes), len(g))

    def _ratios(self, displacement):
        u = np.asarray(displacement)
        if u.ndim != 1 or u.size % 2 or u.size < self._size or u.dtype.kind not in "iuf":
            raise ValueError("Expected a flat 2D displacement vector covering the boundary.")
        v = _finite_array(u.reshape(-1, 2)[self._blocks], name="boundary displacement")
        left = (v[:-1]*self._normals).sum(axis=1)
        right = (v[1:]*self._normals).sum(axis=1)
        return np.column_stack((left, right))/self.law.peak_opening

    def _tractions(self, ratios):
        traction = _finite_array(self.law.traction_at_ratio(ratios), name="traction")
        if traction.shape != ratios.shape:
            raise ValueError("Require one traction per opening.")
        return traction

    def add_to_vector(self, vector, displacement):
        """Add the internal residual in place; return signed Gauss openings in length units."""
        if (not isinstance(vector, np.ndarray) or vector.dtype.kind != "f"
                or vector.shape != np.shape(displacement) or not vector.flags.writeable
                or np.shares_memory(vector, np.asarray(displacement))):
            raise ValueError("Require a distinct writable floating residual matching displacement.")
        z = self._ratios(displacement)[self.start:]
        gp = z[:, :1]*self._N[:, 0] + z[:, 1:]*self._N[:, 1]
        block = self._blocks[self.start:]
        with np.errstate(over="raise", invalid="raise"):
            opening = gp*self.law.peak_opening
            forces = (self._weights*self._tractions(gp)) @ self._N
            # Unique blocks, two additions per interior node. Stage the
            # update so a failed quadrature evaluation cannot spoil the vector.
            residual = vector.reshape(-1, 2)
            local = residual[block]
            n = self._normals[self.start:]
            local[:-1] += forces[:, :1]*n
            local[1:] += forces[:, 1:]*n
            if not np.isfinite(local).all():
                raise FloatingPointError("Nonfinite normal boundary residual.")
            residual[block] = local
        return opening

    def sample(self, displacement):
        """Midpoint openings and tractions on all segments, not Gauss-point averages."""
        z = self._ratios(displacement).mean(axis=1)
        traction = np.zeros_like(z)
        traction[self.start:] = self._tractions(z[self.start:])
        return z*self.law.peak_opening, traction

    def summary(self):
        law = self.law.summary() if hasattr(self.law, "summary") else type(self.law).__name__
        return dict(kind="p1_normal_boundary", law=law, trace=self.trace.summary(),
                    opening="one_sided", thickness=self.thickness, free_segments=self.start,
                    active_segments=len(self._weights), quadrature_order=len(self._N))


class SegmentArrival:
    """First threshold hit per ordered segment, independently of the traction law.

    Any sampled point reaching threshold marks the segment's right station.
    This is an accepted-step observation, not an interpolated tip, failure
    criterion or constitutive state. The initial front is the first station.
    """

    def __init__(self, path_coordinate, *, threshold):
        self.stations = _stations(path_coordinate)
        self._threshold = _positive(threshold, "threshold")
        self._first = np.full(len(self.stations)-1, -1, dtype=np.int64)
        self._step = -1
        self._complete = True
        self._trial = None

    @property
    def threshold(self):
        return self._threshold

    @property
    def first_step(self):
        """Accepted step indices; -1 denotes segments not yet reached."""
        return self._first.copy()

    @property
    def farthest(self):
        """Most distant station reached, including disconnected events."""
        hits = np.flatnonzero(self._first >= 0)
        return float(self.stations[hits[-1]+1 if hits.size else 0])

    @property
    def connected(self):
        """End of the continuous sequence of hits from the start of the path."""
        gaps = np.flatnonzero(self._first < 0)
        return float(self.stations[gaps[0] if gaps.size else -1])

    def begin(self, values, *, step):
        """Stage a fresh trial from accepted state; invalidate any earlier trial."""
        self._trial = None
        if (isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer))
                or not self._step < int(step) <= np.iinfo(np.int64).max):
            raise ValueError("Require a nonnegative step strictly after the accepted step.")
        _require_unmasked(values, label="segment measurements", dense_only=True)
        if np.asarray(values).dtype.kind not in "iuf":
            raise ValueError("Segment measurements must be real and unmasked.")
        v = _finite_array(values, name="segment measurements")
        if v.ndim not in (1, 2) or not v.size or len(v) != len(self._first):
            raise ValueError("Expected one value or a row of point values per segment.")
        hit = (v.reshape(len(self._first), -1) >= self.threshold).any(axis=1)
        self._trial = (int(step), hit & (self._first < 0))

    def commit(self):
        """Accept the staged observations, without ever erasing an earlier arrival."""
        if self._trial is None:
            raise RuntimeError("No valid segment trial to commit.")
        step, hit = self._trial
        # Initial observations are optional. Never fill missing accepted increments.
        self._complete &= step <= max(1, self._step + 1)
        self._step = step
        self._first[hit] = self._step
        self._trial = None

    def rollback(self):
        """Discard the trial without touching accepted observations."""
        self._trial = None

    def update(self, values, *, step):
        """Record a sampled field at an already accepted step."""
        self.begin(values, step=step)
        self.commit()

    def connected_history(self, times, *, name="connected", unit=None, time_unit="s"):
        """Recover the continuous prefix at each accepted time, independent of file stride.

        Index zero is the initial state. Supply the full clock indexed by the
        recorded step numbers. A disconnected hit joins only when the gap closes.
        """
        from .results.core import HistoryResult

        _require_unmasked(times, label="accepted times", dense_only=True)
        if np.asarray(times).dtype.kind not in "iuf":
            raise ValueError("Accepted times must be real and unmasked.")
        t = _finite_array(times, name="accepted times")
        if (not self._complete or self._step < 0 or t.shape != (self._step + 1,)
                or self._trial is not None):
            raise ValueError("Use the complete clock through the last committed observation.")
        arrivals = np.maximum.accumulate(np.where(self._first < 0, len(t), self._first))
        count = np.searchsorted(arrivals, np.arange(len(t)), side="right")
        return HistoryResult(name=name, abscissa=t, values=self.stations[count],
                             unit=unit, abscissa_unit=time_unit)
