# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded resident nodal contact with moving, oriented open patches."""

import numpy as np

from ._triangle_arrays import dot, plane_projection
from .contact_response import _normal_response, _penalty_values


def _candidates(points, patches, motion):
    """Conservative shortlist for displacement norms <= motion on both sides."""
    from scipy.spatial import cKDTree

    centers = patches.mean(axis=1)
    radius = np.linalg.norm(patches - centers[:, None], axis=2).max()
    tree = cKDTree(centers)
    # Nearest reference centroid supplies an upper bound plus 2*motion.
    # Any rival can also approach by 2*motion. Include its bounding radius.
    scale = max(1., np.abs(patches).max(), np.abs(points).max(), radius, motion)
    limit = tree.query(points)[0] + 4 * motion + 128 * np.finfo(float).eps * scale
    counts = tree.query_ball_point(points, limit + radius, return_length=True)
    if counts.max() > 512:
        raise ValueError("Contact neighborhood too dense for bounded search.")
    lo, hi = patches.min(axis=1), patches.max(axis=1)
    lists = tree.query_ball_point(points, limit + radius, return_sorted=True)
    owner = np.repeat(np.arange(len(points)), counts)
    ids = np.concatenate(lists)
    delta = np.maximum(0., np.maximum(lo[ids] - points[owner], points[owner] - hi[ids]))
    keep = dot(delta, delta) <= limit[owner]**2
    owner, ids = owner[keep], ids[keep]
    counts = np.bincount(owner, minlength=len(points))
    if not counts.min() or counts.max() > 64:
        kind = "triangle" if patches.shape[1] == 3 else "Q1"
        raise ValueError(f"Need 1..64 conservative {kind} candidates per query.")
    slot = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
    selected = np.zeros((len(points), counts.max()), dtype=np.int64)
    selected[owner, slot] = ids
    return selected, np.arange(counts.max()) < counts[:, None]


class _MovingPlan:
    """One fixed shortlist and incidence order for the entire motion budget."""

    _search = staticmethod(_candidates)

    def __init__(self, xp, upload, xyz, query, faces, penalty, motion, *, bound):
        query, faces = np.asarray(query), np.asarray(faces)
        if (query.ndim != 1 or faces.ndim != 2 or faces.shape[1] not in self.widths
                or any(not len(a) or a.dtype.kind not in 'iu' or a.min() < 0
                       or a.max() >= len(xyz) for a in (query, faces))
                or np.intersect1d(query, faces).size or len(np.unique(query)) != len(query)
                or not np.isscalar(motion) or not np.isreal(motion)
                or not np.isfinite(motion) or motion <= 0.):
            raise ValueError("Invalid contact connectivity or motion bound.")
        patches = xyz[faces]
        self.check_reference(patches)
        ids, valid = self._search(xyz[query], patches, motion)
        self.xp, self.motion = xp, motion
        stiffness = _penalty_values(penalty, len(query))
        # Lump a worst-case spring onto every potential incident node. A real
        # projection only uses one face with weights in [0, 1] summing to one.
        # The composite owns one mesh-sized bound, even when many tools
        # touch the same nodes. Queries are distinct within one pair.
        bound[query] += stiffness
        np.add.at(bound, faces[ids[valid]], stiffness[np.nonzero(valid)[0], None])
        self.penalty = upload(stiffness)
        self.query, self.faces = upload(query.astype(np.int64)), upload(faces[ids].astype(np.int64))
        self.valid = upload(valid)
        self.incidence = np.concatenate((query, faces[ids].ravel())).astype(np.int64)


class MovingFaces(_MovingPlan):
    """Legacy triangle interiors. Reject edges, ambiguous choices or lost coverage."""

    widths = (3,)

    def __init__(self, xp, upload, xyz, query, faces, penalty, motion):
        self.stiffness_bound = np.zeros(len(xyz))
        super().__init__(xp, upload, xyz, query, faces, penalty, motion, bound=self.stiffness_bound)
        self.pad = 256 * np.finfo(float).eps * max(1., np.abs(xyz).max(), motion)

    @staticmethod
    def check_reference(tri):
        edge = tri[:, 1:] - tri[:, :1]
        area = np.linalg.norm(np.cross(edge[:, 0], edge[:, 1]), axis=1)
        if (area <= 128*np.finfo(float).eps * dot(edge, edge).max(axis=1)).any():
            raise ValueError("Degenerate reference contact surface.")

    def evaluate(self, positions):
        xp = self.xp
        x, tri = positions[self.query][:, None, :], positions[self.faces]
        bary, normal, area2 = plane_projection(xp, x, tri)
        a, b, c = (tri[:, :, i] for i in range(3))
        width2 = xp.maximum(dot(a-b, a-b), xp.maximum(dot(b-c, b-c), dot(c-a, c-a)))
        altitude2 = area2 / xp.where(width2 > 0., width2, 1.)
        height = xp.sqrt(xp.where(area2 > 0., area2, 1.))
        normal = normal / height[..., None]
        gap = dot(x-a, normal)
        minimum = xp.amin(bary, axis=-1)
        interior = (minimum > 0.) & (minimum**2 * altitude2 > self.pad**2)
        # An exterior projection is at least |lambda_min| * min_altitude
        # from the triangle in its plane. Accept only a provably unique face.
        lower = gap**2 + minimum.clip(None, 0.)**2 * altitude2
        best = xp.amin(xp.where(self.valid & interior, gap**2, float("inf")), axis=1)
        near = self.valid & (lower <= (xp.sqrt(best[:, None]) + self.pad)**2)
        ok = ((near.sum(axis=1) == 1) & xp.isfinite(best)).all()
        ok = ok & ((~self.valid) | ((altitude2 > self.pad**2) & xp.isfinite(lower))).all()
        chosen = (near & interior)[..., None]
        gaps = (gap * chosen[..., 0]).sum(axis=1)
        _, pressure, energy = _normal_response(gaps, self.penalty)
        # Residual sign. Barycentric transfer conserves both force and moment.
        reaction = pressure[:, None] * (normal * chosen).sum(axis=1)
        on_faces = (bary * chosen)[..., None] * reaction[:, None, None, :]
        return -reaction, on_faces.reshape(-1, 3), gaps, energy, ok


def _sweep_clear(xp, x0, x1, f0, f1, normal, distance, pad, old_normal, same, nearest, quad=None):
    """Sufficient conditions excluding a linear swept intersection per patch.

    A crossing would supply *one* convex set of weights at which the two
    endpoint distances sum to at most the largest relative vertex travel.
    Alternatively, use the two endpoint normals to propose an axis varying
    linearly in time. The dot product with every relative vertex trajectory
    is quadratic. Strictly positive Bernstein coefficients throughout the
    control net exclude zero for every time and all convex patch weights.
    """
    r0, r1 = x0[..., None, :] - f0, x1[..., None, :] - f1
    dr = r1 - r0
    travel = xp.sqrt(xp.amax(dot(dr, dr), axis=-1))
    start = old_normal[..., None, :]
    end = normal[..., None, :]
    middle = .5 * (dot(r0, end) + dot(r1, start))
    side = xp.amin(xp.minimum(middle, xp.minimum(dot(r0, start), dot(r1, end))), axis=-1)
    clear = (distance > travel + pad) | (side > pad)
    # At first touch, interpolation can leave an endpoint a few ulps
    # above the surface. Accept this only on the same certified feature
    # when the entire swept Bernstein net stays on the admissible side
    # within local roundoff. Keep the raw gap and penalty unchanged.
    scale2 = xp.amax(xp.maximum(dot(r0, r0), dot(r1, r1)), axis=-1)
    ulps = (32 * np.finfo(float).eps) * xp.sqrt(scale2)
    touch = same & (nearest <= ulps) & (dot(start, end)[..., 0] > 0.)
    clear = clear | (touch & (side >= -ulps))
    if quad is None:
        return clear

    # A warped face can wrap around the tangent plane even at a positive
    # gap. At a putative crossing, BOTH endpoint relative vectors at the
    # crossing coordinate have length <= travel. Thus the physical chord
    # from either endpoint's projection has length <= travel + distance
    # (distance is the sum at both ends). Bound its departure from the
    # tangent plane, then rotate the old normal onto the new one. Positive
    # components on that common axis cannot interpolate through zero.
    curvature, gap = quad
    turn = normal - old_normal
    tilt = xp.sqrt(dot(turn, turn)) * travel
    departure = curvature * (travel + distance + pad)**2
    return clear | (same & (gap > departure + tilt + pad))


class _Pair(_MovingPlan):
    widths = (3, 4)

    def __init__(self, xp, upload, xyz, query, faces, penalty, motion, search_radius,
                 bound, item, damping_bound):
        from . import _resident_friction, _resident_projection

        self.geometry = _resident_projection
        self.sliding = _resident_friction.sliding
        self.friction, self.slip_speed = _resident_friction.parameters(item)
        self.search_radius = search_radius
        # Tensor conversion on the CPU may share the input's storage.
        super().__init__(xp, upload, xyz, query, faces, np.copy(penalty), motion, bound=bound)
        # Include even the omitted faces. Otherwise an unobserved node
        # could invalidate the shortlist by entering the search region.
        nodes = np.union1d(query, faces).astype(np.int64)
        self.nodes, self.reference = upload(nodes), upload(xyz[nodes])
        if self.friction:
            upper = self._upper if search_radius is None else np.minimum(search_radius, self._upper)
            _resident_friction.add_bound(damping_bound, query, self.incidence, self.friction,
                                         self.slip_speed, _penalty_values(penalty, len(query)), upper)
        del self._upper

    def _search(self, points, patches, motion):
        from ._resident_search import candidates

        ids, valid, self._upper, self.search_stats = candidates(points, patches, motion)
        return ids, valid

    def check_reference(self, patches):
        if not self.geometry.regular(np, patches).all():
            raise ValueError("Degenerate or folded reference contact surface.")

    def _closest(self, positions):
        xp = self.xp
        displacement = positions[self.nodes] - self.reference
        ok = (dot(displacement, displacement) <= self.motion**2).all()
        x, face = positions[self.query][:, None, :], positions[self.faces]
        weights, normal, dist, gap, aligned, pad, certified = self.geometry.project(xp, x, face)
        eligible = self.valid & certified
        best = xp.amin(xp.where(eligible, dist, float("inf")), axis=1, keepdims=True)
        ok = ok & xp.isfinite(best).all()
        if self.search_radius is not None:
            # The open-patch contract limits Euclidean distance, including
            # the tangential component of a separated edge projection.
            ok = ok & (best <= self.search_radius).all()
        # No extrapolation on a failed projection. Only an independent
        # enclosing box may exclude an unresolved rival.
        delta = xp.maximum(xp.amin(face, axis=-2) - x, x - xp.amax(face, axis=-2)).clip(0., None)
        margin = 8 * xp.amax(xp.where(self.valid, pad, 0.), axis=1, keepdims=True)
        box_distance = xp.sqrt(dot(delta, delta))
        remote = box_distance > best + margin
        ok = ok & (~self.valid | certified | remote).all()
        nearest = eligible & (dist == best)
        first = nearest & (nearest.cumsum(axis=1) == 1)
        active_weights = xp.where(first[..., None], weights, 0.)
        direction = xp.where(first[..., None], normal, 0.).sum(axis=1)
        if face.shape[1] > 1:
            # Equal distance alone does not identify a shared edge. Require
            # the same oriented normal and the same global nodal stencil.
            labels = (self.faces * first[..., None]).sum(axis=1)
            match = self.faces[..., None] == labels[:, None, None, :]
            shared = (match * active_weights.sum(axis=1)[:, None, None, :]).sum(axis=-1)
            tolerance = 512 * np.finfo(float).eps
            same = ((abs(shared - weights) <= tolerance).all(axis=-1)
                    & (abs(normal - direction[:, None]) <= tolerance).all(axis=-1))
            near = eligible & (dist <= best + margin)
            ok = ok & (~near | first | same).all()
        # A negative off-normal edge force would create a spurious moment.
        ok = ok & (~first | aligned | (gap > pad)).all()
        gaps = xp.where(first, gap, 0.).sum(axis=1)
        lower = xp.where(certified, dist, box_distance)
        return x, face, active_weights, direction, gaps, lower, margin, ok

    def response(self, current, previous, dt, diagnostics):
        xp = self.xp
        x, face, weights, normal, gaps, lower, margin, ok = current
        if previous is None:
            ok = ok & (~self.valid | self.geometry.regular(xp, face)).all()
        else:
            (old_x, old_face, old_weights, old_normal, old_gaps,
             old_lower, old_margin, valid) = previous
            regular, curvature = self.geometry.chart_bounds(xp, face, old_face)
            same = (weights.sum(axis=-1) > .5) & (old_weights.sum(axis=-1) > .5)
            quad = None if curvature is None else (curvature, xp.minimum(gaps, old_gaps)[:, None])
            clear = _sweep_clear(xp, old_x, x, old_face, face, normal[:, None, :],
                                 lower + old_lower, margin + old_margin, old_normal[:, None, :],
                                 same, xp.minimum(lower, old_lower), quad)
            outside = (gaps > 0.) & (old_gaps > 0.)
            ok = ok & valid & (~self.valid | (regular & (~outside[:, None] | clear))).all()
        _, pressure, energy = _normal_response(gaps, self.penalty)
        reaction = pressure[:, None] * normal
        if self.friction and previous is not None:
            force, slip, loss, couple, valid = self.sliding(
                xp, x, old_x, face, old_face, weights, normal, gaps, pressure,
                self.friction, self.slip_speed * dt)
            reaction = reaction + force
            ok = ok & valid
        else:
            if self.friction:
                # A static preflight is meaningful only before compression.
                ok = ok & (gaps >= 0.).all()
            if diagnostics:
                force, slip, loss = xp.zeros_like(reaction), xp.zeros_like(reaction), xp.zeros_like(gaps)
        primary = weights[..., None] * reaction[:, None, None, :]
        if self.friction and previous is not None:
            primary = primary + couple
        ok = ok & xp.isfinite(reaction).all() & xp.isfinite(energy).all()
        result = (-reaction, primary.reshape(-1, 3), gaps, energy, ok)
        return result + (force, slip, loss) if diagnostics else result


def _identity_field(digest, array, dtype):
    value = np.asarray(array, dtype=dtype)
    digest.update(np.asarray((value.ndim, *value.shape), dtype="<i8").tobytes())
    digest.update(value.tobytes())


class _Interactions:
    """Independent additive contributions, including repeated secondary nodes."""

    def __init__(self, xp, upload, xyz, interactions):
        import hashlib

        self.xp, self.shape = xp, xyz.shape
        self._graph_endpoint = None
        digest = hashlib.sha256(b"agentfem.resident-open-contact.v2")
        _identity_field(digest, xyz, "<f8")
        queries, primary, pairs = [], [], []
        self.motion = float("inf")
        self.stiffness_bound = np.zeros(len(xyz))
        self.damping_bound = np.zeros(len(xyz))
        required = {"query", "faces", "motion", "penalty"}
        for item in interactions:
            if (not isinstance(item, dict)
                    or item.keys() - {"search_radius", "friction", "slip_speed"} != required):
                raise ValueError("Contact interaction requires query, faces, motion and penalty.")
            query, faces = np.asarray(item["query"]), np.asarray(item["faces"])
            motion, penalty = item["motion"], item["penalty"]
            if (np.ndim(motion) or np.asarray(motion).dtype.kind not in "iuf"
                    or np.asarray(penalty).dtype.kind not in "iuf" or np.ndim(penalty) > 1):
                raise ValueError("Expected real contact motion and penalty values.")
            motion = float(motion)
            if motion > np.sqrt(np.finfo(float).max):
                raise ValueError("Contact motion exceeds the finite squared-distance range.")
            radius = item.get("search_radius")
            if "search_radius" in item:
                if (np.ndim(radius) or np.asarray(radius).dtype.kind not in "iuf"
                        or not np.isfinite(float(radius)) or float(radius) <= 0.):
                    raise ValueError("Expected a positive finite contact search radius.")
                radius = float(radius)
            pair = _Pair(xp, upload, xyz, query, faces, penalty, motion, radius,
                         self.stiffness_bound, item, self.damping_bound)
            pairs.append(pair)
            queries.append(pair.incidence[:len(query)])
            primary.append(pair.incidence[len(query):])
            self.motion = min(self.motion, motion)
            _identity_field(digest, query, "<i8")
            _identity_field(digest, faces, "<i8")
            _identity_field(digest, _penalty_values(penalty, len(query)), "<f8")
            _identity_field(digest, motion, "<f8")
            _identity_field(digest, radius if radius is not None else np.inf, "<f8")
            _identity_field(digest, [pair.friction, pair.slip_speed or 0.], "<f8")
        if not np.isfinite(self.stiffness_bound).all():
            raise ValueError("Nonfinite contact stiffness.")
        if not np.isfinite(self.damping_bound).all():
            raise ValueError("Nonfinite contact damping.")
        self.pairs = tuple(pairs)
        self.has_friction = any(p.friction for p in pairs)
        self.search_stats = dict(method="radius_stratified_kdtree", pairs=len(pairs))
        for key in ("queries", "faces", "all_pairs", "bins", "broad_candidates",
                    "candidates", "padded_candidates"):
            self.search_stats[key] = sum(p.search_stats[key] for p in pairs)
        self.search_stats["max_candidates"] = max((p.search_stats["max_candidates"] for p in pairs), default=0)
        self.identity = digest.hexdigest()
        if len(pairs) == 1:
            self.query, self.incidence = pairs[0].query, pairs[0].incidence
        else:
            secondary = np.concatenate(queries) if pairs else np.empty(0, dtype=np.int64)
            self.query = upload(secondary)
            self.incidence = np.concatenate((secondary, *primary))

    def _check_increment(self, dt):
        if self.has_friction:
            if (isinstance(dt, bool) or not isinstance(dt, (int, float, np.integer, np.floating))
                    or not np.isfinite(dt) or dt <= 0.):
                raise ValueError("Sliding friction requires a positive finite time increment.")
            dt = float(dt)
            for pair in self.pairs:
                if pair.friction and not 0. < dt * pair.slip_speed < float("inf"):
                    raise ValueError("Invalid friction regularization length.")
        return dt

    def _project(self, positions):
        return tuple(pair._closest(positions) for pair in self.pairs)

    def _response(self, current, previous, dt, diagnostics):
        if len(self.pairs) == 1:
            return self.pairs[0].response(current[0], previous[0], dt, diagnostics)
        xp = self.xp
        results = (pair.response(end, start, dt, diagnostics)
                   for pair, end, start in zip(self.pairs, current, previous, strict=True))
        return tuple(xp.stack(parts).all() if i == 4 else xp.concatenate(parts)
                     for i, parts in enumerate(zip(*results, strict=True)))

    def window(self, initial, dt, *, capture):
        """Project each endpoint once on a consecutive trajectory.

        Gathered faces and points are independent of the rolling nodal banks.
        Seed from the accepted configuration even on retries and graph hits.
        Only the storage addresses survive a window, never the validity of a
        projection. Both capture slots execute serially on this operator.
        """
        dt = self._check_increment(dt)
        previous = self._project(initial)
        if capture:
            if self._graph_endpoint is None:
                self._graph_endpoint = previous
            else:
                _copy_endpoint(self._graph_endpoint, previous)
                previous = self._graph_endpoint

        def advance(positions):
            nonlocal previous
            current = self._project(positions)
            result = self._response(current, previous, dt, self.has_friction)
            if capture:
                # Recorded in the graph after the sweep and friction reads.
                _copy_endpoint(previous, current)
            else:
                previous = current
            return result

        return advance

    def evaluate(self, positions, previous=None, dt=None, *, diagnostics=False):
        """No state writes, host reads or data-dependent shapes inside a trial.

        With diagnostics append the physical tangential secondary force,
        co-rotated slip increment and positive dissipated energy per query.
        Open or frictionless points contribute zero to these quantities.
        """
        xp = self.xp
        if previous is not None:
            dt = self._check_increment(dt)
        for values in (positions, previous):
            if values is not None and (values.shape != self.shape or values.dtype != xp.float64):
                raise ValueError("Expected FP64 contact positions in the original nodal layout.")
        if not self.pairs:
            empty = positions[:0]
            result = (empty, empty, empty[:, 0], empty[:, 0], xp.isfinite(empty).all())
            return result + (empty, empty, empty[:, 0]) if diagnostics else result
        start = (None,) * len(self.pairs) if previous is None else self._project(previous)
        return self._response(self._project(positions), start, dt, diagnostics)


def _copy_endpoint(target, source):
    for old, new in zip(target, source, strict=True):
        for dest, value in zip(old, new, strict=True):
            dest.copy_(value)


def bind_contact(xp, upload, xyz, interactions):
    """Bind zero or more moving open-surface penalty interactions.

    Each dictionary has unique secondary node indices in query, oriented
    primary faces (triangles or cyclic Q1 [00,10,11,01]), positive nodal
    penalty stiffness and a common displacement norm bound motion. Optional
    search_radius bounds the Euclidean closest distance at each endpoint.
    Positive friction enables sliding with tanh(speed/slip_speed) saturation.
    Supply previous positions and dt on each increment. No stick history.
    The dimensionless couple arm |gap| sqrt(sum |grad N|²) may not exceed 1.
    Distinct pairs may share nodes. The returned incidence lists all secondary
    rows before all primary rows in interaction order.

    Retain at most 64 candidates per query. Resolve a seam only with matching
    normals and global interpolation weights. Active off-normal features
    require a normal-cone formulation and reject here.

    Supply previous positions to evaluate for a linear outside-to-outside
    crossing guard. When both endpoint gaps are positive, every candidate
    must pass a relative-motion or separating-axis test. Nonpositive
    endpoints use the discrete penalty law.
    No solid inside classification, self-contact or impact-time localization.
    A false flag requires discarding the entire trial.
    """
    if np.asarray(xyz).dtype.kind not in "iuf":
        raise ValueError("Expected real contact geometry.")
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D contact coordinates.")
    return _Interactions(xp, upload, xyz, interactions)
