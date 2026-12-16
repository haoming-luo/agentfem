# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private Q1 geometry kernels; no interface integration admission.

Basix owns interpolation. This adapter batches geometric inversion for boundary
queries, preserving all four parent nodes. On-surface inversion and bounded
interior normal projection are distinct; global closest search and curved
intersection integration remain separate.
"""

from functools import lru_cache

import basix
import numpy as np

# Match Polynomial.roots, including the companion orientation used in
# NumPy through 2.2. Reversing it preserves exact roots but not rounding.
_ROTATED_COMPANION = np.lib.NumpyVersion(np.__version__) < "2.3.0"


def _projection_roots(equation):
    """Avoid cancellation of a tiny root beside a huge quadratic root.

    Nearly affine Q1 patches often reduce to this case. Obtain the smaller
    root from the root product rather than subtracting nearly equal numbers
    (Kahan's quadratic formula). Physical stationarity checks still follow.
    Higher degrees retain the existing companion solver. An array is a
    batch of full-degree quintics with the leading terms already checked.
    """
    if isinstance(equation, np.ndarray):
        companion = np.zeros((len(equation), 5, 5))
        companion[:, 1:, :4] = np.eye(4)
        companion[:, :, -1] -= equation[:, :5] / equation[:, 5:]
        if _ROTATED_COMPANION:
            companion = companion[:, ::-1, ::-1]
        roots = np.linalg.eigvals(companion)
        roots.sort(axis=1)
        return roots
    if equation.degree() != 2:
        return equation.roots()
    c, b, a = equation.coef / np.max(np.abs(equation.coef))
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return equation.roots()
    q = -0.5 * (b + np.copysign(np.sqrt(discriminant), b))
    if q == 0:
        return np.array([0.0, 0.0])
    return np.array([q/a, c/q])


def q1_closest_point(vertices, point):
    """Exact Q1 closest point, with a convex affine fast path.

    A parallelogram needs only an interior Gram solve and four segment
    minima. General bilinear geometry still uses the polynomial oracle below;
    a user geometry tolerance cannot flatten genuine warpage.
    """
    physical = _real(vertices, (4, 3), "vertices")
    query = _real(point, (3,), "point")
    scale = np.linalg.norm(np.ptp(physical, axis=0))
    if scale <= 0:
        raise ValueError("Degenerate Q1 facet.")
    x = (physical - physical[0]) / scale
    d = x[2] - x[1] - x[3]
    q = (query - physical[0]) / scale
    axes = x[[1, 3]]
    normal = np.cross(*axes)
    norm = np.linalg.norm(normal)
    if norm <= 1e-12:
        raise ValueError("Degenerate Q1 corner.")
    normal /= norm
    if np.linalg.norm(d) > 8 * np.finfo(float).eps:
        if abs(x[2] @ normal) > 8 * np.finfo(float).eps:
            return _q1_closest_point_polynomial(physical, query)
        # Convex planar nonaffine quads still have a planar distance problem;
        # only the on-surface inverse needs the original bilinear mapping.
        edges = np.roll(x, -1, axis=0) - x
        turns = np.cross(edges, np.roll(edges, -1, axis=0)) @ normal
        if np.any(turns <= 1e-12):
            return _q1_closest_point_polynomial(physical, query)
        projected = q - (q @ normal) * normal
        if np.all(np.cross(edges, projected - x) @ normal >= 0):
            uv, _ = q1_surface_pull_back(
                x[None], projected[None], relative_tolerance=16 * np.finfo(float).eps
            )
            uv = np.clip(uv, 0.0, 1.0)
            basis = _element().tabulate(0, uv)[0, :, :, 0][:, [0, 1, 3, 2]]
            position = physical[0] + scale * (basis[0] @ x)
            return (
                uv[0],
                basis[0],
                position,
                normal,
                float(np.linalg.norm(query - position)),
            )
        # Edge minima are exact even for a nonaffine planar quad.
        uv = np.array([-1.0, -1.0])
    else:
        uv = np.linalg.solve(axes @ axes.T, axes @ q)
    if not np.all((uv >= 0) & (uv <= 1)):
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        edges = np.roll(x, -1, axis=0) - x
        t = np.clip(
            np.einsum("ij,ij->i", q - x, edges) / np.einsum("ij,ij->i", edges, edges),
            0,
            1,
        )
        positions = x + t[:, None] * edges
        best = int(np.argmin(np.linalg.norm(positions - q, axis=1)))
        uv = (1 - t[best]) * corners[best] + t[best] * corners[(best + 1) % 4]
    basis = _element().tabulate(0, uv[None])[0, 0, [0, 1, 3, 2], 0]
    point = physical[0] + scale * (basis @ x)
    return uv, basis, point, normal, float(np.linalg.norm(query - point))


def _q1_closest_point_polynomial(vertices, point):
    """Reference closest point including all edges/corners of one Q1 facet.

    Eliminate u from the interior stationarity equations, solve the resulting
    polynomial in v, and compare admissible stationary points with exact
    straight-edge minima. This bounded scalar oracle complements the batched
    local projector; it is not the production batch search implementation.
    Returns (uv, Q1 basis, position, normal, distance). Tied distinct positions
    are rejected; no arbitrary branch is used to define a contact normal.
    """
    physical = _real(vertices, (4, 3), "vertices")
    query = _real(point, (3,), "point")
    q1_surface_pull_back(physical[None], physical.mean(axis=0)[None])
    scale = np.linalg.norm(np.ptp(physical, axis=0))
    x = (physical - physical[0]) / scale
    return _project_warped(physical, query, scale, x)


def _warped_recovery(vertices, points):
    """Batch unambiguous warped patch minima; keep scalar ordering on ties."""
    result = [None] * len(points)
    try:
        q1_surface_pull_back(vertices, vertices.mean(axis=1))
        # Keep the scalar three-vector norm (same rounding as q1_closest_point).
        scales = np.array([np.linalg.norm(v) for v in np.ptp(vertices, axis=1)])
        x = (vertices - vertices[:, :1]) / scales[:, None, None]
        q = (points - vertices[:, 0]) / scales[:, None]
        normal = np.cross(x[:, 1], x[:, 3])
        length = np.linalg.norm(normal, axis=1)
        safe = length > 1e-12
        normal[safe] /= length[safe, None]
        safe &= np.linalg.norm(x[:, 2] - x[:, 1] - x[:, 3], axis=1) > 1e-12
        safe &= np.abs(_row_dot(x[:, 2], normal)) > 1e-12
        indices = np.flatnonzero(safe)
        if len(indices):
            _collect_warped(result, indices, vertices, points, scales, q[indices], x[indices])
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass  # Re-evaluate unresolved rows in the original scalar query order.
    return result


def _collect_warped(result, indices, vertices, points, scales, q, x):
    roots = []
    unresolved = set()
    batched = _quintic_candidates(q, x) if len(indices) >= 8 else {}
    for i in range(len(indices)):
        try:
            roots.append(batched[i] if i in batched else _interior_candidates(q[i], x[i]))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            roots.append([])
            unresolved.add(i)
    uv, valid = _constrained_candidates(q, x, roots)
    unique = valid.sum(axis=1) == 1
    rows = np.flatnonzero(unique)
    if len(rows):
        best = uv[rows, valid[rows].argmax(axis=1)]
        # Basix may switch BLAS kernels with the point count, changing even
        # zero edge weights. Match the scalar single-candidate tabulation
        # for each face, then batch the geometry operations as before.
        basis = np.stack([_warped_basis(point[None])[:, 0] for point in best])
        positions = (basis[:, :1] @ x[rows])[:, 0]
        tangents = basis[:, 1:] @ x[rows]
        normals = np.cross(tangents[:, 0], tangents[:, 1])
        normals /= np.array([np.linalg.norm(n) for n in normals])[:, None]
        distances = np.linalg.norm(positions - q[rows], axis=1)
        for k, i in enumerate(rows):
            if i not in unresolved:
                j = indices[i]
                result[j] = (best[k], basis[k, 0], vertices[j, 0] + scales[j] * positions[k],
                             normals[k], float(scales[j] * distances[k]))
    for i in np.flatnonzero(~unique):
        if i not in unresolved:
            j = indices[i]
            try:
                result[j] = _resolve_minimum(vertices[j], points[j], q[i], scales[j], x[i], uv[i, valid[i]])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass


def _row_dot(a, b):
    """Match scalar vector @ vector rounding, including near patch boundaries."""
    return (a[..., None, :] @ b[..., :, None])[..., 0, 0]


def _constrained_candidates(q, x, interior):
    """Check the same four edge minima and polished roots for each patch."""
    count = max(map(len, interior))
    uv = np.zeros((len(x), count + 4, 2))
    valid = np.ones(uv.shape[:2], dtype=bool)
    for i, roots in enumerate(interior):
        if roots:
            uv[i, :len(roots)] = roots
        valid[i, len(roots):count] = False

    edges = np.roll(x, -1, axis=1) - x
    t = np.clip(_row_dot(q[:, None] - x, edges) / _row_dot(edges, edges), 0, 1)
    # Cyclic edges (0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0).
    uv[:, -4, 0] = t[:, 0]
    uv[:, -3, 0], uv[:, -3, 1] = 1, t[:, 1]
    uv[:, -2, 0], uv[:, -2, 1] = 1 - t[:, 2], 1
    uv[:, -1, 1] = 1 - t[:, 3]

    # Reject apparent ties beside a minimum that fail one-sided stationarity.
    b, c = x[:, 1:2], x[:, 3:4]
    d = x[:, 2:3] - b - c
    u, v = uv[..., :1], uv[..., 1:]
    residual = -q[:, None] + u * b + v * c + (u * v) * d
    for coordinate, tangent in ((u, b + v * d), (v, c + u * d)):
        s = coordinate[..., 0]
        g = np.einsum("...i,...i->...", tangent, residual)
        valid &= np.where(s == 0, g >= -1e-12, np.where(s == 1, g <= 1e-12, np.abs(g) <= 1e-9))
    return uv, valid


def _stationary_equation(q, x):
    a, b, c, d = -q, x[1], x[3], x[2] - x[1] - x[3]
    # x-query = (a+c*v) + (b+d*v)*u; optimal u=-A/B.
    ac, cc, ab, ad, bc, cd, bb, bd, dd = (
        a @ c, c @ c, a @ b, a @ d, b @ c, c @ d, b @ b, b @ d, d @ d
    )
    A = [ab, ad + bc, cd]
    B = [bb, 2*bd, dd]
    # Expand vector dot products before polynomial construction. The same
    # elimination equation is (e.c)B² - A(e.d+f.c)B + A²(f.d), e=a+cv,
    # f=b+dv. Fixed-size convolutions avoid thousands of temporary Polynomial
    # objects per contact query without changing the root/polishing policy.
    equation = (
        np.convolve([ac, cc], np.convolve(B, B))
        - np.convolve([ad + bc, 2*cd], np.convolve(A, B))
        + np.convolve([bd, dd], np.convolve(A, A))
    )
    return equation, A, B


def _quintic_candidates(q, x):
    """One companion solve over full-degree rows; keep scalar degree reduction."""
    rows = [_stationary_equation(p, face) for p, face in zip(q, x, strict=True)]
    coefficients = np.stack([row[0] for row in rows])
    tol = 64 * np.finfo(float).eps * np.max(np.abs(coefficients), axis=1)
    ids = np.flatnonzero(np.abs(coefficients[:, -1]) > tol)
    if not len(ids):
        return {}
    try:
        roots = _projection_roots(coefficients[ids])
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return {}
    if np.shape(roots) != (len(ids), 5):
        return {}
    output = {}
    for i, values in zip(ids, roots, strict=True):
        if not np.isfinite(values).all():
            continue
        try:
            output[i] = _polished_candidates(q[i], x[i], *rows[i][1:], values)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue  # let the scalar path report or recover that row
    return output


def _interior_candidates(q, x):
    from numpy.polynomial import Polynomial as P
    coefficients, A, B = _stationary_equation(q, x)
    equation = P(coefficients)
    # Geometry can reduce this polynomial's degree (e.g. a planar trapezoid).
    # Roundoff-only leading coefficients produce enormous companion roots and
    # can erase a finite root. Trim only relative coefficient roundoff, then
    # check/polish candidates against the uneliminated physical equations.
    equation = equation.trim(
        tol=64 * np.finfo(float).eps * np.max(np.abs(equation.coef))
    )
    return _polished_candidates(q, x, A, B, _projection_roots(equation))


def _polished_candidates(q, x, A, B, roots):
    a, b, c, d = -q, x[1], x[3], x[2] - x[1] - x[3]
    candidates = []
    for root in roots:
        if abs(root.imag) > 1e-8 or not 0 < root.real < 1:
            continue
        v = float(root.real)
        u = float(-(A[0] + v*(A[1] + v*A[2])) / (B[0] + v*(B[1] + v*B[2])))
        if 0 < u < 1:
            # Near degree reduction, polynomial roots need polishing in the
            # original stationarity equations rather than the eliminated one.
            for _ in range(12):
                residual = a + b * u + c * v + d * u * v
                ju, jv = b + d * v, c + d * u
                gradient = np.array([ju @ residual, jv @ residual])
                if np.linalg.norm(gradient) <= 1e-13:
                    break
                cross = ju @ jv + d @ residual
                hessian = np.array([[ju @ ju, cross], [cross, jv @ jv]])
                try:
                    step = np.linalg.solve(hessian, gradient)
                except np.linalg.LinAlgError as exc:
                    raise ValueError("Unresolved Q1 stationary root.") from exc
                u, v = np.array([u, v]) - step
            residual = a + b * u + c * v + d * u * v
            gradient = np.array([(b + d * v) @ residual, (c + d * u) @ residual])
            if np.linalg.norm(gradient) > 1e-9:
                raise ValueError("Unresolved Q1 stationary root.")
            if 0 < u < 1 and 0 < v < 1:
                candidates.append([u, v])
    return candidates


def _project_warped(physical, query, scale, x):
    q = (query - physical[0]) / scale
    roots = _interior_candidates(q, x)
    uv, valid = _constrained_candidates(q[None], x[None], [roots])
    return _resolve_minimum(physical, query, q, scale, x, uv[valid])


def _warped_basis(uv):
    """Values and first derivatives in cyclic vertex order for one face."""
    return _element().tabulate(1, uv)[..., 0][:, :, [0, 1, 3, 2]]


def _resolve_minimum(physical, query, q, scale, x, uv):
    if not len(uv):
        from ._q1_exact_order import convex_closest_parameters

        recovered = convex_closest_parameters(physical, query)
        if recovered is None:
            raise ValueError("No resolved constrained Q1 minimum.")
        uv = np.asarray([recovered])
    basis = _warped_basis(uv)
    positions = basis[0] @ x
    distances = np.linalg.norm(positions - q, axis=1)
    best = int(np.argmin(distances))
    tied = np.abs(distances - distances[best]) <= 1e-11
    if np.any(np.linalg.norm(positions[tied] - positions[best], axis=1) > 1e-8):
        raise ValueError("Ambiguous Q1 closest points.")
    tangents = basis[1:3, best] @ x
    normal = np.cross(tangents[0], tangents[1])
    normal /= np.linalg.norm(normal)
    return (
        uv[best],
        basis[0, best],
        physical[0] + scale * positions[best],
        normal,
        float(scale * distances[best]),
    )


def q1_interior_normal_projection(vertices, points, *, max_iterations=40):
    """Batch local normal projections on nominated Q1 facets (private).

    Returns local coordinates, original Q1 weights, physical projected points,
    oriented normals and signed normal gaps. Newton solves J.T*(x-query)=0
    with the exact distance Hessian, including bilinear curvature. Only strict
    interior positive-Hessian solutions are admitted. No edge/corner search,
    global nearest-point uniqueness, bond eligibility or force is inferred.
    Candidate discovery and ambiguity resolution belong to the search layer.
    """
    raw = np.asarray(vertices)
    if raw.ndim != 3 or raw.shape[1:] != (4, 3):
        raise ValueError("vertices must have shape (queries, 4, 3).")
    x = _real(vertices, raw.shape, "vertices")
    q = _real(points, (len(x), 3), "points")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")
    q1_surface_pull_back(x, x.mean(axis=1))
    if not len(x):
        return (
            np.empty((0, 2)),
            np.empty((0, 4)),
            np.empty((0, 3)),
            np.empty((0, 3)),
            np.empty(0),
        )
    origin = x[:, 0].copy()
    scale = np.linalg.norm(np.ptp(x, axis=1), axis=1)
    x = (x - origin[:, None]) / scale[:, None, None]
    q = (q - origin) / scale[:, None]
    twist = x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3]

    def evaluate(uv):
        basis = _element().tabulate(1, uv)[..., 0][:, :, [0, 1, 3, 2]]
        position = np.einsum("nk,nki->ni", basis[0], x)
        residual = position - q
        jacobian = np.einsum("ank,nki->nia", basis[1:3], x)
        gradient = np.einsum("nia,ni->na", jacobian, residual)
        hessian = np.einsum("nia,nib->nab", jacobian, jacobian)
        curvature = np.einsum("ni,ni->n", residual, twist)
        hessian[:, 0, 1] += curvature
        hessian[:, 1, 0] += curvature
        return basis[0], position, residual, jacobian, gradient, hessian

    uv = np.full((len(x), 2), 0.5)
    for _ in range(max_iterations):
        _, _, residual, _, gradient, hessian = evaluate(uv)
        if np.any(np.linalg.eigvalsh(hessian)[:, 0] <= 1e-12):
            raise ValueError("Q1 projection has a nonpositive distance Hessian.")
        if np.all(np.linalg.norm(gradient, axis=1) < 1e-12):
            break
        step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        step[np.linalg.norm(gradient, axis=1) < 1e-12] = 0
        # Independent per-query backtracking, vectorized across the batch.
        alpha = np.ones(len(x))
        old_value = np.sum(residual * residual, axis=1)
        accepted = np.zeros(len(x), dtype=bool)
        for _ in range(25):
            trial = uv - alpha[:, None] * step
            trial_basis = _element().tabulate(0, trial)[0, :, :, 0][:, [0, 1, 3, 2]]
            trial_residual = np.einsum("nk,nki->ni", trial_basis, x) - q
            roundoff = 32 * np.finfo(float).eps * np.maximum(1, old_value)
            accepted = np.sum(trial_residual**2, axis=1) <= old_value + roundoff
            accepted &= np.all((trial >= 0) & (trial <= 1), axis=1)
            if accepted.all():
                break
            alpha[~accepted] *= 0.5
        if not accepted.all():
            raise ValueError("Q1 projection cannot find an interior descent step.")
        uv = trial
    basis, position, residual, jacobian, gradient, hessian = evaluate(uv)
    if np.any(np.linalg.norm(gradient, axis=1) >= 1e-12):
        raise ValueError("Q1 normal projection did not converge.")
    if np.any((uv <= 1e-10) | (uv >= 1 - 1e-10)):
        raise ValueError("Q1 normal projection requires a strict interior point.")
    if np.any(np.linalg.eigvalsh(hessian)[:, 0] <= 1e-12):
        raise ValueError("Q1 projection has a nonpositive distance Hessian.")
    normal = np.cross(jacobian[..., 0], jacobian[..., 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    gap = -np.einsum("ni,ni->n", residual, normal) * scale
    return uv, basis, origin + position * scale[:, None], normal, gap


@lru_cache(maxsize=1)
def _element():
    return basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.quadrilateral,
        1,
        basix.LagrangeVariant.equispaced,
    )


def _real(value, shape, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real.")
    value = np.asarray(raw, dtype=float)
    if value.shape != shape or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite with shape {shape}.")
    return value


def planar_q1_pull_back(
    vertices, points, *, relative_tolerance=1e-11, max_iterations=30
):
    """Strict planar adapter retained for the existing planar overlap route."""
    return _pull_back(
        vertices,
        points,
        relative_tolerance=relative_tolerance,
        max_iterations=max_iterations,
        planar_only=True,
    )


def q1_surface_pull_back(
    vertices, points, *, relative_tolerance=1e-11, max_iterations=30
):
    """Invert a bilinear surface with convex projection onto its corner plane.

    Keeps real warpage. This is an on-surface inverse, not a closest-point
    projection. Convex projected corners ensure a one-to-one planar Q1 map;
    the bilinear surface is a graph over that projection. Folded projections
    are rejected rather than resolved through an arbitrary inverse branch.
    """
    return _pull_back(
        vertices,
        points,
        relative_tolerance=relative_tolerance,
        max_iterations=max_iterations,
        planar_only=False,
    )


def _pull_back(vertices, points, *, relative_tolerance, max_iterations, planar_only,
               diameter=None):
    """Return local coordinates and cyclic Q1 weights for one query per facet.

    Input shapes are (queries, 4, 3) and (queries, 3). Tolerance is relative
    to facet diameter, never a geometric coincidence allowance. Newton steps
    minimize the in-plane map residual; both reference containment and physical
    reconstruction are checked. No nearest-surface projection is performed.
    """
    raw = np.asarray(vertices)
    if raw.ndim != 3 or raw.shape[1:] != (4, 3):
        raise ValueError("vertices must have shape (queries, 4, 3).")
    count = len(raw)
    x = _real(vertices, (count, 4, 3), "vertices")
    query = _real(points, (count, 3), "points")
    if not np.isfinite(relative_tolerance) or not 0 < relative_tolerance <= 1e-8:
        raise ValueError("relative_tolerance must lie in (0, 1e-8].")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")
    if not count:
        return np.empty((0, 2)), np.empty((0, 4))
    # Normalize to avoid units-dependent singularity thresholds and cancellation
    # in basis sums at large coordinate origins.
    if diameter is None:
        diameter = np.linalg.norm(np.ptp(x, axis=1), axis=1)
    if np.any(diameter <= 0):
        raise ValueError("Degenerate Q1 facet.")
    q = (query - x[:, 0]) / diameter[:, None]
    x = (x - x[:, :1]) / diameter[:, None, None]
    edge = np.roll(x, -1, axis=1) - x
    normal = np.cross(edge[:, 0], -edge[:, 3])
    length = np.linalg.norm(normal, axis=1)
    if np.any(length <= 1e-12):
        raise ValueError("Degenerate Q1 corner.")
    normal /= length[:, None]
    if planar_only and np.any(
        np.abs(np.einsum("nki,ni->nk", x, normal)) > relative_tolerance
    ):
        raise ValueError("Warped Q1 facets are not admitted by the planar map.")
    turns = np.einsum("nki,ni->nk", np.cross(edge, np.roll(edge, -1, axis=1)), normal)
    if np.any(turns <= 1e-12):
        raise ValueError("Q1 facets must be strictly convex with cyclic nodes.")
    local = np.full((count, 2), 0.5)
    for _ in range(max_iterations):
        basis = _element().tabulate(1, local)[..., 0][:, :, [0, 1, 3, 2]]
        residual = np.einsum("nk,nki->ni", basis[0], x) - q
        if np.all(np.linalg.norm(residual, axis=1) <= relative_tolerance):
            break
        jacobian = np.einsum("ank,nki->nia", basis[1:3], x)
        gram = np.einsum("nia,nib->nab", jacobian, jacobian)
        rhs = np.einsum("nia,ni->na", jacobian, residual)
        try:
            step = np.linalg.solve(gram, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular Q1 inverse map.") from exc
        local -= step
        if not np.all(np.isfinite(local)):
            raise ValueError("Nonfinite Q1 inverse map.")
    weights = _element().tabulate(0, local)[0, :, :, 0][:, [0, 1, 3, 2]]
    reconstruction = np.einsum("nk,nki->ni", weights, x)
    if np.any(np.linalg.norm(reconstruction - q, axis=1) > relative_tolerance):
        raise ValueError("Q1 pull-back did not converge to a point on the facet.")
    if np.any(local < -relative_tolerance) or np.any(local > 1 + relative_tolerance):
        raise ValueError("Q1 query lies outside the reference facet.")
    return local, weights


def q1_surface_quadrature(vertices, *, order=3):
    """True bilinear surface measure and oriented normals, one facet batch.

    Returns physical points (facets,q,3), cyclic basis (q,4), physical weights
    (facets,q), normals (facets,q,3). Positive Gauss weights integrate the actual
    surface Jacobian, not its triangular approximation. This supplies no
    cross-surface coverage guarantee; quadrature refinement remains required.
    """
    if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 16:
        raise ValueError("Q1 quadrature order must be an integer from 1 to 16.")
    raw = np.asarray(vertices)
    if raw.ndim != 3 or raw.shape[1:] != (4, 3):
        raise ValueError("vertices must have shape (facets, 4, 3).")
    x = _real(vertices, raw.shape, "vertices")
    # The inverse-map admission checks projected convexity and nondegeneracy.
    q1_surface_pull_back(x, x.mean(axis=1))
    abscissa, weight = np.polynomial.legendre.leggauss(order)
    abscissa = (abscissa + 1) / 2
    weight = weight / 2
    local = np.stack(np.meshgrid(abscissa, abscissa, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    reference_weight = np.outer(weight, weight).ravel()
    basis = _element().tabulate(1, local)[..., 0][:, :, [0, 1, 3, 2]]
    # Subtract the origin before derivative contractions to limit cancellation.
    shifted = x - x[:, :1]
    tangents = np.einsum("aqk,nki->nqia", basis[1:3], shifted)
    cross = np.cross(tangents[..., 0], tangents[..., 1])
    jacobian = np.linalg.norm(cross, axis=-1)
    if np.any(jacobian <= 0) or not np.isfinite(jacobian).all():
        raise ValueError("Invalid Q1 surface Jacobian.")
    points = np.einsum("qk,nki->nqi", basis[0], shifted) + x[:, :1]
    weights = jacobian * reference_weight
    normals = cross / jacobian[..., None]
    return points, basis[0], weights, normals


def q1_triangulation_distance_bound(vertices):
    """Conservative per-facet Hausdorff bound to the cyclic diagonal split.

    Admission requires the same strictly convex projected graph as the inverse
    map. Both bilinear and triangular surfaces cover that projected polygon;
    their heights lie within the corner-height range. Pairing points at equal
    projected coordinates bounds their distance by that range, in physical
    length units. This is a geometry-search diagnostic, not permission to use
    triangular interpolation for Q1 fields or a surface-coverage certificate.
    """
    return _facet_enclosures(vertices)[0]


def _corner_extrema(values):
    """Reduce four corners without a separate NumPy reduction per facet."""
    a, b, c, d = values.swapaxes(0, 1)
    return (np.minimum(np.minimum(a, b), np.minimum(c, d)),
            np.maximum(np.maximum(a, b), np.maximum(c, d)))


def _facet_enclosures(vertices):
    """Compute padding, length scale and search boxes from the same geometry."""
    raw = np.asarray(vertices)
    if raw.ndim != 3 or raw.shape[1:] != (4, 3):
        raise ValueError("vertices must have shape (facets, 4, 3).")
    x = _real(vertices, raw.shape, "vertices")
    lower, upper = _corner_extrema(x)
    scale = np.linalg.norm(upper - lower, axis=1)
    _pull_back(x, x.mean(axis=1), relative_tolerance=1e-11,
               max_iterations=30, planar_only=False, diameter=scale)
    shifted = x - x[:, :1]
    # Normalize first, as in the inverse map, to avoid unit-dependent products.
    normalized = shifted / scale[:, None, None]
    normal = np.cross(normalized[:, 1], normalized[:, 3])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    heights = np.einsum("nki,ni->nk", normalized, normal)
    low, high = _corner_extrema(heights)
    return (high - low) * scale, scale, lower, upper
