# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Rare exact distance-order certificate for convex Q1 boundary minima.

Binary64 inputs are interpreted exactly as rationals. This is not a general
closest-point solver: unsuccessful convexity/KKT screens return False.
"""

from ._exact_rational import Rational as Q


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _coefficients(vertices, point):
    v = [tuple(Q(float(x)) for x in row) for row in vertices]
    p = tuple(Q(float(x)) for x in point)
    b, c = _sub(v[1], v[0]), _sub(v[3], v[0])
    return _sub(v[0], p), b, c, _sub(_sub(v[2], v[3]), b)


def _value(coefficients, s, t):
    a, b, c, d = coefficients
    return tuple(ai + bi*s + ci*t + di*s*t
                 for ai, bi, ci, di in zip(a, b, c, d, strict=True))


def _strong_convexity_modulus(coefficients):
    """Exact comparison-matrix bound for Hessian(distance squared / 2)."""
    a, b, c, d = coefficients
    dd = _dot(d, d)

    def diagonal_lower(direction):
        r = max(Q(0), min(Q(1), -_dot(direction, d)/dd)) if dd else Q(0)
        vector = tuple(x+r*y for x, y in zip(direction, d, strict=True))
        return _dot(vector, vector)

    base = _dot(b, c) + _dot(a, d)
    du, dv = 2*_dot(b, d), 2*_dot(c, d)
    off = max(abs(base), abs(base+du), abs(base+dv), abs(base+du+dv+2*dd))
    first, second = diagonal_lower(b), diagonal_lower(c)
    gershgorin = min(first, second)-off
    # For skew/anisotropic traces Gershgorin can fail despite positive
    # definiteness. The comparison matrix [[first,-off],[-off,second]]
    # bounds the quadratic form in absolute components. If its determinant
    # is positive, det/trace is an exact lower bound on its least eigenvalue.
    determinant = first*second-off*off
    if first > 0 and second > 0 and determinant > 0:
        return max(gershgorin, determinant/(first+second))
    return max(gershgorin, _bernstein_hessian_modulus(coefficients))


def _bernstein_hessian_modulus(coefficients):
    """Exact SPD certificate retaining correlated Q1 Hessian entries.

    The determinant of the half squared-distance Hessian is biquadratic.
    Its tensor Bernstein coefficients bound it over the entire unit square.
    Positive coefficients and squared-norm diagonal entries certify SPD;
    det_lower / trace_upper then bounds its least eigenvalue. An inconclusive
    enclosure returns zero, never an approximate positivity decision.
    """
    a, b, c, d = coefficients
    bb, cc, dd = _dot(b, b), _dot(c, c), _dot(d, d)
    bd, cd = _dot(b, d), _dot(c, d)
    first, second = (bb, 2*bd, dd), (cc, 2*cd, dd)
    off = {(0, 0): _dot(b, c)+_dot(a, d), (1, 0): 2*bd,
           (0, 1): 2*cd, (1, 1): 2*dd}
    power = {(i, j): second[i]*first[j] for i in range(3) for j in range(3)}
    for (i, j), x in off.items():
        for (k, l), y in off.items():
            power[i+k, j+l] -= x*y
    # Degree-two power -> Bernstein transform, in each parameter.
    weights = ((Q(1), Q(0), Q(0)), (Q(1), Q(1, 2), Q(0)),
               (Q(1), Q(1), Q(1)))
    lower = min(sum((power[k, l]*weights[i][k]*weights[j][l]
                     for k in range(i+1) for l in range(j+1)), Q(0))
                for i in range(3) for j in range(3))
    if lower <= 0:
        return Q(0)
    trace = max(bb, bb+2*bd+dd)+max(cc, cc+2*cd+dd)
    return lower/trace


def witness_within_distance(vertices, point, uv, tolerance):
    """Prove a feasible Q1 point lies inside a closed distance ball exactly.

    This bounds distance only; it does not establish a unique normal or side.
    """
    s, t = (Q(float(x)) for x in uv)
    radius = Q(float(tolerance))
    if radius < 0 or not (0 <= s <= 1 and 0 <= t <= 1):
        return False
    delta = _value(_coefficients(vertices, point), s, t)
    return _dot(delta, delta) <= radius * radius


def convex_closest_parameters(vertices, point):
    """Rare recovery with an exact strong-convexity/KKT error certificate.

    Each Newton witness is rounded back to binary64 to bound rational growth.
    The returned feasible witness is within 2**-48 in parameter norm of the
    unique box minimizer. This follows from the exact Hessian lower bound and
    a normal-cone stationarity residual; an unproved case returns None.
    """
    coeff = _coefficients(vertices, point)
    a, b, c, d = coeff
    modulus = _strong_convexity_modulus(coeff)
    if modulus <= 0:
        return None
    u = v = Q(1)/2
    tolerance = Q(1)/2**48
    for _ in range(12):
        delta = _value(coeff, u, v)
        du = tuple(x+v*y for x, y in zip(b, d, strict=True))
        dv = tuple(x+u*y for x, y in zip(c, d, strict=True))
        gu, gv = _dot(delta, du), _dot(delta, dv)
        residual = [Q(0) if (z == 0 and g >= 0) or (z == 1 and g <= 0) else g
                    for z, g in ((u, gu), (v, gv))]
        if _dot(residual, residual) <= (tolerance*modulus)**2:
            return float(u), float(v)
        huu, hvv = _dot(du, du), _dot(dv, dv)
        huv = _dot(du, dv)+_dot(delta, d)
        determinant = huu*hvv-huv*huv
        if determinant <= 0:
            return None
        if u in (0, 1) and residual[0] == 0:
            un, vn = u, v-gv/hvv
        elif v in (0, 1) and residual[1] == 0:
            un, vn = u-gu/huu, v
        else:
            un, vn = u-(hvv*gu-huv*gv)/determinant, v-(huu*gv-huv*gu)/determinant
        u, v = (Q(float(max(Q(0), min(Q(1), z)))) for z in (un, vn))
    return None


def _convex_minimum_interval(vertices, point, uv):
    """Exact squared-distance enclosure from strong convexity and Newton witnesses."""
    coeff = _coefficients(vertices, point)
    a, b, c, d = coeff
    modulus = _strong_convexity_modulus(coeff)
    if modulus <= 0:
        return None
    u, v = (Q(float(x)) for x in uv)
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    lower, upper = Q(0), None
    for iteration in range(3):
        delta = _value(coeff, u, v)
        du = tuple(x+v*y for x, y in zip(b, d, strict=True))
        dv = tuple(x+u*y for x, y in zip(c, d, strict=True))
        gu, gv = _dot(delta, du), _dot(delta, dv)
        squared = _dot(delta, delta)
        upper = squared if upper is None else min(upper, squared)
        # For f=distance²/2 and Hessian >= modulus I,
        # 2 f* >= 2 f(x) - |gradient f(x)|²/modulus.
        lower = max(lower, squared-(gu*gu+gv*gv)/modulus)
        if iteration == 2:
            break
        huu, hvv = _dot(du, du), _dot(dv, dv)
        huv = _dot(du, dv)+_dot(delta, d)
        determinant = huu*hvv-huv*huv
        if determinant <= 0:
            break
        u = max(Q(0), min(Q(1), u-(hvv*gu-huv*gv)/determinant))
        v = max(Q(0), min(Q(1), v-(huu*gv-huv*gu)/determinant))
    return lower, upper


def convex_minimum_precedes(vertices, point, uv, other_vertices, other_uv):
    """Strict exact ordering only; genuine ties remain unresolved."""
    first = _convex_minimum_interval(vertices, point, uv)
    if first is None:
        return False
    second = _convex_minimum_interval(other_vertices, point, other_uv)
    return second is not None and first[1] < second[0]


def _dot3(x, y):
    return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]


def _difference(x, y):
    return x[0]-y[0], x[1]-y[1], x[2]-y[2]


def _scaled_patches(first, point, second):
    """Both patches in the same exact power-of-two units relative to point."""
    ratios = [float(v).as_integer_ratio() for row in (*first, *second, point) for v in row]
    shift = max(d for _, d in ratios).bit_length()
    coords = [n << (shift - d.bit_length()) for n, d in ratios]
    p = coords[-3:]
    return [_difference(coords[i:i+3], p) for i in range(0, 24, 3)]


def witness_beats_boundary_minimum(witness_vertices, point, uv, other_vertices):
    """Exact box KKT test without normalizing a fraction at every operation.

    Binary64 coordinates are dyadic. Cancel the common coordinate unit
    and compare positive denominators by cross-multiplication. As in the
    rational formulation, equality is never a strict ordering.
    """
    (s, m), (t, n) = (float(x).as_integer_ratio() for x in uv)
    if not (0 <= s <= m and 0 <= t <= n):
        return False
    v0, v1, v2, v3, x0, x1, x2, x3 = _scaled_patches(witness_vertices, point, other_vertices)
    weights = ((m-s)*(n-t), s*(n-t), s*t, (m-s)*t)
    w = tuple(weights[0]*v0[j] + weights[1]*v1[j] + weights[2]*v2[j] + weights[3]*v3[j]
              for j in range(3))
    numerator, denominator = _dot3(w, w), (m*n)**2
    b, c = _difference(x1, x0), _difference(x3, x0)
    top, right = _difference(x2, x3), _difference(x2, x1)
    d = _difference(top, b)
    for base, along, across, upper in ((x0, b, c, False), (x3, top, c, True),
                                       (x0, c, b, False), (x1, right, b, True)):
        length = _dot3(along, along)
        if not length:
            return False
        # r = k / length. Residual and inward derivative share this denominator.
        k = min(length, max(0, -_dot3(base, along)))
        delta = tuple(base[j]*length + k*along[j] for j in range(3))
        if numerator * length**2 >= denominator * _dot3(delta, delta):
            return False
        slope = length*_dot3(delta, across) + k*_dot3(delta, d)
        if (slope <= 0 if upper else slope >= 0):
            break
    else:
        return False

    # A cheaper comparison-matrix certificate: drop the nonnegative
    # quadratic term in each diagonal. Keep the full bound for skew faces.
    db, dc = 2*_dot3(b, d), 2*_dot3(c, d)
    off0 = _dot3(b, c) + _dot3(x0, d)
    off = max(abs(off0), abs(off0+db), abs(off0+dc), abs(off0+db+dc+2*_dot3(d, d)))
    bb, cc = _dot3(b, b)+min(0, db), _dot3(c, c)+min(0, dc)
    if bb > 0 and cc > 0 and bb*cc > off*off:
        return True
    return _strong_convexity_modulus(_coefficients(other_vertices, point)) > 0
