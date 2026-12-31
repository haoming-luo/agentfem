# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small, explicitly specified real trial spaces for serial structural studies."""

from dataclasses import dataclass

import numpy as np


def nodal_projection(target, point, direction, *, atol=1.0e-10):
    """Row for direction · u(point) in full local DOF order, for search_modes.

    Subtract two rows for a two-point relation; the direction is not normalized.
    Only a unique nodal block is admissible. No interpolation or nearest fallback.
    """
    from .fields import unwrap

    V = unwrap(target).function_space
    if V.mesh.comm.size != 1:
        raise ValueError("Nodal projection requires a serial mesh.")
    p, d = np.asarray(point), np.asarray(direction)
    size = V.dofmap.index_map_bs
    if (
        p.shape != (V.mesh.geometry.dim,)
        or d.shape != (size,)
        or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (p, d))
        or not d.any()
        or not np.isfinite(atol)
        or atol < 0
    ):
        raise ValueError("Require a finite point and nonzero direction matching the nodal block.")
    coordinates = V.tabulate_dof_coordinates()[:, : p.size]
    indices = np.flatnonzero(np.linalg.norm(coordinates - p, axis=1) <= atol)
    if indices.size != 1:
        raise ValueError(f"Expected one matching nodal block; found {indices.size}.")
    row = np.zeros((len(coordinates), size))
    row[indices[0]] = d
    return row.ravel()


def rigid_displacement(field, *, translation, rotation, reference_point=None):
    """Fill a nodal vector output with a finite rigid pose, never a small-angle field.

    Supply a planar angle or a 3D rotation vector in radians, the translation
    of the pivot and its undeformed position (default: origin).
    """
    from .boundary_models import prescribed_rigid_motion
    from .fields import unwrap

    motion = prescribed_rigid_motion(
        translation=translation, rotation=rotation, reference_point=reference_point
    )
    u = unwrap(field)
    d = motion.dimension
    if tuple(u.ufl_shape) != (d,) or u.function_space.mesh.geometry.dim != d:
        raise ValueError("Rigid output must have the same dimension as the geometry and motion.")
    shift = np.asarray(motion.translation)[:, None]
    offset = np.asarray(motion.reference_point)[:, None]
    change = motion.rotation_matrix(1.0) - np.eye(d)
    u.interpolate(lambda X: shift + change @ (X[:d] - offset))
    u.x.scatter_forward()
    return u


def at_station(times, values, time, *, atol=None):
    """Read one accepted station; never interpolate or round a missing time."""
    clock, y = np.asarray(times), np.asarray(values)
    if (
        clock.ndim != 1
        or not len(clock)
        or y.ndim == 0
        or len(y) != len(clock)
        or clock.dtype.kind not in "iuf"
        or not np.isfinite(clock).all()
        or not np.all(clock[1:] > clock[:-1])
        or not np.isfinite(time)
        or np.ndim(time)
    ):
        raise ValueError("Require finite increasing times and one row of values per time.")
    if atol is None:
        atol = 64 * np.finfo(float).eps * max(abs(time), np.finfo(float).tiny)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Require a finite nonnegative tolerance.")
    match = np.flatnonzero(np.abs(clock.astype(float) - time) <= atol)
    if len(match) != 1:
        raise ValueError(f"Expected one accepted station at {time}; found {len(match)}.")
    return y[match[0]].copy()


@dataclass(frozen=True)
class ProjectedBuckling:
    """Positive factors, coefficient columns, residuals and the projected pencil."""

    load_factors: np.ndarray
    coefficients: np.ndarray
    residual_norms: np.ndarray
    stiffness: np.ndarray
    geometric: np.ndarray


def projected_buckling(target, *, stiffness, geometric, basis, modes=1, normalize_at=None):
    """Symmetric Ritz buckling on a prescribed admissible subspace, serial only.

    Solve (K + lambda KG) u = 0. Supply independent FE fields or constant
    component directions on the target nodal space, satisfying all essential
    conditions. The reduced K must be positive definite; KG may be indefinite.
    Coefficients are relative to the *input* basis; normalize_at is a zero-based
    coefficient index (default: largest magnitude). Residual is the projected
    backward error ||(K + lambda KG)c|| / (||K||_F ||c||).
    """
    from . import fields, operators
    from ._modal import _checked_residuals, _relative_residuals
    from .dynamics import (
        ModalSolveInfo, _dense_eigh, _positive_integer, _positive_modes, _recover_positive_pencil,
    )

    count = _positive_integer(modes, name="modes")
    ref = fields.unwrap(target)
    V = ref.function_space
    if V.mesh.comm.size != 1 or np.iscomplexobj(ref.x.array):
        raise ValueError("Projected buckling requires a real serial space.")
    columns = []
    for item in basis:
        column = fields.unwrap(item)
        if not hasattr(column, "function_space"):
            d = np.asarray(item)
            size = V.dofmap.index_map_bs
            if d.shape != (size,) or d.dtype.kind not in "iuf" or not V.element.interpolation_ident:
                raise ValueError("Use one real constant per nodal component or an FE field.")
            column = ref.copy()
            column.x.array.reshape(-1, size)[:] = d
        if column.function_space != V or not np.isfinite(column.x.array).all():
            raise ValueError("Basis fields must be finite and on the target space.")
        columns.append(column)
    if len(columns) < count or np.linalg.matrix_rank(
        np.column_stack([c.x.array for c in columns])
    ) != len(columns):
        raise ValueError("Supply enough independent basis directions for the requested modes.")
    if normalize_at is not None and (
        not isinstance(normalize_at, (int, np.integer))
        or isinstance(normalize_at, bool)
        or not 0 <= normalize_at < len(columns)
    ):
        raise ValueError("normalize_at must identify a basis coefficient.")

    def project(form):
        args = form.expression.arguments()
        if len(args) != 2 or any(a.ufl_function_space() != V for a in args):
            raise ValueError("Both operators must act on the target space.")
        matrix = form.assemble_matrix(bcs=None)
        try:
            reduced = np.array(
                [[operators.bilinear_form(matrix, i, j) for j in columns] for i in columns]
            )
        finally:
            if hasattr(matrix, "destroy"):
                matrix.destroy()
        if not np.isfinite(reduced).all() or np.linalg.norm(
            reduced - reduced.T
        ) > 1.0e-10 * np.linalg.norm(reduced):
            raise ValueError("Projected matrices must be real, finite and symmetric.")
        return (reduced + reduced.T) / 2

    K, KG = project(stiffness), project(geometric)
    # Same reciprocal pencil as the serial buckling solver. Scale before
    # dense positive-mode filtering to keep the result independent of units.
    scale = np.linalg.norm(KG) / max(np.linalg.norm(K), np.finfo(float).tiny)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No geometric stiffness on the selected subspace.")
    # The geometric form need not be invertible. K is the metric.
    B = -KG / scale
    try:
        roots, vectors = _dense_eigh(B, K)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Projected elastic stiffness must be positive definite.") from exc
    positive = _positive_modes(B, roots, vectors)
    selected = np.flatnonzero(positive)[::-1][:count]
    if not selected.size:
        raise ValueError("No positive buckling factor on the selected subspace.")
    if selected.size < count:
        raise ValueError("Too few positive buckling factors on the selected subspace.")
    C = vectors[:, selected]
    # A null geometric direction is an infinite load, not a requested mode.
    # Verify the selected reciprocal roots AND the original pencil below.
    limit = ModalSolveInfo.residual_tolerance
    if positive.all():
        raw = _relative_residuals(B @ C, (K @ C) * roots[selected])
        if np.isfinite(raw).all() and np.any(raw > limit):
            roots, C = _recover_positive_pencil(B, K, selected)
    _checked_residuals(B @ C, (K @ C) * roots[selected], limit=limit)
    factors = 1.0 / (scale * roots[selected])
    for c in C.T:
        anchor = np.argmax(np.abs(c)) if normalize_at is None else normalize_at
        if abs(c[anchor]) <= 1.0e-12 * np.max(abs(c)):
            raise ValueError("Cannot normalize at a vanishing basis coefficient.")
        c /= c[anchor]
    errors = np.linalg.norm(K @ C + (KG @ C) * factors, axis=0) / (
        np.linalg.norm(K) * np.linalg.norm(C, axis=0)
    )
    if not np.isfinite(errors).all() or np.any(errors > 1.0e-8):
        raise RuntimeError("AFM-BUCKLING-004: projected pencil residual exceeds tolerance.")
    return ProjectedBuckling(factors, C, errors, K, KG)
