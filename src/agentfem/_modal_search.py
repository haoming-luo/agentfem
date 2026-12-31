# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small, serial modal reference calculations with optional linear constraints."""

import numpy as np


def _dense_step(step, max_free_dofs):
    from scipy.sparse import issparse

    from .backends._modal import _free_dof_layout
    from .dynamics import _positive_integer
    from .mechanics.modal import (
        ModalAnalysisStep,
        _collect_modal_bcs_collectively,
        _require_homogeneous_modal_bcs,
    )

    if not isinstance(step, ModalAnalysisStep) or step.target_frequency is not None:
        raise ValueError("Expected a ModalAnalysisStep without target_frequency.")
    solution = getattr(step.target, "value", step.target)
    V = solution.function_space
    if V.mesh.comm.size != 1:
        raise ValueError("Dense component extraction requires a serial mesh.")
    bcs = _collect_modal_bcs_collectively(
        solution, constraints=step.constraints, bcs=step.bcs
    )
    _require_homogeneous_modal_bcs(solution, bcs)
    free, indices, _ = _free_dof_layout(V, bcs)
    if len(free) > _positive_integer(max_free_dofs, name="max_free_dofs"):
        raise ValueError("Component exceeds max_free_dofs for dense extraction.")

    def extract(operator):
        args = operator.expression.arguments()
        if len(args) != 2 or any(a.ufl_function_space() != V for a in args):
            raise ValueError("Each component operator must act on the target space.")
        matrix = operator.assemble_matrix(bcs=None)
        if issparse(matrix):
            # The serial adapter returns SciPy CSR in local scalar DOF order.
            return matrix[free][:, free].toarray()
        try:
            return matrix.getValues(indices, indices)
        finally:
            matrix.destroy()

    return V, free, extract(step.stiffness), extract(step.mass)


def _inverse_iteration(K, M, shift):
    """One M-normalized direction per shift; never silently reuse unconverged estimates."""
    from scipy.linalg import lu_factor, lu_solve, LinAlgWarning
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        try:
            factors = lu_factor(K-shift*M)
        except LinAlgWarning as error:
            raise ValueError("Shifted system singular; move the target frequency.") from error
    x = np.random.default_rng(0).normal(size=len(K))
    x /= np.sqrt(x @ M @ x)
    for _ in range(128):
        y = lu_solve(factors, M@x)
        y /= np.sqrt(y @ M @ y)
        # Direction, not sign, is meaningful. Use a scale-free M norm.
        delta = x - np.copysign(1., x @ M @ y)*y
        if np.sqrt(delta @ M @ delta) < 1.e-12:
            return float(y @ K @ y), y
        x = y
    raise ValueError("Inverse iteration failed to converge; check shift or repeated modes.")


def _rigid_constraints(V, step, K, M):
    """Geometric nullspace of one free displacement body, not all small eigenvalues."""
    from scipy.linalg import orth
    from ._axisymmetric import is_axisymmetric

    dim = V.mesh.geometry.dim
    if (dim not in (2, 3) or V.dofmap.index_map_bs != dim
            or V.mesh.topology.dim != dim or not V.element.interpolation_ident
            or getattr(step.target, "kind", None) != "displacement"):
        raise ValueError("Rigid projection requires a nodal solid displacement.")
    x = V.tabulate_dof_coordinates()[:, :dim].copy()
    x -= x.mean(axis=0)
    if is_axisymmetric(step.study):
        candidates = [np.tile([0., 1.], (len(x), 1))]
    else:
        candidates = [np.tile(e, (len(x), 1)) for e in np.eye(dim)]
        if dim == 2:
            candidates.append(np.column_stack((-x[:, 1], x[:, 0])))
        else:
            candidates.extend(np.cross(e, x) for e in np.eye(dim))
    R = np.column_stack([a.ravel() for a in candidates])
    norms = np.linalg.norm(R, axis=0)
    if np.any(norms == 0):
        raise ValueError("Degenerate rigid modes.")
    R = orth(R / norms)
    if R.shape[1] != len(candidates):
        raise ValueError("Degenerate rigid modes.")
    # Bound equilibrium row by row, so a soft uncoupled spring cannot
    # disappear behind the stiffness scale of an unrelated stiff region.
    error = np.linalg.norm(K @ R, axis=1)
    scale = np.linalg.norm(K, axis=1)
    if np.any(scale == 0) or np.any(error > 1.e-10*scale):
        raise ValueError("Expected rigid motions are not in the stiffness nullspace.")
    return R.T @ M, {"rigid_count": len(candidates),
                     "rigid_residual": float(np.max(error / scale)),
                     "rigid_metric": "max_row_relative_KR"}


def search_modes(step, *, method, frequencies_hz, relations=None, max_free_dofs=2048,
                 interval_selection="exact", remove_rigid=False):
    """Reference search for small, real, supported serial models (SciPy).

    'interval': return the step's requested number of modes in (low, high].
    'proximity': one mode nearest each requested shift in squared frequency.
    'lanczos' / 'arnoldi': step.modes nearest a single shift. All shifts in Hz.
    Optional independent rows C specify C @ u = 0 in full local DOF order.
    Residuals are evaluated in the admissible subspace. No automatic filtering
    of rigid-body modes. Set remove_rigid=True for one unsupported nodal
    solid: check translations and rotations (axial translation only for
    axisymmetry), then project in the mass metric. No eigenvalue cutoff.
    Intervals require the exact count by default;
    explicit 'lowest' or 'highest' retains all candidates and omitted
    frequencies in metadata, with no shift toward a reference answer.
    selected_positions indexes the candidates in this interval (zero based).
    selected_clusters_complete concerns only those candidates, not modes
    outside the interval.
    """
    from scipy.linalg import eigh, null_space
    from scipy.sparse.linalg import eigs, eigsh
    from .dynamics import ModalBasis, ModalSolveInfo, _orient_dense_modes, _positive_integer

    if interval_selection not in ("exact", "lowest", "highest") or (
            method != "interval" and interval_selection != "exact"):
        raise ValueError("Only interval searches accept lowest or highest selection.")
    interval_info = {}
    V, free, K, M = _dense_step(step, max_free_dofs)
    n = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    k = _positive_integer(step.modes, name="modes")
    hz = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
    sizes = dict(interval=2, proximity=k, lanczos=1, arnoldi=1)
    if (method not in sizes or hz.shape != (sizes[method],) or not np.isfinite(hz).all()
            or hz.min() < 0 or np.any(np.diff(hz) <= 0)):
        raise ValueError("Check method and count/order of non-negative frequencies_hz.")
    from ._modal import _checked_residuals, _relative_residuals, _symmetric
    symmetry_tolerance = 1.e-12
    for name, matrix in (("stiffness", K), ("mass", M)):
        if not _symmetric(matrix, rtol=symmetry_tolerance):
            raise ValueError(f"Real finite symmetric {name} required.")
    Z = None
    if type(remove_rigid) is not bool:
        raise TypeError("remove_rigid must be a boolean.")
    rigid_info = {}
    if remove_rigid:
        if n != len(free) or relations is not None:
            raise ValueError("Rigid projection requires a free solid without relations.")
        relations, rigid_info = _rigid_constraints(V, step, K, M)
    if relations is not None:
        C = np.asarray(relations)
        if (C.ndim != 2 or C.shape[1] != n or np.iscomplexobj(C) or not np.isfinite(C).all()
                or len(C) >= len(free)):
            raise ValueError("Provide real finite relations with one column per full DOF.")
        Z = null_space(C[:, free])
        if Z.shape[1] != len(free)-len(C):
            raise ValueError("Relations must be independent after applying essential BCs.")
        K, M = (Z.T @ A @ Z for A in (K, M))
        if remove_rigid:
            try:
                np.linalg.cholesky(K)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Check for disconnected bodies or residual mechanisms.") from exc
    np.linalg.cholesky(M)
    shifts = (2*np.pi*hz)**2
    if method == "interval":
        vals, X = eigh(K, M, subset_by_value=tuple(shifts), driver="gvx")
        if len(vals) < k or (interval_selection == "exact" and len(vals) != k):
            raise ValueError(f"Interval contains {len(vals)} modes, requested {k}.")
    elif method == "proximity":
        pairs = [_inverse_iteration(K, M, s) for s in shifts]
        vals = np.array([p[0] for p in pairs])
        X = np.column_stack([p[1] for p in pairs])
    else:
        solver = eigs if method == "arnoldi" else eigsh
        if k >= len(K)-int(method == "arnoldi"):
            raise ValueError("Too many modes for iterative search; use an interval.")
        v0 = np.random.default_rng(0).normal(size=len(K))
        vals, X = solver(K, M=M, k=k, sigma=shifts[0], v0=v0, which="LM")
        vals, X = np.real_if_close(vals), np.real_if_close(X)
        if np.iscomplexobj(vals) or np.iscomplexobj(X):
            raise ValueError("Search produced complex eigenpairs.")
    order = np.argsort(vals)
    vals, X = vals[order], X[:, order]
    X /= np.sqrt(np.sum(X*(M@X), axis=0))
    if not np.allclose(X.T@M@X, np.eye(len(vals)), atol=1.e-6):
        raise ValueError("Search returned duplicate or non-orthogonal modes; adjust shifts.")
    limit = ModalSolveInfo.residual_tolerance
    KX, MX = K @ X, M @ X
    corrections = {}
    if method == "interval":
        # GVX bisection can lose relative accuracy at the low end of a wide
        # spectrum. Re-evaluate on the SAME vectors, only within roundoff at
        # the largest coordinate Rayleigh scale. Never change the search band.
        raw = _relative_residuals(KX, MX * vals)
        if np.any(raw > limit):
            scale = np.max(np.abs(K.diagonal() / M.diagonal()))
            bound = len(K) * np.finfo(float).eps * scale
            for i in np.flatnonzero(np.isfinite(raw) & (raw > limit)):
                value = (X[:, i] @ KX[:, i]) / (X[:, i] @ MX[:, i])
                if (np.isfinite(bound) and abs(value - vals[i]) <= bound
                        and shifts[0] < value <= shifts[1]):
                    corrections[str(i + 1)] = {"eigenvalue": float(vals[i]), "residual": float(raw[i])}
                    vals[i] = value
    res = _checked_residuals(KX, MX * vals, limit=limit)
    if corrections:
        order = np.argsort(vals)
        vals, X, res = vals[order], X[:, order], res[order]
        corrections = {str(j + 1): corrections[str(i + 1)] for j, i in enumerate(order)
                       if str(i + 1) in corrections}
    if method == "interval":
        start = len(vals)-k if interval_selection == "highest" else 0
        keep = slice(start, start+k)
        from ._modal import selected_clusters_are_complete

        if not np.all((vals > shifts[0]) & (vals <= shifts[1])):
            raise ValueError("Eigenpair outside the requested frequency interval.")
        candidates = np.sqrt(vals)/(2*np.pi)
        positions = list(range(start, start+k))
        cluster_tolerance = 1.e-8  # same relative eigenvalue gap as solve_dense_modes
        interval_info = dict(
            interval_selection=interval_selection, available=len(vals),
            candidates_hz=candidates.tolist(), omitted_hz=np.delete(candidates, keep).tolist(),
            selected_positions=positions, cluster_relative_tolerance=cluster_tolerance,
            selected_clusters_complete=selected_clusters_are_complete(
                vals, positions, relative_tolerance=cluster_tolerance),
        )
        vals, X, res = vals[keep], X[:, keep], res[keep]
        corrections = {str(int(i) - start): row for i, row in corrections.items()
                       if start < int(i) <= start+k}
    modes = np.zeros((n, k))
    modes[free] = X if Z is None else Z@X
    modes, _ = _orient_dense_modes(modes)
    return ModalBasis(vals, modes, res, {"method": method, "frequencies_hz": hz.tolist(),
                      "reduced_size": len(K), "residual_definition": "projected_relative",
                      "before_rayleigh_refinement": corrections,
                      "residual_tolerance": limit, "symmetry_relative_tolerance": symmetry_tolerance,
                      **interval_info, **rigid_info})
