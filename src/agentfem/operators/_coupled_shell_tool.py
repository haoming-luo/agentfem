# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Experimental serial equilibrium with one translating, force-controlled tool."""

import numpy as np
from time import perf_counter
import ufl
from dolfinx import fem
from scipy.sparse.linalg import splu
from ..backends._serial_direct import factorize
from ._bordered_step import bordered_step


def check_stretch(previous, trial):
    """Safeguard the adaptive spatial corrector before the layer return.

    Bound principal log stretches between sheet metrics by 0.012. For
    two 2x2 Gram matrices A and B, check exp(-2t) A <= B <= exp(2t) A
    by principal minors. This bound ignores finite rigid rotations.
    """
    from ..constitutive._surface_quadrature import SectionTrialRejected
    a = previous.swapaxes(-1, -2) @ previous
    b = trial.swapaxes(-1, -2) @ trial
    for m in (np.exp(.024)*a-b, b-np.exp(-.024)*a):
        if not np.isfinite(m).all() or ((m[...,0,0]<0) | (m[...,1,1]<0) |
            (m[...,0,0]*m[...,1,1]<m[...,0,1]**2)).any():
            raise SectionTrialRejected("Spatial tool trial exceeds the layer stretch increment bound.")


def _coupling_forms(state, work, travel, reaction):
    """Only the controlled tool contributes to the travel column."""
    marker = ufl.variable(travel)

    def dh(form):
        return ufl.diff(ufl.replace(form, {travel: marker}), marker)

    active = ufl.Form([i for i in work.integrals()
                       if any(c is travel for c in ufl.Form([i]).constants())])
    row = ufl.derivative(reaction, state, ufl.TestFunction(state.function_space))
    return -dh(active), row, dh(reaction), reaction


def _tool_forms(shell, work, travel, reaction):
    """Bind once per problem; never cache assembled values or tangents."""
    key = (shell.state, shell.residual, shell.jacobian, work, travel, reaction)
    previous = getattr(shell, "_tool_form_binding", None)
    if previous is not None and all(a is b for a, b in zip(key, previous[0])):
        return previous[1]
    from dolfinx import has_petsc
    r, k = shell._equilibrium_forms(work)
    coupling = _coupling_forms(shell.state, work, travel, reaction)
    if has_petsc:
        forms = tuple(fem.form(f) for f in (r, k, *coupling))
    else:
        from ..backends._compiled_forms import compile_integral
        from ..backends._serial_linear import _terms
        space = shell.state.function_space
        forms = (_terms(r, space), _terms(k, space), *(compile_integral(f, space) for f in coupling))
    shell._tool_form_binding = key, forms, _tangent_assembler(forms[1])
    return forms


def _tangent_assembler(forms):
    """Reuse a cell-only graph for a bound joint Newton system, never its values.

    Each term acts on the same complete mixed space. Facet contributions
    or different cell subsets need their own sparsity graphs.
    """
    if not isinstance(forms, tuple):
        return lambda: fem.assemble_matrix(forms).to_scipy().tocsr()
    from ..backends._serial_linear import _matrix

    terms = [form for form, _ in forms]
    if any(set(f.integral_types) != {fem.IntegralType.cell} for f in terms):
        return lambda: _matrix(forms)
    space = terms[0].function_spaces[0]
    if any(any(v != space for v in f.function_spaces) for f in terms):
        return lambda: _matrix(forms)
    # The first term may be restricted. Reuse only when the CSR graphs agree.
    matrices = [fem.create_matrix(f) for f in terms]
    native = matrices[0]
    if any(not np.array_equal(m.indptr, native.indptr) or not np.array_equal(m.indices, native.indices)
           for m in matrices[1:]):
        return lambda: _matrix(forms)

    def assemble():
        native.data.fill(0.)
        for form in terms:
            fem.assemble_matrix(native, form)
        return native.to_scipy().tocsr()

    return assemble


def coupled_tool_increment(shell,work,bcs,*,travel,reaction,target,bracket,predictor,
                           force_atol,sheet_atol,time,dt,max_iterations,timers=None,update_faces=None,
                           profile_update=None,package=None):
    """Eliminate one tool unknown by a Schur complement, not a force-only search.

    The caller owns the physical load and reaction forms. No symmetry of
    their coupling derivatives is assumed (e.g. in the presence of friction).
    Neither material history nor tool travel is committed during line search.
    """
    from ..constitutive._surface_quadrature import SectionTrialRejected
    state = shell.state
    if state.function_space.mesh.comm.size != 1:
        raise ValueError("Joint shell/tool equilibrium currently supports one MPI rank.")
    lo,hi = bracket
    if (not np.isfinite([lo,hi,target,sheet_atol,force_atol,time,dt]).all()
            or lo>=hi or min(sheet_atol,force_atol,dt)<=0 or max_iterations<1
            or not np.isclose(time-shell.accepted_time,dt,rtol=1e-12,atol=2*abs(np.spacing(time)))):
        raise ValueError("Invalid force-controlled increment.")
    h0 = float(travel.value)
    initial_h = predictor if predictor is not None and lo<=predictor<=hi else h0
    if not lo<=initial_h<=hi:
        raise ValueError("Joint solve requires a starting tool position inside the travel bounds.")
    stamp = perf_counter()
    rform,kform,col,row,diag,gform = _tool_forms(shell,work,travel,reaction)
    if isinstance(rform, tuple):
        from ..backends._serial_linear import _assemble as vector
    else:
        def vector(form):
            return fem.assemble_vector(form).array

    matrix = shell._tool_form_binding[2]
    if timers is not None:
        timers.update(forms=perf_counter()-stamp,section=0.,assembly=0.,linear=0.)
    history = shell.section.snapshot()
    free = np.ones(len(state.x.array),dtype=bool)
    for bc in bcs:
        free[bc.dof_indices()[0]] = False
    local=getattr(shell,"_local_translation",None)
    if local is not None:
        from ..kernel._local_gradient import compensated_add
        trans=local.translation[free]
    def evaluate():
        t = perf_counter()
        if update_faces is None:
            shell.refresh(time=time,dt=dt)
            if profile_update is not None:
                profile_update()
        else:
            shell.refresh(time=time,dt=dt,limit_stretch=True)
            update_faces()
        t1 = perf_counter()
        result = vector(rform)[free],float(fem.assemble_scalar(gform))-target
        if timers is not None:
            timers["section"] += t1-t
            timers["assembly"] += perf_counter()-t1
        return result
    def rejected(message, code, iteration, sheet, tool):
        from ..diagnostics import ComputationalFailure
        norm = float(np.linalg.norm(sheet))
        return ComputationalFailure(dict(code=code, stage="joint_tool_equilibrium",
            time=float(time), iterations=int(iteration),
            sheet_residual=norm if np.isfinite(norm) else None,
            tool_residual=float(tool) if np.isfinite(tool) else None,
            suggestions=["Check sheet equilibrium and the tool-force residual separately."]),
            f"{message}; increment rejected (iteration={iteration}, sheet={norm:.9g}, tool={tool:.9g}).")
    try:
        for bc in bcs:
            bc.set(state.x.array)
        travel.value = initial_h
        try:
            r,g = evaluate()
        except SectionTrialRejected as exc:
            if update_faces is None:
                raise
            raise rejected(str(exc),"AF-TOOL-PREDICTOR",0,np.nan,np.nan) from exc
        evaluations = 1
        recent = []
        for it in range(max_iterations+1):
            if np.linalg.norm(r)<=sheet_atol and abs(g)<=force_atol:
                shell._accept_current(time)
                return it,evaluations
            if it == max_iterations:
                break
            t = perf_counter()
            Kmat = matrix()[free][:,free].tocsc()
            c = fem.assemble_vector(col).array[free]
            b = fem.assemble_vector(row).array[free]
            a = float(fem.assemble_scalar(diag))
            # One tangent factorization, two linear right-hand sides.
            t1 = perf_counter()
            try:
                # Order by the adjacency graph for spatial contact. The LU
                # factorization still uses the full unsymmetric tangent.
                factor = (splu(Kmat, permc_spec="MMD_AT_PLUS_A") if update_faces is not None
                          else factorize(Kmat, package))
                step_u,step_h = bordered_step(factor.solve,r,c,b,a,g)
            except RuntimeError as exc:
                if update_faces is None:
                    raise
                raise rejected("Check initial contact and support of the force-controlled tool",
                               "AF-TOOL-SINGULAR", it,r,g) from exc
            if timers is not None:
                timers["assembly"] += t1-t
                timers["linear"] += perf_counter()-t1
            u,h = state.x.array[free].copy(),float(travel.value)
            tail=None if local is None else local.tail.x.array[free].copy()
            merit = np.hypot(np.linalg.norm(r),g)
            # A change of active contacts may temporarily increase the norm.
            # Bound nonmonotone backtracking by the last four iterates. The
            # convergence test above still requires both raw residuals.
            recent.append(merit)
            recent = recent[-4:]
            reference = merit if update_faces is None else max(recent)
            alpha = 1.
            for cut in range(21):
                trial_h = h+alpha*step_h
                if not lo<=trial_h<=hi:
                    alpha *= .5
                    continue
                if tail is None:
                    state.x.array[free] = u+alpha*step_u
                else:
                    leading, remainder=compensated_add(u,alpha*step_u+tail)
                    state.x.array[free]=leading
                    local.tail.x.array[free]=np.where(trans,remainder,0.)
                travel.value = trial_h
                evaluations += 1
                try:
                    rt,gt = evaluate()
                except SectionTrialRejected:
                    if update_faces is None:
                        raise
                    # Trial coefficients have rolled back. The next iterate
                    # evaluates all layers from the committed section again.
                    alpha *= .5
                    continue
                norm = np.linalg.norm(rt)
                if (norm<=sheet_atol and abs(gt)<=force_atol) or np.hypot(norm,gt)<reference:
                    r,g = rt,gt
                    break
                # The exact Newton direction has initial slope -2 for
                # squared residual normalized by its starting value.
                # Interpolate only rejected trials; safeguard a bad fit.
                ratio = np.hypot(norm,gt)/merit
                factor = (alpha/(ratio**2-1+2*alpha) if np.isfinite(ratio)
                          and ratio<1e150 else .5)
                alpha *= np.clip(factor,.2,.5)
            else:
                raise rejected("Joint tool line search failed","AF-TOOL-LINE-SEARCH",it,r,g)
        raise rejected("Joint tool equilibrium not converged","AF-TOOL-ITERATION-LIMIT",max_iterations,r,g)
    except Exception:
        travel.value = h0
        state.x.array[:] = shell._accepted_state.x.array
        state.x.scatter_forward()
        if local is not None:
            local.tail.x.array[:]=local.accepted_tail.x.array
        shell.section.restore(history)
        raise
