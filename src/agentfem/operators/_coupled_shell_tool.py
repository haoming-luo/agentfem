# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Experimental serial equilibrium with one translating, force-controlled tool."""

import numpy as np
from time import perf_counter
import ufl
from dolfinx import fem
from scipy.sparse.linalg import splu


def coupled_tool_increment(shell,work,bcs,*,travel,reaction,target,bracket,predictor,
                           force_atol,sheet_atol,time,dt,max_iterations,timers=None):
    """Eliminate one tool unknown by a Schur complement, not a force-only search.

    The caller owns the physical load and reaction forms. No symmetry of
    their coupling derivatives is assumed (e.g. in the presence of friction).
    Neither material history nor tool travel is committed during line search.
    """
    state = shell.state
    if state.function_space.mesh.comm.size != 1:
        raise ValueError("Joint shell/tool equilibrium currently supports one MPI rank.")
    lo,hi = bracket
    if (not np.isfinite([lo,hi,target,sheet_atol,force_atol,time,dt]).all()
            or lo>=hi or min(sheet_atol,force_atol,dt)<=0 or max_iterations<1
            or not np.isclose(time-shell.accepted_time,dt,rtol=1e-12,atol=0.)):
        raise ValueError("Invalid force-controlled increment.")
    h0 = float(travel.value)
    initial_h = predictor if predictor is not None and lo<=predictor<=hi else h0
    if not lo<=initial_h<=hi:
        raise ValueError("Joint solve requires a starting tool position inside the travel bounds.")
    stamp = perf_counter()
    marker = ufl.variable(travel)
    def dh(form):
        return ufl.diff(ufl.replace(form,{travel:marker}),marker)
    R,K = shell._equilibrium_forms(work)
    rform,kform = fem.form(R),fem.form(K)
    # Only external work depends explicitly on travel. The scalar reaction
    # may depend on both sheet position and tool position.
    col,row,diag = (fem.form(f) for f in
        (-dh(work),ufl.derivative(reaction,state,ufl.TestFunction(state.function_space)),dh(reaction)))
    gform = fem.form(reaction)
    if timers is not None:
        timers.update(forms=perf_counter()-stamp,section=0.,assembly=0.,linear=0.)
    history = shell.section.snapshot()
    free = np.ones(len(state.x.array),dtype=bool)
    for bc in bcs:
        free[bc.dof_indices()[0]] = False
    def evaluate():
        t = perf_counter()
        shell.refresh(time=time,dt=dt)
        t1 = perf_counter()
        result = fem.assemble_vector(rform).array[free],float(fem.assemble_scalar(gform))-target
        if timers is not None:
            timers["section"] += t1-t
            timers["assembly"] += perf_counter()-t1
        return result
    try:
        for bc in bcs:
            bc.set(state.x.array)
        travel.value = initial_h
        r,g = evaluate()
        evaluations = 1
        for it in range(max_iterations+1):
            if np.linalg.norm(r)<=sheet_atol and abs(g)<=force_atol:
                shell._accept_current(time)
                return it,evaluations
            if it == max_iterations:
                break
            t = perf_counter()
            Kmat = fem.assemble_matrix(kform).to_scipy().tocsr()[free][:,free].tocsc()
            c = fem.assemble_vector(col).array[free]
            b = fem.assemble_vector(row).array[free]
            a = float(fem.assemble_scalar(diag))
            # One tangent factorization, two linear right-hand sides.
            t1 = perf_counter()
            y,z = splu(Kmat).solve(np.column_stack((-r,c))).T
            if timers is not None:
                timers["assembly"] += t1-t
                timers["linear"] += perf_counter()-t1
            coupling = b@z
            slope = a-coupling
            if not np.isfinite(slope) or abs(slope)<=64*np.finfo(float).eps*(abs(a)+abs(coupling)):
                raise RuntimeError("Singular tool force/travel tangent.")
            step_h = (-g-b@y)/slope
            step_u = y-z*step_h
            u,h = state.x.array[free].copy(),float(travel.value)
            merit = np.hypot(np.linalg.norm(r),g)
            for cut in range(21):
                alpha = .5**cut
                trial_h = h+alpha*step_h
                if not lo<=trial_h<=hi:
                    continue
                state.x.array[free] = u+alpha*step_u
                travel.value = trial_h
                rt,gt = evaluate()
                evaluations += 1
                norm = np.linalg.norm(rt)
                if (norm<=sheet_atol and abs(gt)<=force_atol) or np.hypot(norm,gt)<merit:
                    r,g = rt,gt
                    break
            else:
                raise RuntimeError("Joint tool line search failed; increment rejected.")
        raise RuntimeError("Joint tool equilibrium not converged; increment rejected.")
    except Exception:
        travel.value = h0
        state.x.array[:] = shell._accepted_state.x.array
        state.x.scatter_forward()
        shell.section.restore(history)
        raise
