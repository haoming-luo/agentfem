# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private traction-free surface reduction of a full finite-strain material.

The two reference-tangent columns remain prescribed in a local reference
frame. Solve the third column so P[:,2]=0, then condense dP/dF. This is the
membrane/thickness part, not a transverse-shear shell formulation.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .user_material import (MaterialTangentConvention, MaterialPointBatchInput,
                            validated_material_batch_update, validated_material_update)
from .plane_stress import _norm
from .._trial_failures import MaterialReturnError

_TANGENT = np.array([0, 1, 3, 4, 6, 7])
_NORMAL = np.array([2, 5, 8])
_NN, _NT, _TN, _TT = (np.ix_(a, b) for a, b in (
    (_NORMAL, _NORMAL), (_NORMAL, _TANGENT), (_TANGENT, _NORMAL), (_TANGENT, _TANGENT)
))
_FULL_TANGENT = MaterialTangentConvention.first_piola_deformation_gradient()


@dataclass(frozen=True)
class SurfaceMaterialResponse:
    deformation_gradient: np.ndarray
    first_piola: np.ndarray
    tangent: np.ndarray
    material_response: object
    iterations: int


@dataclass(frozen=True)
class SurfaceSectionResponse:
    resultants: np.ndarray
    tangent: np.ndarray
    point_responses: tuple
    z: np.ndarray
    weights: np.ndarray


@lru_cache(maxsize=32)
def _section_rule(layers, thickness, offset):
    """Geometry of the thickness quadrature only; no material or trial state."""
    from ..elements import thickness_quadrature
    z, weights = thickness_quadrature(thickness, layers=layers, rule="gauss_legendre")
    z = offset + z
    eye = np.eye(6)
    bases = np.stack([np.column_stack((eye, position*eye)) for position in z])
    for array in (z, weights, bases):
        array.setflags(write=False)
    return z, weights, bases


def _check_affine_tangents(tangents,z):
    """Each section must describe a single midsurface gradient and director slope."""
    slope = (tangents[...,-1,:]-tangents[...,0,:])/(z[-1]-z[0])
    affine = tangents[...,:1,:]+(z-z[0])[:,None]*slope[...,None,:]
    if not np.allclose(tangents,affine,rtol=1e-12,atol=1e-13):
        raise ValueError("Section tangent gradients must be affine through reference thickness.")


def integrate_surface_section(material, requests, *, thickness, offset=0., relative_tolerance=1e-11,
                              reference_maps=None, _reduced=None):
    """Integrate 3D finite-strain layer requests into reference N and M.

    Requests follow ascending Gauss points. Their prescribed two tangent
    columns (chart derivatives before the reference metric pullback) must
    vary affinely with reference thickness. With reference_maps the
    resultants are per parameter area, including the layer Jacobian. The 12x12 tangent
    is conjugate to row-major (F_mid[:, :2], grad_director[:, :2]); it is not
    an engineering-strain 6x6 section stiffness. Trial histories stay inside
    the original material responses, for the owning procedure to commit.
    """
    requests = tuple(requests)
    if len(requests) < 2:
        raise ValueError("A surface section requires at least two Gauss points.")
    if not np.isfinite([thickness, offset]).all() or thickness <= 0:
        raise ValueError("Section thickness must be positive and offset finite.")
    z, weights, bases = _section_rule(len(requests), float(thickness), float(offset))
    tangents = (np.array([point.deformation_gradient_new[:, :2] for point in requests])
                if _reduced is None else
                np.array([r.deformation_gradient[:, :2] for r in _reduced]))
    maps = None
    if reference_maps is not None:
        # Columns of the reference layer's chart tangents in an orthonormal
        # tangent basis. The material sees physical F, not chart gradients.
        maps = np.asarray(reference_maps, dtype=float)
        if (maps.shape != (len(z), 2, 2) or not np.isfinite(maps).all()
                or np.any(np.linalg.det(maps) <= 0)):
            raise ValueError("Layer reference maps must be finite and positively oriented.")
        tangents = tangents @ maps
        weights = weights*np.linalg.det(maps)
    tangents = tangents.reshape(len(z), 6)
    _check_affine_tangents(tangents,z)
    resultant, tangent, responses = np.zeros(12), np.zeros((12, 12)), []
    for j, (point, B, weight) in enumerate(zip(requests, bases, weights)):
        try:
            response = (_reduced[j] if _reduced is not None else
                        reduce_surface_material(material, point, relative_tolerance=relative_tolerance))
        except MaterialReturnError as exc:
            exc.point_id = j
            raise
        except RuntimeError as exc:
            raise RuntimeError(f"Section layer {j}: {exc}") from exc
        if maps is not None:
            B = np.kron(np.eye(3), np.linalg.inv(maps[j]).T) @ B
        resultant += weight*B.T@response.first_piola[:, :2].ravel()
        tangent += weight*B.T@response.tangent@B
        responses.append(response)
    return SurfaceSectionResponse(resultant.reshape(2, 3, 2), tangent,
                                  tuple(responses), z.copy(), weights.copy())


def reduce_surface_material(material, point, *, relative_tolerance=1e-11,
                            maximum_iterations=30):
    """Solve for zero transverse traction and condense the fixed-old-state tangent."""
    lane = _surface_iterations(material,point,relative_tolerance,maximum_iterations)
    request = next(lane)
    while True:
        value = validated_material_update(material,request)
        try:
            request = lane.send(value)
        except StopIteration as done:
            return done.value


def _reduce_batch(material, points, tolerance, *, fresh_point=None, gradients=None):
    # Each point runs the very same Newton and backtracking rules as scalar.
    # Gather only requests still active; preserve the original layer order.
    if not points:
        return []
    _check_surface_options(material,tolerance,30)
    # Quadrature can reconstruct pristine requests from committed arrays. Give
    # the provider the disposable first requests, never those arrays. Only
    # points needing another trial require a private Newton lane.
    if fresh_point is None:
        first_requests = tuple(replace(p) for p in points)
        fresh_point = points.__getitem__
    else:
        first_requests = tuple(points)
        if gradients is None:
            raise ValueError("Owned surface requests require independent gradients.")
    values = validated_material_batch_update(material,MaterialPointBatchInput(first_requests)).responses
    finished = _initial_equilibria(points,values,tolerance,gradients=gradients)
    out = [None]*len(points)
    lanes, active = {}, []
    for i,value in enumerate(values):
        if i in finished:
            out[i] = finished[i]
            continue
        lane = _surface_iterations(material,fresh_point(i),tolerance,30,initial=value)
        lanes[i] = lane
        try:
            active.append((i,next(lane)))
        except StopIteration as done:
            out[i] = done.value
    _finish_surface_lanes(material,active,lanes,out)
    return out


def _finish_surface_lanes(material,active,lanes,out):
    while active:
        batch = MaterialPointBatchInput(tuple(request for _,request in active))
        try:
            values = validated_material_batch_update(material,batch).responses
        except MaterialReturnError as exc:
            if exc.point_id is not None:
                exc.point_id = int(active[exc.point_id][0])
            raise
        pending = []
        for (i,_),v in zip(active,values,strict=True):
            try:
                pending.append((i,lanes[i].send(v)))
            except StopIteration as done:
                out[i] = done.value
        active = pending


def _initial_equilibria(points, values, tolerance, *, gradients=None):
    """Condense unambiguously equilibrated first trials together.

    For 9x9 A, max(abs(A)) <= ||A||_F <= 9 max(abs(A)).
    Conservative bounds admit only points that pass the scalar tests; near
    either threshold the primed lane receives its original material response.
    """
    f = (np.stack([p.deformation_gradient_new for p in points])
         if gradients is None else gradients)
    a = np.stack([v.consistent_tangent for v in values])
    ids,p,reduced = _condense_equilibrated(f,a,np.stack([v.cauchy_stress for v in values]),tolerance)
    return {i: SurfaceMaterialResponse(f[i], p[i], tangent, values[i], 0)
            for i,tangent in zip(ids,reduced,strict=True)}


def _condense_equilibrated(f,a,stress,tolerance):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        p = (np.linalg.det(f)[:,None,None]*stress
             @ np.linalg.inv(f).swapaxes(1,2))
        scale = np.abs(a).max(axis=(1,2))
        normal = a[:,_NORMAL[:,None],_NORMAL]
        # Stay away from marginal residuals, singular stiffness and scales
        # where the scalar norm or tolerance might not be representable.
        upper = 10*np.maximum(scale, np.abs(p).max(axis=(1,2)))
        bound = tolerance*scale
        ok = ((2*np.abs(p[:,:,2]).max(axis=1) < bound) & (bound>0)
              & np.isfinite(upper) & np.isfinite(tolerance*upper))
        ids = np.flatnonzero(ok)
        n = normal[ids]
        ids = ids[np.linalg.eigvalsh(.5*(n+n.swapaxes(1,2)))[:,0]
                  > (640*np.finfo(float).eps)*scale[ids]]
    if not ids.size:
        return ids,p,np.empty((0,6,6))
    return ids,p,_condensed(a[ids], normal[ids])


def _condensed(a, normal):
    return (a[:, _TANGENT[:, None], _TANGENT] - a[:, _TANGENT[:, None], _NORMAL]
            @ np.linalg.solve(normal, a[:, _NORMAL[:, None], _TANGENT]))


def _check_surface_options(material, relative_tolerance, maximum_iterations):
    if material.tangent_convention != _FULL_TANGENT:
        raise ValueError("Surface reduction requires the full reference 9x9 dP/dF tangent.")
    if isinstance(relative_tolerance, (bool, np.bool_)) or not np.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError("Surface tolerance must be finite and positive.")
    if isinstance(maximum_iterations, bool) or not isinstance(maximum_iterations, int) or maximum_iterations < 1:
        raise ValueError("Surface iteration count must be a positive integer.")


def _flat_array_sections(material,request,layers,thickness,offset,tolerance):
    """Integrate flat, ordered surface sections through the standard array transport."""
    from ._hill48 import HillPointMaterial
    update = getattr(material, "_update_sheet_batch", None)
    if callable(update):
        response = update(request, tolerance)
    else:
        _check_surface_options(material,tolerance,30)
        response = (material._plane_stress_batch(request, tolerance)
                    if type(material) is HillPointMaterial else None)
        if response is None:
            response = _reference_surface_batch(material, request, tolerance)
    f, p, a, states = response
    count = len(f)//layers
    f = f.reshape(count,layers,3,3)
    prescribed = f[...,:2].reshape(count,layers,6)
    z,weights,bases = _section_rule(layers,float(thickness),float(offset))
    _check_affine_tangents(prescribed,z)
    p = p.reshape(count,layers,6,1)
    a = a.reshape(count,layers,6,6)
    resultants,tangents = np.zeros((count,12)),np.zeros((count,12,12))
    for j,(basis,weight) in enumerate(zip(bases,weights,strict=True)):
        resultants += ((weight*basis.T) @ p[:,j])[...,0]
        tangents += (weight*basis.T) @ a[:,j] @ basis
    return f,resultants,tangents,states.reshape(count,layers,material.state_schema.size)


def _batched_surface_return(material, request, tolerance):
    """Try full Newton steps while freezing each converged transverse state.

    Only for repeatable array updates. Marginal decisions or a backtrack
    restart the original per-lane algorithm.
    Each trial reads the original state, including transverse components.
    """
    from .material_array_batch import validated_material_array_batch_update

    def norms(values):
        scale = np.abs(values).max(axis=1)
        return scale * np.linalg.norm(values / np.where(scale > 0., scale, 1.)[:, None], axis=1)

    f = request.deformation_gradient_new.copy()
    previous = np.full(len(f), np.inf)
    active = np.ones(len(f), dtype=bool)
    slack = 256 * np.finfo(float).eps
    for iteration in range(4):
        response = validated_material_array_batch_update(material, replace(request, deformation_gradient_new=f))
        a = response.consistent_tangent
        p = (np.linalg.det(f)[:, None, None]*response.cauchy_stress) @ np.linalg.inv(f).swapaxes(1, 2)
        residual = p[:, :, 2]
        norm = norms(residual)
        stiffness = norms(a.reshape(len(f), -1))
        if iteration == 0:
            threshold = tolerance*np.maximum(stiffness, norms(p.reshape(len(f), -1)))
            if not np.all(np.isfinite(threshold) & (threshold > 0.)):
                return None
        if not np.all(norm[active] < previous[active]*(1.-slack)):
            return None
        nn = a[:, _NORMAL[:, None], _NORMAL]
        least = np.linalg.eigvalsh(.5*(nn + nn.swapaxes(1, 2)))[:, 0]
        if not np.all(least > slack*stiffness):
            return None
        active &= norm >= threshold*(1.-slack)
        if not active.any():
            return f, p[..., :2], _condensed(a, nn), response.state_new
        if iteration == 3 or np.any(active & (norm <= threshold*(1.+slack))):
            return None
        f[active, :, 2] += np.linalg.solve(nn[active], -residual[active, :, None])[..., 0]
        if not np.all(np.linalg.det(f) > 0.):
            return None
        previous = norm


def _reference_surface_batch(material, request, tolerance):
    from .material_array_batch import validated_material_array_batch_update
    first = validated_material_array_batch_update(material,request)
    f = request.deformation_gradient_new.copy()
    ids,p,reduced = _condense_equilibrated(f,first.consistent_tangent,first.cauchy_stress,tolerance)
    a = np.empty((len(f),6,6))
    a[ids] = reduced
    states = first.state_new.copy()
    missing = np.ones(len(f),dtype=bool)
    missing[ids] = False
    pending,lanes,out = [],{},{}
    for i in np.flatnonzero(missing):
        lane = _surface_iterations(material,request._scalar_point(i),tolerance,30,
                                   initial=first._scalar_response(i))
        lanes[i] = lane
        try:
            pending.append((i,next(lane)))
        except StopIteration as done:
            out[i] = done.value
    _finish_surface_lanes(material,pending,lanes,out)
    for i,r in out.items():
        f[i],p[i],a[i],states[i] = r.deformation_gradient,r.first_piola,r.tangent,r.material_response.state_new

    return f, p[...,:2], a, states


def _surface_iterations(material, point, relative_tolerance, maximum_iterations, *, initial=None):
    """Iterate from the original accepted history; optionally reuse its first trial."""
    _check_surface_options(material,relative_tolerance,maximum_iterations)

    def evaluate(F, response=None):
        # replace invokes MaterialPointInput validation and copies every old
        # array, so trial mutations cannot leak to the accepted request.
        if response is None:
            response = yield replace(point, deformation_gradient_new=F)
        P = np.linalg.det(F)*response.cauchy_stress@np.linalg.inv(F).T
        if not np.isfinite(P).all():
            raise ValueError("Surface nominal stress must be finite.")
        return response, P

    F = point.deformation_gradient_new.copy()
    response, P = yield from evaluate(F, initial)
    initial_tangent_norm = _norm(response.consistent_tangent)
    scale = max(initial_tangent_norm, _norm(P), np.finfo(float).tiny)
    tolerance = relative_tolerance*scale
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Surface tolerance is not representable in the supplied units.")
    for iteration in range(maximum_iterations+1):
        A = response.consistent_tangent
        normal = A[_NN]
        tangent_norm = _norm(A) if iteration else initial_tangent_norm
        if np.min(np.linalg.eigvalsh(.5*(normal+normal.T))) <= 64*np.finfo(float).eps*tangent_norm:
            raise RuntimeError("Surface transverse stiffness is singular or nonpositive; no state accepted.")
        residual = P[:, 2]
        norm = _norm(residual)
        if norm <= tolerance:
            reduced = A[_TT] - A[_TN] @ np.linalg.solve(normal, A[_NT])
            return SurfaceMaterialResponse(F.copy(), P.copy(), reduced, response, iteration)
        if iteration == maximum_iterations:
            break
        correction = np.linalg.solve(normal, -residual)
        for backtrack in range(20):
            candidate = F.copy()
            candidate[:, 2] += .5**backtrack*correction
            if np.linalg.det(candidate) <= 0:
                continue
            trial, nominal = yield from evaluate(candidate)
            if _norm(nominal[:, 2]) < norm:
                F, response, P = candidate, trial, nominal
                break
        else:
            raise RuntimeError(f"Surface line search failed; no state accepted. "
                               f"iteration={iteration}, transverse residual={norm:.8g}, "
                               f"tolerance={tolerance:.8g}, correction norm={_norm(correction):.8g}")
    raise RuntimeError("Surface iterations exhausted; no state accepted.")


__all__ = ()
