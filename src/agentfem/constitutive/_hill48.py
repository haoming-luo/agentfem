# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research Hill48 yield measure and finite-strain material-point reference."""
import numpy as np

from ._sheet_history import SheetHistory
from .._trial_failures import MaterialReturnError

_SHEAR_I, _SHEAR_J = np.triu_indices(3, 1)
_FLOW_I = np.array([0,1,0,0,1])
_FLOW_J = np.array([0,1,1,2,2])
# Central-difference layout: +/- six local unknowns, then +/- nine F entries.
_LOCAL_ROWS = np.arange(12)
_ALL_ROWS = np.r_[_LOCAL_ROWS,np.full(18,12)]
_PLASTIC_ROWS = np.array([0,1,2,3,4,6,7,8,9,10,12])
_PLASTIC_MAP = np.array([0,1,2,3,4,10,5,6,7,8,9,10,10])


class Hill48:
    def __init__(self, ratios):
        """Ratios in 11,22,33,12,13,23 order; shear reference is yield/sqrt(3)."""
        r = np.asarray(ratios, dtype=float)
        if r.shape != (6,) or not np.isfinite(r).all() or (r <= 0).any():
            raise ValueError("Expected six positive finite yield ratios.")
        a, b, c, xy, xz, yz = 1/r**2
        f, g, h = (b+c-a)/2, (a+c-b)/2, (a+b-c)/2
        self.normal = np.array([[a,-h,-g],[-h,b,-f],[-g,-f,c]])
        if np.linalg.eigvalsh(self.normal)[1] <= np.finfo(float).eps*max(a,b,c)*32:
            raise ValueError("Hill yield form must be positive on deviatoric stresses.")
        self.shear = 3*np.array([xy,xz,yz])

    def response(self, stress):
        """Return equivalent stress and its tensor derivative (double contraction)."""
        s = np.asarray(stress, dtype=float)
        if s.shape != (3,3) or not np.isfinite(s).all() or not np.array_equal(s,s.T):
            raise ValueError("Expected a finite symmetric 3x3 stress in material axes.")
        d = s.diagonal() - s[2,2]  # remove the hydrostatic null mode first
        i,j = _SHEAR_I, _SHEAR_J
        t = s[i,j]
        n = self.normal @ d
        v = np.sqrt(max(0., d @ n + (t*self.shear) @ t))
        grad = np.zeros_like(s)
        if v:
            np.fill_diagonal(grad,n/v)
            grad[i,j] = grad[j,i] = self.shear*t/(2*v)
        return v, grad


def _elastic_tangent(F, old, P, mu, bulk):
    """Differentiate tau = mu log(Be) + lambda log(Je) I at fixed history."""
    inv = np.linalg.inv(F)
    fe = F @ np.linalg.inv(old)
    U,s,_ = np.linalg.svd(fe)
    b = s*s
    gap = b[:,None]-b
    # Coalescing principal stretches: the log divided difference tends
    # to the reciprocal stretch squared, independent of the eigenbasis.
    kernel = 2/(b[:,None]+b)
    np.divide(np.log(b)[:,None]-np.log(b),gap,out=kernel,
              where=np.abs(gap)>1e-6*np.maximum(b[:,None],b))
    H = np.eye(9).reshape(9,3,3) @ inv
    half = (U.T @ H @ U)*b
    dtau = mu*(U @ (kernel*(half+half.transpose(0,2,1))) @ U.T)
    dtau += (bulk-2*mu/3)*np.trace(H,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    return (dtau @ inv.T - P @ np.eye(9).reshape(9,3,3).transpose(0,2,1) @ inv.T).reshape(9,9).T


def hill_point_trial(F, Fp_old, p_old, *, law, young, poisson, strength, tangent=False,
                     _batch_jacobian=False):
    """Private multiplicative, zero-plastic-spin backward exponential reference.

    Fp maps reference material axes to the intermediate frame. Evaluate the
    associated normal there from Mandel stress, not global Cauchy stress.
    Returns nominal stress and trial state; never mutates the supplied history.
    """
    from scipy.optimize import least_squares

    F, old = np.asarray(F, float), np.asarray(Fp_old, float)
    if any(a.shape != (3,3) or not np.isfinite(a).all() or np.linalg.det(a) <= 0
           for a in (F,old)):
        raise ValueError("Expected orientation-preserving finite deformation gradients.")
    if not np.isclose(np.linalg.det(old),1.,atol=1e-8,rtol=0):
        raise ValueError("Plastic history must preserve volume.")
    if not (np.isfinite(young) and young > 0 and -1 < poisson < .5 and np.isfinite(p_old) and p_old >= 0):
        raise ValueError("Invalid elastic constants or accumulated plastic strain.")
    mu, bulk = young/(2*(1+poisson)), young/(3*(1-2*poisson))

    def state(a,gradient,*,with_stress=True):
        D = np.array([[a[0],a[2],a[3]], [a[2],a[1],a[4]], [a[3],a[4],-a[0]-a[1]]])
        lam,V = np.linalg.eigh(D)
        fp = ((V*np.exp(lam)) @ V.T) @ old
        fe = gradient @ np.linalg.inv(fp)
        U,s,Vt = np.linalg.svd(fe)
        log_s = np.log(s)
        principal = 2*mu*(log_s-log_s.mean()) + bulk*log_s.sum()
        mandel = (Vt.T*principal) @ Vt
        q,n = law.response(.5*(mandel+mandel.T))
        nominal = (((U*principal) @ U.T) @ np.linalg.inv(gradient).T
                   if with_stress else None)
        return nominal, fp, q, n

    zero = np.zeros(5)
    P,_,trial_q,trial_normal = state(zero,F)
    sy = float(strength(p_old))
    if not np.isfinite(sy) or sy <= 0:
        raise ValueError("Expected positive yield stress.")
    # The elastic stretches are O(1) even when their logarithms are tiny.
    # Roundoff in those stretches is amplified by the elastic modulus
    # before the trial stress is compared with yield (stress units).
    elastic_noise = 16*np.finfo(float).eps*young
    if trial_q-sy <= max(sy*1e-12,elastic_noise):
        result = (P, old.copy(), p_old)
        if tangent:
            return (*result, _elastic_tangent(F,old,P,mu,bulk))
        return result

    def residual(x,gradient=F,*,with_stress=False):
        nominal,_,q,n = state(x[:5],gradient,with_stress=with_stress)
        r = np.empty(15 if with_stress else 6)
        r[:5] = x[:5]-x[5]*n[_FLOW_I,_FLOW_J]
        r[5] = (q-strength(p_old+x[5]))/young
        if with_stress:
            r[6:] = nominal.ravel()
        return r

    # Scale the plastic unknowns with the elastic overstress. In unscaled
    # units TRF nudges a zero multiplier off its lower bound by 1e-10
    # even if the plastic correction required at first yield is smaller.
    size = max((trial_q-sy)/young,np.finfo(float).eps)
    # Start with the elastic directional stiffness. Update that small local
    # matrix by secants; accept only the full constitutive residual. Near a
    # corner or a noncontracting trial use the bounded reference solve.
    n = trial_normal
    J = np.eye(6)
    J[:5,5] = -n[[0,1,0,0,1],[0,1,1,2,2]]
    J[5,:5] = (-2*mu/young)*np.array([n[0,0]-n[2,2],n[1,1]-n[2,2],2*n[0,1],2*n[0,2],2*n[1,2]])
    J[5,5] = -(strength(p_old+size)-sy)/(young*size)
    x = np.zeros(6)
    r = np.r_[np.zeros(5), (trial_q-sy)/young]
    converged = False
    for _ in range(8):
        try:
            step = np.linalg.solve(J,-r)
        except np.linalg.LinAlgError:
            break
        if (not np.isfinite(step).all() or x[5]+step[5] <= 0
                or np.max(np.abs(step)) > min(1.,64*size) or step@step == 0):
            break
        candidate = x+step
        updated = residual(candidate)
        if np.max(np.abs(updated)) <= 8*np.finfo(float).eps:
            x,converged = candidate,True
            break
        if not np.linalg.norm(updated) < np.linalg.norm(r):
            break
        J += np.outer(updated-r-J@step,step)/(step@step)
        x,r = candidate,updated
    if not converged:
        solve = least_squares(lambda y: residual(size*y)/size, np.r_[np.zeros(5),1.],
                          jac=lambda y: (_hill_partials(size*y,F,old,p_old,law,mu,bulk,young,strength,with_stress=False)
                                         if _batch_jacobian and type(law) is Hill48 else _central_matrix(residual,size*y)),
                          bounds=([-np.inf]*5+[0.],np.inf),
                          ftol=None, xtol=1e-13, gtol=1e-13, max_nfev=120)
        x = size*solve.x
    if not converged and not np.isfinite(size * solve.fun).all():
        raise FloatingPointError("Nonfinite Hill material-point residual.")
    if not converged and (not solve.success or np.max(np.abs(size*solve.fun)) > 1e-10):
        replay = dict(F=F.tolist(), Fp_old=old.tolist(), p_old=float(p_old),
                      trial_q=float(trial_q), old_strength=float(sy),
                      status=int(solve.status), nfev=int(solve.nfev),
                      residual_inf=float(np.max(np.abs(size*solve.fun))))
        raise MaterialReturnError("Hill material-point return did not converge.", replay)
    P,fp,_,_ = state(x[:5],F)
    result = (P,fp,p_old+x[5])
    if not tangent:
        return result
    # Linearize the converged local equations at fixed OLD history. These
    # numerical partial derivatives require no additional return solves.
    # Each perturbation gives both local equations and nominal stress.
    # Use the same physical perturbations as the separate differences.
    if type(law) is Hill48:
        # Same centered differences, evaluated together.
        dX,dF = _hill_partials(x,F,old,p_old,law,mu,bulk,young,strength,with_stress=True)
        Rx,Px = np.split(dX,[6])
        RF,PF = np.split(dF,[6])
    else:
        Rx,Px = np.split(_central_matrix(lambda y: residual(y,with_stress=True),x),[6])
        RF,PF = np.split(_central_matrix(lambda f: residual(x,f.reshape(3,3),with_stress=True),F.ravel()),[6])
    return (*result, PF - Px @ np.linalg.solve(Rx,RF))


def _hill_partials(x,F,old,p_old,law,mu,bulk,young,strength,*,with_stress):
    """Same centered differences for the bounded return and the algorithmic tangent."""
    dx = 1e-7*np.maximum(1.,abs(x))
    xx = np.vstack((x+np.diag(dx),x-np.diag(dx),x))
    # The multiplier and the nine F components do not change Fp.
    xx_map = xx[_PLASTIC_ROWS]
    D = np.zeros((11,3,3))
    D[:,0,0],D[:,1,1] = xx_map[:,0],xx_map[:,1]
    D[:,2,2] = -xx_map[:,0]-xx_map[:,1]
    D[:,0,1] = D[:,1,0] = xx_map[:,2]
    D[:,0,2] = D[:,2,0] = xx_map[:,3]
    D[:,1,2] = D[:,2,1] = xx_map[:,4]
    lam,V = np.linalg.eigh(D)
    invfp = np.linalg.inv(((V*np.exp(lam)[:,None,:])@V.swapaxes(1,2))@old)
    indices = _ALL_ROWS if with_stress else _LOCAL_ROWS
    ff = F[None]
    if with_stress:
        df = 1e-7*np.maximum(1.,abs(F.ravel()))
        ff = np.concatenate((np.broadcast_to(F,(12,3,3)),
            (F.ravel()+np.diag(df)).reshape(9,3,3),(F.ravel()-np.diag(df)).reshape(9,3,3)))
    U,s,Vt = np.linalg.svd(ff@invfp[_PLASTIC_MAP[indices]])
    logs = np.log(s)
    stress = 2*mu*(logs-logs.mean(axis=1,keepdims=True))+bulk*logs.sum(axis=1,keepdims=True)
    M = (Vt.swapaxes(1,2)*stress[:,None,:])@Vt
    d = M.diagonal(axis1=1,axis2=2)-M[:,2,2,None]
    t = .5*(M+M.swapaxes(1,2))[:,[0,0,1],[1,2,2]]
    normal = d@law.normal.T
    equiv = np.sqrt(np.maximum(0.,(d*normal).sum(axis=1)+(t*t*law.shear).sum(axis=1)))
    deriv = np.column_stack((normal[:,:2],.5*t*law.shear))
    deriv = np.divide(deriv,equiv[:,None],out=np.zeros_like(deriv),where=equiv[:,None]!=0)
    strengths = np.full(13,float(strength(p_old+x[5])))
    strengths[5],strengths[11] = strength(p_old+xx[5,5]),strength(p_old+xx[11,5])
    rr = np.column_stack((xx[indices,:5]-xx[indices,5,None]*deriv,(equiv-strengths[indices])/young))
    if not with_stress:
        return ((rr[:6]-rr[6:12])/(2*dx[:,None])).T
    nominal = (U*stress[:,None,:])@U.swapaxes(1,2)@np.linalg.inv(ff).swapaxes(1,2)
    out = np.column_stack((rr,nominal.reshape(-1,9)))
    return ((out[:6]-out[6:12])/(2*dx[:,None])).T, ((out[12:21]-out[21:])/(2*df[:,None])).T


def _central_matrix(evaluate, at):
    cols = []
    for i in range(at.size):
        step = np.zeros_like(at)
        step[i] = 1e-7*max(1.,abs(at[i]))
        cols.append(((evaluate(at+step)-evaluate(at-step))/(2*step[i])).ravel())
    return np.column_stack(cols)


class HillPointMaterial(SheetHistory):
    """Tabulated finite-strain Hill plasticity; accepts material data, not a steel grade."""

    name = "Hill48 logarithmic point reference"

    @staticmethod
    def ratios_from_lankford(*, r0, r45, r90, shear13=1., shear23=1.):
        """Associated Hill48 ratios from width/thickness plastic strain ratios.

        Axis 1 follows rolling. Normalize by its tensile yield stress and by
        that stress divided by sqrt(3) for shear. In-plane tests cannot
        determine the two transverse shear ratios. Both default to unity.
        """
        values = np.asarray([r0, r45, r90, shear13, shear23], dtype=float)
        if values.shape != (5,) or not np.isfinite(values).all() or (values <= 0.).any():
            raise ValueError("Expected positive finite Lankford values and transverse shear ratios.")
        r0, r45, r90, shear13, shear23 = map(float, values)
        # H/G=r0, H/F=r90, N/(F+G)-1/2=r45, G+H=1.
        g = 1./(1.+r0)
        h = r0*g
        f = h/r90
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratios = np.sqrt([1., 1./(f+h), 1./(f+g), 1.5/(r45+.5)/(f+g)])
        result = (*map(float, ratios), shear13, shear23)
        if not np.isfinite(result).all() or min(result) <= 0.:
            raise ValueError("Lankford data lead to unrepresentable yield ratios.")
        return result

    def __init__(self, *, young, poisson, ratios, plastic_strain, yield_stress):
        from .user_material import MaterialTangentConvention
        self._init_table(young, poisson, plastic_strain, yield_stress, "agentfem.hill48_point")
        self.law = Hill48(ratios)
        self._ratios = tuple(map(float, ratios))
        self.tangent_convention = MaterialTangentConvention.first_piola_deformation_gradient()

    def as_dict(self):
        """Identify the frozen constitutive law when restoring layer history."""
        return dict(model="hill48-logarithmic-point.v1", young=float(self.young),
                    poisson=float(self.poisson), ratios=list(self._ratios),
                    plastic_strain=self._ep.tolist(), yield_stress=self._sy.tolist())

    def update(self, point):
        from .user_material import MaterialPointOutput
        F,old = point.deformation_gradient_new,point.state_old
        P,fp,p,A = hill_point_trial(F,old[:9].reshape(3,3),old[9],law=self.law,
            young=self.young,poisson=self.poisson,strength=lambda x: np.interp(x,self._ep,self._sy),
            tangent=True,_batch_jacobian=True)
        sigma = P @ F.T/np.linalg.det(F)
        return MaterialPointOutput((sigma+sigma.T)/2,A,np.r_[fp.ravel(),p],
            tangent_convention=self.tangent_convention,state_schema=self.state_schema)

    def _surface_backend(self, schema, tolerance):
        if (type(self.law) is not Hill48
                or tolerance < 1.e-13 or schema != self.state_schema
                or any(key in vars(self) for key in
                       ("update", "update_batch", "update_array_batch", "_batch_fields"))
                or not 0 <= self.poisson <= .45
                or not all(.6 <= ratio <= 1.6 for ratio in self._ratios)):
            return None
        try:
            from agentfem import _hill_surface
        except ImportError:
            return None
        return _hill_surface

    def _affine_sections(self, g, old, z, weights, pool=None, *, repair=None, linearize=True):
        """Integrate one ordered batch, optionally without the assembly derivative."""
        if (type(self) is not HillPointMaterial
                or "_surface_normal_guess" in vars(self) or "_plane_stress_batch" in vars(self)):
            return None
        module = self._surface_backend(self.state_schema, 1.e-13)
        kernel = "_section_force_mask" if not linearize and hasattr(module, "_section_force_mask") else "_section_mask"
        backend = getattr(module, kernel, None)
        if backend is None or not np.isfinite(old).all() or not np.isfinite(g).all():
            return None
        count = len(g)
        f = np.empty((count, len(z), 3, 3))
        state = np.empty_like(old)
        force = np.empty((count, 12))
        tangent = np.empty((count, 12, 12)) if kernel == "_section_mask" else None
        n = self.law.normal
        g = np.ascontiguousarray(g)

        def block(s):
            extra = () if tangent is None else (tangent[s],)
            return backend(g[s], old[s], self._ep, self._sy, z, weights,
                           f[s], state[s], force[s], *extra, self.young, self.poisson,
                           n[0, 0], n[1, 1], n[0, 1], self.law.shear[0])

        width = max(1, 4096//len(z))
        early = replacement = None
        if pool is None or count <= width:
            flags = block(slice(None))
        else:
            blocks = (slice(i, i+width) for i in range(0, count, width))
            pending = pool.map(block, blocks)
            # A transverse plastic shear is never admissible in the flat
            # reduction. Integrate these sections in 3D while blocks run.
            # The native admission mask remains authoritative.
            if repair is not None:
                shear = (old[:, :, 2] != 0.) | (old[:, :, 5] != 0.)
                shear |= (old[:, :, 6] != 0.) | (old[:, :, 7] != 0.)
                early = np.flatnonzero(shear.any(axis=1))
                if len(early):
                    replacement = repair(early)
            flags = b"".join(pending)
        valid = np.frombuffer(flags, dtype=np.bool_)
        if not valid.all():
            if repair is None or not valid.any():
                return None
            ids = np.flatnonzero(~valid)
            if early is None or not np.array_equal(early, ids):
                replacement = repair(ids)
            if replacement is None:
                return None
            f[ids], force[ids], corrected, state[ids] = replacement
            if tangent is not None:
                tangent[ids] = corrected
        return f, force, tangent, state

    def _plane_stress_batch(self, request, tolerance):
        """Condense normal stretch in the return itself for aligned flat sections."""
        _hill_surface = self._surface_backend(request.state_schema, tolerance)
        if _hill_surface is None:
            return None
        f = request.deformation_gradient_new.copy(order="C")
        # One contiguous row: 6 nominal stresses, 6x6 condensed derivative,
        # 10 state components and a positive transverse-column multiplier.
        values = np.empty((len(f), 53))
        n = self.law.normal
        _hill_surface.batch(f, request.state_old, self._ep, self._sy, values,
                            self.young, self.poisson, n[0,0], n[1,1], n[0,1], self.law.shear[0])
        ok = values[:,52] > 0
        if not ok.any() and request.point_count < 8:
            return None
        if ok.all():
            f[:,:,2] = np.cross(f[:,:,0], f[:,:,1])*values[:,52,None]
        else:
            # Native admission is pointwise. Never consume an uninitialised
            # output row or replace transverse history with an aligned state.
            from dataclasses import replace
            from ._surface_material import _reference_surface_batch, _batched_surface_return
            subset = replace(request, **{
                key: getattr(request,key)[~ok] for key in (
                    "deformation_gradient_new", "deformation_gradient_old", "state_old",
                    "temperature", "temperature_increment", "field_variables")
                if getattr(request,key) is not None})
            try:
                common = (_batched_surface_return(self, subset, tolerance)
                          if subset.point_count >= 8 else None)
                F,P,A,Z = common if common is not None else _reference_surface_batch(self, subset, tolerance)
            except MaterialReturnError as exc:
                if exc.point_id is not None:
                    exc.point_id = int(np.flatnonzero(~ok)[exc.point_id])
                raise
            f[ok,:,2] = np.cross(f[ok,:,0], f[ok,:,1])*values[ok,52,None]
            f[~ok] = F
            values[~ok,:6] = P.reshape(-1,6)
            values[~ok,6:42] = A.reshape(-1,36)
            values[~ok,42:52] = Z
        return f, values[:,:6], values[:,6:42].reshape(-1,6,6), values[:,42:52]

    def _surface_normal_guess(self,tangents,committed):
        """Traction-free transverse column for the frozen plastic map.

        Completing F=[T,c] so its elastic left stretch has the surface
        normal as an eigenvector fixes the tangential part of c. Zero
        transverse Hencky stress then fixes its normal component. Plastic
        loading still requires the unchanged return and plane-stress solve.
        """
        fp = committed[...,:9].reshape(*committed.shape[:-1],3,3)
        area_vector = np.cross(tangents[...,0],tangents[...,1])
        area = np.linalg.norm(area_vector,axis=-1)
        if np.any(area<=0) or not np.isfinite(area).all():
            raise ValueError("Degenerate surface tangent columns.")
        # lambda/(2mu+lambda)=nu/(1-nu).
        ratio = self.poisson/(1-self.poisson)
        # For a block-diagonal plastic map the last row of Fp^-1 is
        # (0,0,1/Fp33). No dense 3x3 inverses are needed. Require exact
        # zeros: even small transverse shear takes the general path.
        if not (fp[..., :2, 2].any() or fp[..., 2, :2].any()):
            stretch = fp[..., 2, 2]
            det = (fp[..., 0, 0]*fp[..., 1, 1] - fp[..., 0, 1]*fp[..., 1, 0])*stretch
            if (np.all(stretch > 0) and np.all(det > 0) and np.isfinite(det).all()):
                height = np.exp((1-ratio)*np.log(stretch) - ratio*np.log(area/det))
                return area_vector*(height/area)[...,None]
        inv = np.linalg.inv(fp)
        metric = inv@inv.swapaxes(-2,-1)
        g = metric[...,2,2]
        height = np.exp(-.5*(1-ratio)*np.log(g)-ratio*np.log(area/np.linalg.det(fp)))
        shear = (tangents@metric[...,:2,2,None])[...,0]/g[...,None]
        return area_vector*(height/area)[...,None]-shear

    def update_batch(self, request):
        """Ordered independent elastic and plastic lanes, with a bounded scalar fallback."""
        from .user_material import MaterialPointOutput
        points = request.points
        F = np.stack([p.deformation_gradient_new for p in points])
        history = np.stack([p.state_old for p in points])
        stress,tangent,state = self._batch_fields(F,history,points.__getitem__)
        return tuple(MaterialPointOutput(s,a,z,tangent_convention=self.tangent_convention,
            state_schema=self.state_schema) for s,a,z in zip(stress,tangent,state,strict=True))

    def update_array_batch(self, request):
        """The same return mapping, transported through the existing array contract."""
        from .material_array_batch import MaterialPointArrayBatchOutput
        stress,tangent,state = self._batch_fields(request.deformation_gradient_new,request.state_old,
                                                 request._scalar_point)
        return MaterialPointArrayBatchOutput(stress,tangent,state,self.tangent_convention,self.state_schema)

    def _batch_fields(self,F,history,point):
        from ._hill48_points import _hencky_tangent, plastic_points
        count = len(F)
        stress,tangent,states = np.empty((count,3,3)),np.empty((count,9,9)),history.copy()
        def insert(i,value):
            stress[i],tangent[i],states[i] = value.cauchy_stress,value.consistent_tangent,value.state_new
        def scalar(i):
            try:
                insert(i,self.update(point(i)))
            except MaterialReturnError as exc:
                exc.point_id = int(i)
                raise
        fp = history[:,:9].reshape(-1,3,3)
        if (np.any(np.linalg.det(F)<=0) or np.any(np.abs(np.linalg.det(fp)-1)>1e-8)
                or np.any(history[:,9]<0) or not np.isfinite([self.young,self.poisson]).all()
                or not (self.young>0 and -1<self.poisson<.5)):
            for i in range(count):
                scalar(i)
            return stress,tangent,states
        mu,bulk = self.young/(2*(1+self.poisson)),self.young/(3*(1-2*self.poisson))
        U,s,Vt = np.linalg.svd(F@np.linalg.inv(fp))
        logs = np.log(s)
        principal = 2*mu*(logs-logs.mean(axis=1,keepdims=True))+bulk*logs.sum(axis=1,keepdims=True)
        M = (Vt.swapaxes(1,2)*principal[:,None,:])@Vt
        d = M.diagonal(axis1=1,axis2=2)-M[:,2,2,None]
        t = (.5*(M+M.swapaxes(1,2)))[:,[0,0,1],[1,2,2]]
        q = np.sqrt(np.maximum(0.,(d*(d@self.law.normal.T)).sum(axis=1)+(t*t*self.law.shear).sum(axis=1)))
        sy = np.interp(history[:,9],self._ep,self._sy)
        # Conservatively send points within roundoff of the switch to the
        # scalar classifier, not to a different yield tolerance.
        elastic = q < sy-np.maximum(sy*1e-12,16*np.finfo(float).eps*self.young)
        pending = ~elastic
        yielded = np.flatnonzero(q > sy+2*np.maximum(sy*1e-12,16*np.finfo(float).eps*self.young))
        if len(yielded):
            spectrum = None
            if (type(self.law) is Hill48 and self._ratios == (1.,)*6
                    and np.all(self.law.shear == 3.)
                    and np.array_equal(self.law.normal, 1.5*np.eye(3)-.5)):
                spectrum = U[yielded],s[yielded],principal[yielded]
            result = plastic_points(F[yielded],fp[yielded],history[yielded,9],self,spectrum=spectrum)
            if result is not None:
                j, sigma, A, updated = result
                i = yielded[j]
                stress[i], tangent[i], states[i] = sigma, A, updated
                pending[i] = False
        for i in np.flatnonzero(pending):
            scalar(i)
        ids = np.flatnonzero(elastic)
        if len(ids):
            u = U[ids]
            b = s[ids]**2
            invt = np.linalg.inv(F[ids]).swapaxes(1,2)
            tau = (u*principal[ids,None,:])@u.swapaxes(1,2)
            P = tau@invt
            sigma = tau/np.linalg.det(F[ids])[:,None,None]
            A = _hencky_tangent(u,b,invt,P,mu,bulk)
            stress[ids],tangent[ids] = .5*(sigma+sigma.swapaxes(1,2)),A
        return stress,tangent,states
