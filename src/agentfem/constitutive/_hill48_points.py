# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Internal, independent Hill48 plastic returns on ordered point lanes."""
import numpy as np


def _plastic_gradient(x,old):
    D = np.zeros((len(x),3,3))
    D[:,0,0],D[:,1,1] = x[:,0],x[:,1]
    D[:,2,2] = -x[:,0]-x[:,1]
    D[:,0,1] = D[:,1,0] = x[:,2]
    D[:,0,2] = D[:,2,0] = x[:,3]
    D[:,1,2] = D[:,2,1] = x[:,4]
    d,V = np.linalg.eigh(D)
    return ((V*np.exp(d)[:,None,:])@V.swapaxes(1,2))@old


def _elastic_response(fe,material,invt=None):
    mu = material.young/(2*(1+material.poisson))
    bulk = material.young/(3*(1-2*material.poisson))
    U,s,Vt = np.linalg.svd(fe)
    logs = np.log(s)
    principal = 2*mu*(logs-logs.mean(axis=1,keepdims=True))+bulk*logs.sum(axis=1,keepdims=True)
    M = (Vt.swapaxes(1,2)*principal[:,None,:])@Vt
    dev = M.diagonal(axis1=1,axis2=2)-M[:,2,2,None]
    t = (.5*(M+M.swapaxes(1,2)))[:,[0,0,1],[1,2,2]]
    n = dev@material.law.normal.T
    q = np.sqrt(np.maximum(0.,(dev*n).sum(axis=1)+(t*t*material.law.shear).sum(axis=1)))
    normal = np.column_stack((n,.5*t*material.law.shear))
    normal = np.divide(normal,q[:,None],out=np.zeros_like(normal),where=q[:,None]!=0)
    P = ((U*principal[:,None,:])@U.swapaxes(1,2)@invt if invt is not None else None)
    return q,normal,P


def _state(x,F,old,material,*,with_stress=True):
    fp = _plastic_gradient(x,old)
    q,normal,P = _elastic_response(F@np.linalg.inv(fp),material,
        np.linalg.inv(F).swapaxes(1,2) if with_stress else None)
    return fp,q,normal,P


def _evaluate(x,F,old,p,material,*,with_stress=True):
    fp,q,n,P = _state(x,F,old,material,with_stress=with_stress)
    sy = np.interp(p+x[:,5],material._ep,material._sy)
    r = np.column_stack((x[:,:5]-x[:,5,None]*n[:,[0,1,3,4,5]],(q-sy)/material.young))
    return r,fp,P


def _plastic_return(F,old,p,material):
    x = np.zeros((len(p),6))
    _,q,n,_ = _state(x,F,old,material,with_stress=False)
    sy = np.interp(p,material._ep,material._sy)
    size = np.maximum((q-sy)/material.young,np.finfo(float).eps)
    J = np.broadcast_to(np.eye(6),(len(p),6,6)).copy()
    J[:,:5,5] = -n[:,[0,1,3,4,5]]
    J[:,5,:5] = -np.column_stack((n[:,0]-n[:,2],n[:,1]-n[:,2],2*n[:,3:]))/(1+material.poisson)
    J[:,5,5] = -(np.interp(p+size,material._ep,material._sy)-sy)/(material.young*size)
    r = np.zeros_like(x)
    r[:,5] = (q-sy)/material.young
    ids = np.arange(len(p))
    done = []
    for _ in range(8):
        if not len(ids):
            break
        try:
            step = np.linalg.solve(J[ids],-r[ids,:,None])[...,0]
        except np.linalg.LinAlgError:
            break
        good = (np.isfinite(step).all(axis=1) & (x[ids,5]+step[:,5]>0)
                & (abs(step).max(axis=1)<=np.minimum(1.,64*size[ids])) & ((step*step).sum(axis=1)>0))
        ids,step = ids[good],step[good]
        if not len(ids):
            break
        trial = x[ids]+step
        new,_,_ = _evaluate(trial,F[ids],old[ids],p[ids],material,with_stress=False)
        accepted = abs(new).max(axis=1)<=8*np.finfo(float).eps
        done.extend(ids[accepted])
        x[ids] = trial
        keep = (~accepted) & (np.linalg.norm(new,axis=1)<np.linalg.norm(r[ids],axis=1))
        ids,step,new = ids[keep],step[keep],new[keep]
        diff = new-r[ids]-(J[ids]@step[:,:,None])[...,0]
        J[ids] += diff[:,:,None]*step[:,None,:]/(step*step).sum(axis=1)[:,None,None]
        r[ids] = new
    ids = np.asarray(done,dtype=int)
    return ids,x[ids]


def _refine_returns(F,old,p,material):
    """Independent Newton corrections within one calibrated hardening segment.

    A corner crossing, singular batch or stalled lane goes to the bounded
    reference solve. Neither the yield test nor its residual gate changes.
    """
    x = np.zeros((len(p),6))
    seg = np.searchsorted(material._ep,p,side="right")
    ids = np.flatnonzero((seg>0) & (seg<len(material._ep)))
    done = []
    h = 1e-7
    basis = np.eye(6)[:5]*h
    probes = np.concatenate((basis,-basis))
    for _ in range(5):
        if not len(ids):
            break
        z = x[ids]
        _,q,n,_ = _state(z,F[ids],old[ids],material,with_stress=False)
        flow = n[:,[0,1,3,4,5]]
        sy = np.interp(p[ids]+z[:,5],material._ep,material._sy)
        r = np.column_stack((z[:,:5]-z[:,5,None]*flow,(q-sy)/material.young))
        rr = _evaluate((z[:,None]+probes).reshape(-1,6),F[ids].repeat(10,0),
                       old[ids].repeat(10,0),p[ids].repeat(10),material,
                       with_stress=False)[0].reshape(-1,10,6)
        J = np.empty((len(ids),6,6))
        J[:,:,:5] = ((rr[:,:5]-rr[:,5:])/(2*h)).swapaxes(1,2)
        J[:,:5,5] = -flow
        k = seg[ids]
        J[:,5,5] = -(material._sy[k]-material._sy[k-1])/(
            material.young*(material._ep[k]-material._ep[k-1]))
        try:
            trial = z+np.linalg.solve(J,-r[...,None])[...,0]
        except np.linalg.LinAlgError:
            break
        safe = (np.isfinite(trial).all(axis=1) & (trial[:,5]>0)
                & (p[ids]+trial[:,5]<material._ep[k]) & (abs(trial[:,:5]).max(axis=1)<1))
        ids,trial,r = ids[safe],trial[safe],r[safe]
        if not len(ids):
            break
        new = _evaluate(trial,F[ids],old[ids],p[ids],material,with_stress=False)[0]
        accepted = abs(new).max(axis=1)<=8*np.finfo(float).eps
        x[ids] = trial
        done.extend(ids[accepted])
        ids = ids[(~accepted) & (np.linalg.norm(new,axis=1)<np.linalg.norm(r,axis=1))]
    ids = np.asarray(done,dtype=int)
    return ids,x[ids]


def _plastic_tangent(x,F,old,p,material):
    dx,df = 1e-7*np.maximum(1.,abs(x)),1e-7*np.maximum(1.,abs(F.reshape(-1,9)))
    xx = np.repeat(x[:,None,:],30,axis=1)
    ff = np.repeat(F[:,None,:,:],30,axis=1).reshape(-1,30,9)
    xx[:,:6] += dx[:,None,:]*np.eye(6)
    xx[:,6:12] -= dx[:,None,:]*np.eye(6)
    ff[:,12:21] += df[:,None,:]*np.eye(9)
    ff[:,21:] -= df[:,None,:]*np.eye(9)
    # 30 centered probes have just 11 distinct plastic gradients and 19
    # distinct total gradients. Reuse those inverses within this call only.
    ip = [0,1,2,3,4,6,7,8,9,10,5]
    pm = [0,1,2,3,4,10,5,6,7,8,9,10]+[10]*18
    fg = ff.reshape(-1,30,3,3)
    invp = np.linalg.inv(_plastic_gradient(xx[:,ip].reshape(-1,6),
                                          old.repeat(11,axis=0))).reshape(-1,11,3,3)
    invt = np.linalg.inv(fg[:,11:]).swapaxes(-1,-2)
    q,n,pp = _elastic_response((fg@invp[:,pm]).reshape(-1,3,3),material,
                               invt[:,[0]*12+list(range(1,19))].reshape(-1,3,3))
    z = xx.reshape(-1,6)
    sy = np.interp(p.repeat(30)+z[:,5],material._ep,material._sy)
    rr = np.column_stack((z[:,:5]-z[:,5,None]*n[:,[0,1,3,4,5]],(q-sy)/material.young))
    out = np.column_stack((rr,pp.reshape(-1,9))).reshape(-1,30,15)
    jx = ((out[:,:6]-out[:,6:12])/(2*dx[:,:,None])).swapaxes(1,2)
    jf = ((out[:,12:21]-out[:,21:])/(2*df[:,:,None])).swapaxes(1,2)
    return jf[:,6:]-jx[:,6:]@np.linalg.solve(jx[:,:6],jf[:,:6])


def _hencky_tangent(u, b, invt, P, mu, bulk, *, radial=None):
    """dP/dF at fixed history. The optional J2 return acts on trial Kirchhoff stress."""
    gap = b[:,:,None]-b[:,None,:]
    kernel = 2/(b[:,:,None]+b[:,None,:])
    lb = np.log(b)
    np.divide(lb[:,:,None]-lb[:,None,:],gap,out=kernel,
              where=np.abs(gap)>1e-6*np.maximum(b[:,:,None],b[:,None,:]))
    basis = np.eye(9).reshape(9,3,3)
    H = basis@invt.swapaxes(1,2)[:,None]
    ut,u = u.swapaxes(1,2)[:,None],u[:,None]
    half = (ut@H@u)*b[:,None,None,:]
    dtau = mu*(u@(kernel[:,None]*(half+half.swapaxes(2,3)))@ut)
    dtau += (bulk-2*mu/3)*np.trace(H,axis1=2,axis2=3)[:,:,None,None]*np.eye(3)
    if radial is not None:
        dev, q, dp, slope = radial
        # Coaxial logarithmic return: q = 3 mu dp + yield(p + dp).
        # Only the deviator changes. Differentiate through the converged
        # increment, including the slope of the active hardening segment.
        mean = np.trace(dtau,axis1=2,axis2=3)[:,:,None,None]/3
        dq = (1.5/q[:,None])*np.einsum("nij,nkij->nk",dev,dtau)
        factor = 3*mu/q
        change = factor*(1/(3*mu+slope)-dp/q)
        dtau -= (factor*dp)[:,None,None,None]*(dtau-mean*np.eye(3))
        dtau -= (change[:,None]*dq)[:,:,None,None]*dev[:,None]
    return ((dtau-P[:,None]@basis.swapaxes(1,2))@invt[:,None]).reshape(-1,9,9).swapaxes(1,2)


def _return_tangent(x, F, old, p, material, P, spectrum):
    """Use the trial spectrum only on smooth, exactly isotropic J2 segments."""
    if spectrum is None:
        return _plastic_tangent(x,F,old,p,material)
    u, s, principal = spectrum
    dp = x[:,5]
    ep, sy = material._ep, material._sy
    end = p+dp
    k = np.searchsorted(ep,end,side="right") - 1
    right = np.minimum(k+1,len(ep)-1)
    slope = np.zeros_like(dp)
    np.divide(sy[right]-sy[k], ep[right]-ep[k], out=slope, where=right!=k)
    mu = material.young/(2*(1+material.poisson))
    bulk = material.young/(3*(1-2*material.poisson))
    d = principal - principal.mean(axis=1,keepdims=True)
    q = np.sqrt(1.5*np.sum(d*d,axis=1))
    # Keep the original centred convention at a corner. Check the radial
    # identity before specializing; never change the yield classifier.
    probe = 1e-7*np.maximum(1.,dp)
    smooth = ((end-ep[k]>probe) & ((k==right) | (ep[right]-end>probe))
              & (np.abs(q-3*mu*dp-np.interp(end,ep,sy)) <= 128*np.finfo(float).eps*material.young))
    result = np.empty((len(F),9,9))
    if smooth.any():
        i = smooth
        dev = (u[i]*d[i,None,:])@u[i].swapaxes(1,2)
        result[i] = _hencky_tangent(u[i],s[i]**2,np.linalg.inv(F[i]).swapaxes(1,2),
                                    P[i],mu,bulk,radial=(dev,q[i],dp[i],slope[i]))
    if not smooth.all():
        i = ~smooth
        result[i] = _plastic_tangent(x[i],F[i],old[i],p[i],material)
    return result


def plastic_points(F,old,p,material,*,spectrum=None):
    """Return only converged lane indices; others use the original bounded solver."""
    ids,x = _plastic_return(F,old,p,material)
    remaining = np.ones(len(p),dtype=bool)
    remaining[ids] = False
    remaining = np.flatnonzero(remaining)
    if len(remaining):
        j,z = _refine_returns(F[remaining],old[remaining],p[remaining],material)
        ids,x = np.r_[ids,remaining[j]],np.concatenate((x,z))
    if not len(ids):
        return None
    F,old,p = F[ids],old[ids],p[ids]
    _,fp,P = _evaluate(x,F,old,p,material)
    trial = None if spectrum is None else tuple(a[ids] for a in spectrum)
    tangent = _return_tangent(x,F,old,p,material,P,trial)
    sigma = P@F.swapaxes(1,2)/np.linalg.det(F)[:,None,None]
    # Both callers already validate the complete response. Do not build and
    # immediately unpack a second set of scalar records for yielded points.
    history = np.column_stack((fp.reshape(len(ids), 9), p + x[:, 5]))
    return ids, .5 * (sigma + sigma.swapaxes(1, 2)), tangent, history
