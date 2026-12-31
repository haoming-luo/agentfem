# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent CST reference; no DOLFINx, AgentFEM, or archived arrays for the solve."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

L, E, p, beta = 100., 2.e11, 1.e5, .001



def solve(n, nu, alternate=False):
    # Generate the topology, element strain-displacement matrix and plane-strain law.
    h = L/n
    a = np.arange(n+1)*h
    X = np.column_stack([q.ravel() for q in np.meshgrid(a, a)])
    t = []
    for i in range(n*n):
        j = i//n * (n+1) + i%n
        a,b,c,d = j, j+1, j+n+2, j+n+1
        t += [(a,b,d),(b,c,d)] if alternate and (i % n) % 2 else [(a,b,c),(a,c,d)]
    T = np.array(t)
    dof = (2*T[:,:,None]+np.arange(2)).reshape(-1,6)
    M = np.concatenate([np.ones((*T.shape,1)), X[T]], axis=2)
    det = np.linalg.det(M)
    assert np.allclose(det,h*h)
    B = np.zeros((len(T),3,6))
    B[:,0,0::2] = B[:,2,1::2] = np.linalg.inv(M)[:,1]
    B[:,1,1::2] = B[:,2,0::2] = np.linalg.inv(M)[:,2]
    mu = E/(2*(1+nu))
    lam = 2*mu*nu/(1-2*nu)
    D = np.array([[lam+2*mu,lam,0],[lam,lam+2*mu,0],[0,0,mu]])
    Ke = (B.transpose(0,2,1) @ D @ B)*det[:,None,None]/2
    rows = np.repeat(dof,6,axis=1)
    cols = np.tile(dof,(1,6))
    K = coo_matrix((Ke.ravel(), (rows.ravel(),cols.ravel()))).tocsc()

    # Independent traction = sigma*n, with two RHS for hydrostatic and deviatoric parts.
    # The deviatoric stress is equilibrated and exactly attainable by a quadratic field.
    rhs = np.zeros((2*len(X),2))
    for i in range(n):
        for j,k in ((i,i+1), (n+(n+1)*i,n+(n+1)*(i+1)),
                    (len(X)-1-i,len(X)-2-i), ((i+1)*(n+1),i*(n+1))):
            dx,dy = X[k]-X[j]
            normal = np.array([dy,-dx])/h
            for q in (j,k):
                x,y = X[q]
                sigma_dev = 2*p*beta*np.array([[-x,y],[y,x]])
                forces = np.column_stack([-p*normal,sigma_dev@normal])
                for v in (j,k):
                    rhs[2*v:2*v+2] += h*(2 if v==q else 1)/6 * forces
    np.testing.assert_allclose(rhs.reshape(-1,2,2).sum(axis=0),0,atol=1e-7)
    free = np.ones(2*len(X),bool)
    free[0] = False
    free[1::2] = (X[:,0]!=0) & (X[:,1]!=0)
    U = np.zeros_like(rhs)
    U[free] = splu(K[free,:][:,free]).solve(rhs[free])
    eps = B @ U[dof]
    sigma = D @ eps
    szz = lam*(eps[:,0]+eps[:,1])
    mean = (sigma[:,0]+sigma[:,1]+szz)/3

    # Exact solution for the *deviatoric* load alone, at the actual finite nu.
    # It satisfies every displacement condition; div=0, mean stress=0.
    x,y = X.T
    g = p*beta/mu
    exact = g*np.column_stack([(y*y-x*x)/2,x*y]).ravel()
    W = 4*mu*g*g*L**4/3
    # The P1 trace interpolant is not quadratic. Integrate exact boundary
    # traction work separately by two-point Gauss on each complete edge.
    work = 0.
    for s in (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)):
        for x0,y0,nx,ny in ((L*s,0.,0.,-1.),(L,L*s,1.,0.),
                             (L*s,L,0.,1.),(0.,L*s,-1.,0.)):
            t = 2*p*beta*np.array([-x0*nx+y0*ny,y0*nx+x0*ny])
            v = g*np.array([(y0*y0-x0*x0)/2,x0*y0])
            work += (L/2)*(v@t)
    np.testing.assert_allclose(work,2*W,rtol=1e-12)
    strain = (B @ exact[dof,None])[:,:,0]
    div = strain[:,0] + strain[:,1]
    np.testing.assert_allclose(abs(div),g*h/2,rtol=1e-10)
    bulk = lam+2*mu/3
    penalty = .5*bulk*(div**2)@(det/2)
    residual = np.max(abs((K@U-rhs)[free]))/np.max(abs(rhs[free]))
    metrics = dict(dev_exact_corner_um=exact[-1]*1e6, dev_exact_energy_J=W,
                   dev_CST_energy_J=U[:,1]@rhs[:,1]/2,
                   interpolation_bulk_penalty_over_exact_energy=penalty/W,
                   interpolation_abs_mean_Pa=bulk*g*h/2,
                   hydro_corner_um=U[-1,0]*1e6, dev_corner_um=U[-1,1]*1e6,
                   hydro_min_Pa=mean[:,0].min(), hydro_max_Pa=mean[:,0].max(),
                   dev_min_Pa=mean[:,1].min(), dev_max_Pa=mean[:,1].max(),
                   free_force_relative_residual=residual)
    return X,T,U.sum(axis=1).reshape(-1,2),mean,metrics
