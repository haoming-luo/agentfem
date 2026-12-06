"""Hill's quadratic yield measure in orthonormal material axes (not a return map)."""
import numpy as np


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
        i,j = np.triu_indices(3,1)
        t = s[i,j]
        n = self.normal @ d
        v = np.sqrt(max(0., d @ n + (t*self.shear) @ t))
        grad = np.zeros_like(s)
        if v:
            np.fill_diagonal(grad,n/v)
            grad[i,j] = grad[j,i] = self.shear*t/(2*v)
        return v, grad
