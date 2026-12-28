# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Flat, small-rotation DKT/constant-strain membrane; plane-stress J2."""

import numpy as np
import ufl
from dolfinx import fem
from scipy.sparse import coo_matrix

from .. import fields
from ..constitutive import J2LinearIsotropicHardening
from ._linear_shell import dkt_curvature
from ._shell_path import ShellLoadPath


def _simpson(thickness, layers):
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError("Shell thickness must be finite and positive.")
    if type(layers) is not int or layers < 3 or layers % 2 == 0:
        raise ValueError("Use an odd number of Simpson points >= 3 for DKT.")
    a = np.full(layers, 2.)
    a[1:-1:2] = 4.
    a[[0,-1]] = 1.
    return np.linspace(-thickness/2, thickness/2, layers), a*thickness/(3*(layers-1))


def _basis(shell, domain):
    """Tabulate existing shape functions once, in membrane/curvature order."""
    translation, _ = ufl.split(shell.trial)
    def engineering(a):
        return (a[0,0], a[1,1], 2*a[0,1])
    strain = engineering(ufl.sym(ufl.grad(translation)))
    bend = engineering(dkt_curvature(shell.trial))
    expr = ufl.as_vector(strain + bend)
    n = domain.topology.index_map(2).size_local
    midpoint = np.array([[.5, 0.], [0., .5], [.5, .5]])
    G = fem.Expression(expr, midpoint).eval(domain, np.arange(n, dtype=np.int32))
    vertices = domain.geometry.x[domain.geometry.dofmaps[0]]
    jac = np.cross(vertices[:,1]-vertices[:,0], vertices[:,2]-vertices[:,0])[:,2]
    if not np.isfinite(jac).all() or np.any(jac == 0):
        raise ValueError("Degenerate DKT triangle.")
    # z always increases along global Z, independently of mesh cell ordering.
    G[:,:,3:,:] *= np.sign(jac)[:,None,None,None]
    return G, np.abs(jac)/6.


class DKTAssembly(ShellLoadPath):
    """Five physical DOFs per vertex. The unused drilling slot is eliminated."""

    def __init__(self, domain, material, thickness, layers):
        if not isinstance(material, J2LinearIsotropicHardening):
            raise ValueError("DKT requires J2LinearIsotropicHardening (H >= 0).")
        if (domain.comm.size != 1 or domain.geometry.dim != 3
                or domain.topology.cell_name() != "triangle"
                or np.unique(domain.geometry.x[:,2]).size != 1):
            raise ValueError("DKT plasticity requires a serial flat XY triangular midsurface.")
        self.z, self.weights = _simpson(thickness, layers)
        self.material, self.thickness, self.domain = material, float(thickness), domain
        shell = fields.shell(domain, interpolation="DKT")
        self.state = shell.value
        self.drilling = np.asarray(shell.space.sub(1).sub(2).collapse()[1], dtype=np.int32)
        self._G, self._area_weight = _basis(shell, domain)
        self._dofs = shell.space.dofmap.list
        self._ij = tuple(i.ravel() for i in np.broadcast_arrays(
            self._dofs[:,:,None], self._dofs[:,None,:]))
        self._plastic = np.zeros((*self._G.shape[:2], layers, 3))
        self._peeq = np.zeros(self._plastic.shape[:-1])
        self.accepted_time, self.accepted_increment = 0., 0

    @property
    def displacement(self):
        return self.state.sub(0)

    @property
    def rotation(self):
        return self.state.sub(1)

    @property
    def plastic_strain(self):
        """Committed [cell, edge midpoint, layer, xx/yy/engineering xy] data."""
        return self._plastic.copy()

    @property
    def equivalent_plastic_strain(self):
        """Accumulated plastic strain at each committed section point."""
        return self._peeq.copy()

    def assemble(self, x):
        """Residual, tangent and uncommitted section history from the same trial."""
        G, z, w = self._G, self.z, self.weights
        q = np.einsum("cpij,cj->cpi", G, x[self._dofs])
        eps = q[:,:,None,:3] + z[:,None]*q[:,:,None,3:]
        stress, D, pe, peeq = self.material.plane_stress_batch(eps, self._plastic, self._peeq)
        # Retain membrane/bending coupling as individual layers yield.
        N = np.einsum("cpli,l->cpi", stress, w)
        M = np.einsum("cpli,l->cpi", stress, z*w)
        A, B, C = (np.einsum("cplij,l->cpij", D, weight) for weight in (w,z*w,z*z*w))
        section = np.block([[A,B],[B,C]])
        local = (G.swapaxes(-2,-1) @ section @ G).sum(axis=1)*self._area_weight[:,None,None]
        r = np.zeros_like(x)
        np.add.at(r, self._dofs, np.einsum("cpij,cpi,c->cj", G, np.concatenate((N,M),axis=-1),
                                            self._area_weight))
        K = coo_matrix((local.ravel(),self._ij), shape=(x.size,x.size)).tocsr()
        K.eliminate_zeros()
        return r, K, (pe, peeq)

    def commit(self, x, plastic, time):
        self.state.x.array[:] = x
        self._plastic, self._peeq = plastic
        self.accepted_time = time
        self.accepted_increment += 1

    def write_accepted_fields(self, write_fields, *, section_fields=None):
        if section_fields is not None:
            raise ValueError("DKT exposes cell maxima and shell.plastic_strain, not layer selectors.")
        if not hasattr(self, "_pe_field"):
            V = fem.functionspace(self.domain, ("DG", 0))
            self._pe_field = fem.Function(V, name="PE_NORM_MAX")
            self._peeq_field = fem.Function(V, name="PEEQ_MAX")
        e = self._pe_field
        a,b,g = np.moveaxis(self._plastic,-1,0)
        norm = np.sqrt((2./3.)*(a*a+b*b+(a+b)**2+.5*g*g))
        ids = e.function_space.dofmap.list[:, 0]
        e.x.array[ids] = np.max(norm, axis=(1,2))
        self._peeq_field.x.array[ids] = np.max(self._peeq, axis=(1,2))
        write_fields(self.accepted_time, *self._display_fields(self.state), e, self._peeq_field)
        method = "maximum over all section and surface points"
        return {"PE_NORM_MAX": {"variable": "plastic_strain_J2_norm", "method": method},
                "PEEQ_MAX": {"variable": "equivalent_plastic_strain", "method": method}}
