# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Flat, small-rotation DKT/constant-strain membrane; plane-stress J2."""

import numpy as np
import ufl
from dolfinx import fem
from scipy.sparse import coo_matrix

from .. import elements, fields
from ..constitutive import J2LinearIsotropicHardening
from ..constitutive.quadrature import _cell_expression
from ._linear_shell import dkt_curvature
from ._shell_path import ShellLoadPath


def _basis_expression(shell):
    """DKT membrane/curvature columns at the three edge midpoints."""
    translation, _ = ufl.split(shell.trial)
    def engineering(a):
        return (a[0,0], a[1,1], 2*a[0,1])
    strain = engineering(ufl.sym(ufl.grad(translation)))
    bend = engineering(dkt_curvature(shell.trial))
    return ufl.as_vector(strain + bend), np.array([[.5, 0.], [0., .5], [.5, .5]])


def _basis(shell, domain):
    n = domain.topology.index_map(2).size_local
    G = _cell_expression(*_basis_expression(shell)).eval(domain, np.arange(n, dtype=np.int32))
    vertices = domain.geometry.x[domain.geometry.dofmaps[0]]
    jac = np.cross(vertices[:,1]-vertices[:,0], vertices[:,2]-vertices[:,0])[:,2]
    if not np.isfinite(jac).all() or np.any(jac == 0):
        raise ValueError("Degenerate DKT triangle.")
    # z always increases along global Z, independently of mesh cell ordering.
    G[:,:,3:,:] *= np.sign(jac)[:,None,None,None]
    return G, np.abs(jac)/6.


class DKTAssembly(ShellLoadPath):
    """Five physical DOFs per vertex. The unused drilling slot is eliminated."""

    def __init__(self, domain, material, thickness, layers, *, thickness_rule="simpson",
                 local_gradients=False):
        if not isinstance(material, J2LinearIsotropicHardening):
            raise ValueError("DKT requires J2LinearIsotropicHardening (H >= 0).")
        if (domain.comm.size != 1 or domain.geometry.dim != 3
                or domain.topology.cell_name() != "triangle"
                or np.unique(domain.geometry.x[:,2]).size != 1):
            raise ValueError("DKT plasticity requires a serial flat XY triangular midsurface.")
        self.z, self.weights = elements.thickness_quadrature(
            thickness, layers=layers, rule=thickness_rule)
        self.z.setflags(write=False)
        self.weights.setflags(write=False)
        self.thickness_rule = thickness_rule
        self.material, self.thickness, self.domain = material, float(thickness), domain
        shell = fields.shell(domain, interpolation="DKT")
        self.state = shell.value
        if not isinstance(local_gradients, bool):
            raise TypeError("local_gradients must be a boolean.")
        self.local_gradients = local_gradients
        self._tail = np.zeros_like(self.state.x.array) if local_gradients else None
        self.drilling = np.asarray(shell.space.sub(1).sub(2).collapse()[1], dtype=np.int32)
        self._G, self._area_weight = _basis(shell, domain)
        self._dofs = shell.space.dofmap.list
        if local_gradients:
            # Verify the layout used by the translation differences in _strain.
            space, parent = shell.space.sub(0).collapse()
            first = 3 * space.dofmap.list[:, :, None] + np.arange(3)
            if space.dofmap.bs != 3 or not np.array_equal(
                    self._dofs[:, :9], np.asarray(parent).ravel()[first].reshape(-1, 9)):
                raise ValueError("Local DKT gradients require three leading P1 translation blocks.")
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

    def _strain(self, x, tail=None):
        values = x[self._dofs]
        if self.local_gradients:
            # P1 translations precede P1 rotations. Remove one constant
            # translation per triangle before combining high and low parts.
            translations = values[:, :9].reshape(-1, 3, 3)
            translations -= translations[:, :1].copy()
            if tail is not None:
                low = tail[self._dofs]
                delta = low[:, :9].reshape(-1, 3, 3)
                delta -= delta[:, :1].copy()
                values += low
        q = np.einsum("cpij,cj->cpi", self._G, values)
        return q[:,:,None,:3] + self.z[:,None]*q[:,:,None,3:]

    def _resultants(self, stress):
        return (np.einsum("cpli,l->cpi", stress, self.weights),
                np.einsum("cpli,l->cpi", stress, self.z*self.weights))

    def section_response(self):
        """Read the current layer fields without updating history.

        Strain and stress: [cell, edge midpoint, section point, xx/yy/xy].
        Shear is engineering strain and physical stress. N and M integrate
        stress and z*stress about the midsurface, per unit width. The caller
        must not mutate the state vector between acceptance and this read.
        """
        eps = self._strain(self.state.x.array, self._tail)
        stress, _, _, _ = self.material.plane_stress_batch(eps, self._plastic, self._peeq)
        N, M = self._resultants(stress)
        return dict(z=self.z.copy(), weights=self.weights.copy(), strain=eps, stress=stress, N=N, M=M)

    def assemble(self, x, *, tail=None):
        """Residual, tangent and uncommitted section history from the same trial."""
        G, z, w = self._G, self.z, self.weights
        stress, D, pe, peeq = self.material.plane_stress_batch(self._strain(x, tail), self._plastic, self._peeq)
        # Retain membrane/bending coupling as individual layers yield.
        N, M = self._resultants(stress)
        A, B, C = (np.einsum("cplij,l->cpij", D, weight) for weight in (w,z*w,z*z*w))
        section = np.block([[A,B],[B,C]])
        local = (G.swapaxes(-2,-1) @ section @ G).sum(axis=1)*self._area_weight[:,None,None]
        r = np.zeros_like(x)
        np.add.at(r, self._dofs, np.einsum("cpij,cpi,c->cj", G, np.concatenate((N,M),axis=-1),
                                            self._area_weight))
        K = coo_matrix((local.ravel(),self._ij), shape=(x.size,x.size)).tocsr()
        K.eliminate_zeros()
        return r, K, (pe, peeq)

    def commit(self, x, plastic, time, *, tail=None):
        if self.local_gradients:
            self._tail[:] = 0. if tail is None else tail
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
