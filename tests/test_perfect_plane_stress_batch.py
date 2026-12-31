# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Plane stress batch vs independent three-dimensional radial return."""
import numpy as np
import pytest

from agentfem.constitutive import J2LinearIsotropicHardening, J2PlasticState
from agentfem.constitutive.plasticity import _plane_stress_update


@pytest.mark.parametrize("nu", [0., .3, .48])
def test_batch_states_and_tangents(nu):
    law = J2LinearIsotropicHardening(210.e9, nu, 250.e6)
    eps = np.array([[0.,0.,0.],[1.e-5,0.,0.],[.003,-.001,.002],[-.01,-.005,-.001]])
    pe = np.zeros_like(eps)
    states = [J2PlasticState() for _ in eps]
    i, j = np.array([0,1,0]),np.array([0,1,1])
    for scale in (1., .95, -.8, 1.5):
        snapshot = pe.copy()
        s,D,trial = law.perfect_plane_stress_batch(eps*scale, pe)
        np.testing.assert_array_equal(pe,snapshot)
        for k, (x,y,g) in enumerate(eps*scale):
            tensor = np.array([[x,g/2,0.],[g/2,y,0.],[0.,0.,0.]])
            r = _plane_stress_update(law, tensor, states[k])
            states[k] = r.state
            np.testing.assert_allclose(s[k], r.stress[i,j], rtol=2.e-9, atol=.01)
            C = r.algorithmic_tangent[i[:,None],j[:,None],i,j]
            np.testing.assert_allclose(D[k], C, rtol=2.e-8, atol=5.)
            np.testing.assert_allclose(trial[k], r.state.plastic_strain[i,j]*[1,1,2], atol=1.e-12)
        pe = trial


def test_batch_contract():
    law = J2LinearIsotropicHardening(210.e9, .3, 250.e6)
    s,D,p = law.perfect_plane_stress_batch([.01,0.,0.],[0.,0.,0.])
    assert s.shape == p.shape == (3,) and D.shape == (3,3)
    with pytest.raises(ValueError, match="matching"):
        law.perfect_plane_stress_batch(np.zeros((2,3)), np.zeros(3))
    with pytest.raises(ValueError, match="matching"):
        law.perfect_plane_stress_batch([np.nan,0.,0.],np.zeros(3))
    with pytest.raises(ValueError, match="zero hardening"):
        J2LinearIsotropicHardening(210.e9,.3,250.e6,1.e9).perfect_plane_stress_batch(s,p)


def test_dkt_bending_patch_and_space_guard():
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    from agentfem import fields, mesh, operators

    domain = mesh.rectangular_surface((0.,0.,0.), (2.,1.,0.), (4,3), comm=MPI.COMM_SELF)
    shell = fields.shell(domain, interpolation="DKT")
    # w = x²/2 + xy. The director change is -grad(w).
    shell.displacement.interpolate(lambda x: np.vstack((0*x[0],0*x[0],.5*x[0]**2+x[0]*x[1])))
    shell.rotation.interpolate(lambda x: np.vstack((x[0],-x[0]-x[1],0*x[0])))
    ref = ufl.as_matrix([[-1.,-1.,0.],[-1.,0.,0.],[0.,0.,0.]])
    k = operators.dkt_curvature(shell.value)
    assert fem.assemble_scalar(fem.form(ufl.inner(k-ref,k-ref)*ufl.dx(degree=2))) < 1.e-20
    with pytest.raises(ValueError,match="DKT"):
        operators.dkt_curvature(fields.shell(domain).trial)
