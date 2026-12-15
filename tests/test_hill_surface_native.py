# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent 3D plane-stress replays of the optional condensed return."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentfem.constitutive import Hill48Plasticity
from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput
from agentfem.constitutive._surface_material import _reference_surface_batch

native = pytest.importorskip("agentfem._hill_surface")


def sample():
    law = Hill48Plasticity(young=206000., poisson=.3,
        ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.),
        plastic_strain=[0., .005, .04], yield_stress=[167., 185., 230.])
    eye = np.eye(3)[None]
    req = MaterialPointArrayBatchInput(eye, eye, law.state_schema.initial_state()[None],
                                       law.state_schema, 1., .1)
    return law, req


def test_load_reverse_and_rotate_against_3d_return():
    law, req = sample()
    Q = Rotation.from_rotvec([1.8, -.5, .2]).as_matrix()
    for stretch, shear in [(1., 0.), (1.0001, .0001), (1.008, .003), (.998, -.001)]:
        f = Q @ np.array([[stretch, shear, 0.], [0., 1., 0.], [0., 0., 1.]])
        f[:, 2] = law._surface_normal_guess(f[None,:,:2], req.state_old)[0]
        req = replace(req, deformation_gradient_new=f[None])
        F, P, A, z = law._plane_stress_batch(req, 1.e-13)
        old_F, old_P, old_A, old_z = _reference_surface_batch(law, req, 1.e-13)
        np.testing.assert_allclose(F, old_F, rtol=0., atol=1e-11)
        np.testing.assert_allclose(P, old_P.reshape(1, 6), rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(z, old_z, rtol=0., atol=1e-11)
        np.testing.assert_allclose(A, old_A, rtol=1e-6, atol=2e-3)
        # Fixed old state, perturb all six prescribed entries independently.
        def stresses(delta, f=f, req=req):
            trial = f.copy()
            trial[:,:2] += delta.reshape(3, 2)
            data = replace(req, deformation_gradient_new=trial[None])
            return law._plane_stress_batch(data, 1.e-13)[1][0]
        h = 1.e-7
        fd = np.column_stack([(stresses(h*d)-stresses(-h*d))/(2*h) for d in np.eye(6)])
        np.testing.assert_allclose(A[0], fd, rtol=1e-6, atol=.002)
        req = replace(req, deformation_gradient_old=F, state_old=z, time=req.time+.1)


def test_transverse_history_or_custom_update_keeps_reference_route(monkeypatch):
    law, req = sample()
    history = req.state_old.copy()
    history[0, 2] = .002
    assert law._plane_stress_batch(replace(req, state_old=history), 1.e-13) is None
    assert law._plane_stress_batch(req, 1.e-15) is None
    monkeypatch.setattr(law, "update_array_batch", lambda _: None)
    assert law._plane_stress_batch(req, 1.e-13) is None
