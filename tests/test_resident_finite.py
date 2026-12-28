# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Controls in principal stretches, independent of the resident inverse and pivots."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from agentfem import constitutive as laws
from agentfem.constitutive._resident_material import bind_material


@pytest.fixture(params=["numpy", "torch"])
def backend(request):
    if request.param == "numpy":
        return np, np.copy
    torch = pytest.importorskip("torch")
    return torch, torch.tensor


def _rotations(n):
    rng = np.random.default_rng(364)
    q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q


@pytest.mark.parametrize("nu", [-.2, .25, .495])
def test_finite_pk1_energy_and_polar_in_rotated_principal_frames(backend, nu):
    xp, put = backend
    stretches = np.array([[1., 1., 1.], [.5, .5, .5], [2., 2., 2.],
                          [1., .5, 2.], [1.19, 1.19, .84], [.62, .75, 1.9]])
    law = laws.neo_hookean(young=170., poisson=nu, density=3.)
    n = len(stretches)
    left, right, q = np.split(_rotations(3*n), 3)
    rt = right.swapaxes(1, 2)
    f = (left * stretches[:, None, :]) @ rt
    plan = bind_material(law, xp, put, n)
    assert plan.kinematics == "finite_strain"
    assert plan.history_bytes == 0 and plan.initial_state() == ()
    assert plan.modulus_bound == plan.tangent_envelope.positive_modulus
    plan.tangent_envelope.validate_deformation(f)
    ln = np.log(stretches).sum(axis=1)
    energy = (.5 * law.mu * ((stretches**2 - 1.).sum(axis=1) - 2.*ln)
              + .5 * law.lambda_ * ln**2)
    principal = law.mu * stretches + (law.lambda_ * ln[:, None] - law.mu) / stretches
    target = (left * principal[:, None, :]) @ rt
    for rotation in (np.eye(3), q):
        values = put(rotation @ f)
        stress, history, ok = plan.update(values, (), .01)
        assert ok and history == ()
        np.testing.assert_allclose(stress, rotation @ target, atol=2.e-11, rtol=1.e-13)
        np.testing.assert_allclose(plan.energy(values, ()), energy, atol=2.e-11, rtol=2.e-13)
        r, u, ok = plan.polar(values)
        assert ok
        ref = laws.polar_strain_increment(np.broadcast_to(np.eye(3), f.shape), rotation @ f)
        np.testing.assert_allclose(r, ref.frame_new, atol=3.e-15)
        np.testing.assert_allclose(u, (right * stretches[:, None, :]) @ rt, atol=3.e-15)
        np.testing.assert_allclose(np.asarray(r) @ np.asarray(u), rotation @ f, atol=3.e-15)


def test_tiny_shear_energy_and_normal_stress_limit(backend):
    xp, put = backend
    law = laws.neo_hookean(young=125., poisson=.25)
    amplitude = np.array([0., 1.e-13, 1.e-9, .1])
    f = np.repeat(np.eye(3)[None], len(amplitude), axis=0)
    f[:, 0, 1] = amplitude
    plan = bind_material(law, xp, put, len(f))
    stress, _, ok = plan.update(put(f), (), .02)
    assert ok
    np.testing.assert_allclose(np.asarray(stress)[:, 0, 1], law.mu * amplitude, rtol=1.e-14)
    np.testing.assert_allclose(plan.energy(put(f), ()), .5 * law.mu * amplitude**2, rtol=1.e-14)


def test_reject_singular_inverted_and_out_of_domain_gradients(backend):
    xp, put = backend
    plan = bind_material(laws.neo_hookean(young=100., poisson=.25), xp, put, 2)
    values = np.array([np.eye(3), np.eye(3)])
    q = _rotations(1)[0]
    for x in (0., -1., .5-1.e-7, 2.+1.e-7, np.inf, np.nan, 1.e250):
        values[1] = np.diag([1., x, 1.])
        if np.isfinite(x):
            values[1] = q @ values[1] @ q
        f = put(values)
        assert not plan.update(f, (), .1)[-1]
        assert not plan.polar(f)[-1]
        energy = np.asarray(plan.energy(f, ()))
        assert energy[0] == 0. and np.isnan(energy[1])
    # Positive unit determinant and bounded entries do not suffice.
    values[1] = [[1., 1.9, 0.], [0., 1., 0.], [0., 0., 1.]]
    assert not plan.update(put(values), (), .1)[-1]


def test_kinematics_binding_excludes_plane_stress_and_mixed_measures():
    elastic = laws.isotropic_elastic(young=100., poisson=.25, density=1.)
    finite = laws.neo_hookean(young=100., poisson=.25)
    membrane = laws.neo_hookean_plane_stress(young=100., poisson=.25)
    plan = bind_material(elastic, np, np.copy, 2)
    assert plan.kinematics == "small_strain" and plan.tangent_envelope is None
    with pytest.raises(ValueError, match="kinematics"):
        bind_material(((finite, [0]), (elastic, [1])), np, np.copy, 2)
    with pytest.raises(TypeError, match="Resident material"):
        bind_material(membrane, np, np.copy, 2)
    f = np.stack((np.eye(3), np.eye(3)))
    with pytest.raises(ValueError, match="finite-strain"):
        plan.polar(f)
    with pytest.raises(ValueError, match="finite-strain"):
        plan.energy(f, ())
