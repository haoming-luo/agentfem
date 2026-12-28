# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-history checks of the full 3-D Hill return, independent of plane stress."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentfem.constitutive import Hill48Plasticity, _hill48_points
from agentfem.constitutive._hill48 import hill_point_trial
from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput


def _material(r13=1.):
    return Hill48Plasticity(young=210000., poisson=.3, ratios=(1., 1., 1., 1., r13, 1.),
                            plastic_strain=[0., .01, .03], yield_stress=[180., 210., 225.])


def _batch(law, F, old, p):
    state = np.tile(np.r_[old.ravel(), 0.], (len(F), 1))
    state[:, 9] = p
    req = MaterialPointArrayBatchInput(np.broadcast_to(old, F.shape), F, state,
                                       law.state_schema, 1., .1)
    return law.update_array_batch(req)


def _trial(law, F, old, p, *, tangent=False):
    return hill_point_trial(F, old, p, law=law.law, young=law.young, poisson=law.poisson,
                            strength=lambda z: np.interp(z, law._ep, law._sy), tangent=tangent)


def test_spatial_j2_differentiates_nominal_stress_at_fixed_history(monkeypatch):
    # Non-coaxial history, rotated principal axes and a repeated pair of stretches.
    law = _material()
    p = np.array([.005, .015, .033])
    old = np.eye(3)
    old[0, 2], old[1, 2] = .004, -.002
    u = Rotation.from_rotvec([.5, -.2, .7]).as_matrix()
    v = Rotation.from_rotvec([-.3, .1, .2]).as_matrix()
    logs = np.array([[.002, -.001, -.001], [.0019, -.0003, -.0012], [.0018, -.0009, -.0009]])
    F = np.array([u @ np.diag(np.exp(e)) @ v.T @ old for e in logs])

    def no_probes(*args):
        pytest.fail("A smooth J2 return should not need numerical partials.")

    monkeypatch.setattr(_hill48_points, "_plastic_tangent", no_probes)
    monkeypatch.setattr(law, "update", no_probes)
    result = _batch(law, F, old, p)
    # Each slope of the table, then its constant extrapolation.
    assert (result.state_new[:, 9] > p).all()
    assert result.state_new[0, 9] < .01 < result.state_new[1, 9] < .03 < result.state_new[2, 9]
    for f, start, tangent in zip(F, p, result.consistent_tangent, strict=True):
        def nominal(delta, f=f, start=start):
            return _trial(law, f + delta, old, start)[0].ravel()

        h = 2.e-7
        fd = np.column_stack([(nominal(h*d)-nominal(-h*d))/(2*h)
                              for d in np.eye(9).reshape(9, 3, 3)])
        np.testing.assert_allclose(tangent, fd, rtol=1.e-7, atol=.002)


@pytest.mark.parametrize("r13,end", [(1., .01), (1.1, .004)])
def test_knot_and_anisotropic_shear_keep_centered_partials(monkeypatch, r13, end):
    # An axial trial has the same equivalent stress for both yield surfaces,
    # but a transverse perturbation distinguishes their tangents.
    law = _material(r13)
    mu = law.young / (2*(1+law.poisson))
    start = end - .001
    s = (end - start) + np.interp(end, law._ep, law._sy)/(3*mu)
    F = np.diag(np.exp([s, -.5*s, -.5*s]))
    old = np.eye(3)
    calls = []
    reference = _hill48_points._plastic_tangent

    def centered(*args):
        calls.append(len(args[0]))
        return reference(*args)

    monkeypatch.setattr(_hill48_points, "_plastic_tangent", centered)
    result = _batch(law, F[None], old, start)
    assert calls == [1]
    assert result.state_new[0, 9] == pytest.approx(end, abs=1.e-13, rel=0.)
    ref = _trial(law, F, old, start, tangent=True)[3]
    np.testing.assert_allclose(result.consistent_tangent[0], ref, rtol=1.e-7, atol=.002)
