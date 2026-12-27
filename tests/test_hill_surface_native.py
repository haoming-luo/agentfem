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


def test_small_elastic_stretches_do_not_stall_the_condensed_return(monkeypatch):
    """Avoid subtracting two nearly equal O(1) metrics late in the return."""
    from agentfem.constitutive import _surface_material

    law, req = sample()
    strains = np.array([.01134, .01753, .01823])
    f = np.repeat(np.eye(3)[None], len(strains), axis=0)
    f[:, 0, 0] += strains
    f[:, 1, 1] -= .2 * strains
    req = replace(req, deformation_gradient_new=f,
                  deformation_gradient_old=np.repeat(req.deformation_gradient_old, len(f), 0),
                  state_old=np.repeat(req.state_old, len(f), 0))
    ref = _reference_surface_batch(law, req, 1.e-13)
    monkeypatch.setattr(_surface_material, "_reference_surface_batch",
                        lambda *_: pytest.fail("Unexpected 3-D fallback"))
    F, P, A, state = law._plane_stress_batch(req, 1.e-13)
    np.testing.assert_allclose(F, ref[0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(P, ref[1].reshape(-1, 6), atol=1.e-7, rtol=1.e-9)
    np.testing.assert_allclose(state, ref[3], atol=1.e-11, rtol=0.)

    # Fixed old history; differentiate all six prescribed components.
    def derivative(h):
        def stress(delta):
            trial = f.copy()
            trial[:, :, :2] += delta.reshape(3, 2)
            return law._plane_stress_batch(replace(req, deformation_gradient_new=trial),
                                           1.e-13)[1]
        return np.stack([(stress(h*d)-stress(-h*d))/(2*h) for d in np.eye(6)], axis=2)
    fd = (4*derivative(5.e-6) - derivative(1.e-5))/3
    assert np.max(np.abs(A-fd)) <= 1.e-8 * np.max(np.abs(fd))


def test_transverse_history_or_custom_update_keeps_reference_route(monkeypatch):
    law, req = sample()
    history = req.state_old.copy()
    history[0, 2] = .002
    assert law._plane_stress_batch(replace(req, state_old=history), 1.e-13) is None
    assert law._plane_stress_batch(req, 1.e-15) is None
    monkeypatch.setattr(law, "update_array_batch", lambda _: None)
    assert law._plane_stress_batch(req, 1.e-13) is None


def test_mixed_admission_replays_only_ineligible_points(monkeypatch):
    from agentfem.constitutive import _surface_material
    law, req = sample()
    f = np.repeat(np.eye(3)[None], 5, axis=0)
    f[:, 0, 0] = [1., 1.001, 1.008, .998, 1.004]
    history = np.repeat(req.state_old, 5, axis=0)
    history[[1,3], 2] = [.001, -.002]
    mixed = replace(req, deformation_gradient_old=np.repeat(req.deformation_gradient_old, 5, axis=0),
                    deformation_gradient_new=f, state_old=history, temperature=np.arange(5.),
                    field_variables=np.arange(10.).reshape(5,2))
    ref = _reference_surface_batch(law, mixed, 1.e-13)
    seen = []

    def replay(material, part, tolerance):
        seen.append(part.temperature.tolist())
        np.testing.assert_array_equal(part.field_variables, mixed.field_variables[[1,3]])
        return _reference_surface_batch(material, part, tolerance)

    monkeypatch.setattr(_surface_material, "_reference_surface_batch", replay)
    actual = law._plane_stress_batch(mixed, 1.e-13)
    assert seen == [[1.,3.]]
    for a,b,tol in zip(actual,ref,(1.e-11,1.e-7,2.e-3,1.e-11)):
        np.testing.assert_allclose(a,b.reshape(a.shape),rtol=1.e-8,atol=tol)

    # The second row in the replay subset is the fourth original row.
    from agentfem._trial_failures import MaterialReturnError
    def reject(material, part, tolerance):
        raise MaterialReturnError("return failed", {"residual_inf": .01}, point_id=1)
    monkeypatch.setattr(_surface_material, "_reference_surface_batch", reject)
    with pytest.raises(MaterialReturnError) as caught:
        law._plane_stress_batch(mixed, 1.e-13)
    assert caught.value.point_id == 3


@pytest.mark.parametrize("exponent", [6, 8])
def test_installed_sheet_kernel_large_return_and_unload(exponent, monkeypatch):
    """Exercise the extension in installed Linux and macOS wheel checks."""
    from agentfem.constitutive import BarlatLianPlasticity, _barlat_reference

    assert callable(native.barlat)
    law = BarlatLianPlasticity(
        young=206000., poisson=.3, r0=1.79, r45=1.51, r90=2.27, exponent=exponent,
        plastic_strain=(0., .1), yield_stress=(165., 300.))
    t = np.diag([.976, 1.034, 1.])[:, :2]
    expected = _barlat_reference.plane_return(law, t, law.state_schema.initial_state())
    monkeypatch.setattr(_barlat_reference, "plane_return", lambda *a: pytest.fail("Native rejected"))
    result = law.plane_stress(t)
    np.testing.assert_allclose(result.tangent.ravel(), expected[6:42], atol=1.e-6, rtol=1.e-8)
    np.testing.assert_allclose(result.state_new, expected[42:52], atol=1.e-12)
    fp = result.state_new[:9].reshape(3, 3)
    unloaded = law.plane_stress(fp[:, :2], state_old=result.state_new)
    np.testing.assert_allclose(unloaded.first_piola, 0., atol=1.e-7)


@pytest.mark.parametrize("mixed", [False, True])
def test_transverse_corrections_keep_history_and_individual_stopping_times(mixed, monkeypatch):
    from agentfem.constitutive import _surface_material

    law, req = sample()
    f = np.repeat(np.eye(3)[None], 16, axis=0)
    history = np.repeat(req.state_old, len(f), axis=0)
    history[:, 2] = .0002
    if mixed:
        f[0, 0, 2] = history[0, 2]  # Already equilibrated; stop this point immediately.
    frozen = history.copy()
    group = replace(req, deformation_gradient_new=f, deformation_gradient_old=f.copy(),
                    state_old=history)
    ref = _reference_surface_batch(law, group, 1.e-13)
    monkeypatch.setattr(_surface_material, "_reference_surface_batch",
                        lambda *_: pytest.fail("All transverse corrections can use arrays"))
    common = law._plane_stress_batch(group, 1.e-13)
    assert common is not None
    for actual, expected in zip(common, ref, strict=True):
        np.testing.assert_array_equal(actual, expected.reshape(actual.shape))
    np.testing.assert_array_equal(history, frozen)
