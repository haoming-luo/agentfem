# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Resident material trials against the installed point laws and analytical controls."""

from dataclasses import replace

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


def _j2(extrapolation=None):
    if extrapolation is None:
        return laws.J2LinearIsotropicHardening(100., .25, .2, 3.)
    table = laws.TabulatedIsotropicHardening(
        (0., .0007, .002, .005), (.2, .205, .21, .225), extrapolation)
    return laws.J2TabulatedIsotropicHardening(100., .25, table)


def _elastic(nu=.25):
    return laws.isotropic_elastic(young=137., poisson=nu, density=2.)


def _maxwell():
    return laws.IsotropicGeneralizedMaxwell(
        21., 12., [0., 5., 2.], [3., 0., 4.], [.08, .45, 2.])


def _path():
    # First point reaches uniaxial-strain yield at .2/(2G) = .0025.
    for load in (0., .0025, .002501, .018, .017, .017, 0., -.012, .007):
        yield load * np.array([
            [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[-1, .3, .1], [.3, 1, -.4], [.1, -.4, .2]],
        ])


@pytest.mark.parametrize("nu", [.27, -.73])
def test_elastic_tensor_shear_and_stiffness_bound(backend, nu):
    xp, put = backend
    law = _elastic(nu)
    plan = bind_material(law, xp, put, 4)
    assert plan.initial_state() == plan.state_names == ()
    assert plan.modulus_bound == pytest.approx(max(137. / (1 - 2*nu), 137. / (1 + nu)))
    matrix = laws.elasticity._constant_stiffness_matrix_3d(law)
    for strain in _path():
        stress, state, ok = plan.update(put(strain), (), .2)
        assert ok and state == ()
        v = strain[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]] * [1, 1, 1, 2, 2, 2]
        ref = (v @ matrix.T)[:, [[0, 5, 4], [5, 1, 3], [4, 3, 2]]]
        np.testing.assert_allclose(stress, ref, rtol=2.e-13, atol=2.e-14)


@pytest.mark.parametrize("extrapolation", [None, "constant", "linear"])
def test_j2_onset_reversal_and_table_extrapolation(backend, extrapolation):
    xp, put = backend
    law = _j2(extrapolation)
    plan = bind_material(law, xp, put, 4)
    assert plan.modulus_bound == 200.
    assert plan.state_names == ("plastic", "peeq")
    state, previous = plan.initial_state(), [None] * 4
    onset = []
    for strain in _path():
        stress, state, ok = plan.update(put(strain), state, .2)
        assert ok and ok.shape == ()
        refs = [law.update(e, old) for e, old in zip(strain, previous, strict=True)]
        previous = [r.state for r in refs]
        plastic, peeq = state
        np.testing.assert_allclose(stress, [r.stress for r in refs], rtol=2.e-13, atol=2.e-14)
        np.testing.assert_allclose(plastic, [r.plastic_strain for r in previous],
                                   rtol=2.e-13, atol=2.e-16)
        np.testing.assert_allclose(peeq, [r.equivalent_plastic_strain for r in previous],
                                   rtol=2.e-13, atol=2.e-16)
        assert peeq[2] == 0.  # Hydrostatic point.
        onset.append(float(peeq[0]))
    assert onset[0] == onset[1] == 0. < onset[2] < .0007 < .005 < onset[3]
    assert onset[3] == onset[4] == onset[5] < onset[6] < onset[7]


def test_maxwell_reuses_only_current_increment_and_bound_spectrum(backend, monkeypatch):
    from agentfem.constitutive import _resident_material as resident
    xp, put = backend
    plan = bind_material(_maxwell(), xp, put, 4)
    other = bind_material(replace(_maxwell(), relaxation_times=[.01, .08, 1.]), xp, put, 4)
    state = plan.initial_state()
    strain = put(next(iter(_path())) + np.eye(3) * .002)
    calls = []
    factors = resident._maxwell_factors

    def compute(module, x):
        calls.append(1)
        return factors(module, x)

    monkeypatch.setattr(resident, "_maxwell_factors", compute)
    stress, candidate, ok = plan.update(strain, state, .02)
    action, valid = plan.tangent_action(strain, state, .02, strain)
    assert bool(ok) and bool(valid.all()) and len(calls) == 1
    np.testing.assert_allclose(stress, action, rtol=2.e-14)
    alternate = other.update(strain, state, .02)[0]
    assert not np.allclose(stress, alternate) and len(calls) == 2
    relaxed = plan.update(strain, candidate, .02)[0]
    assert not np.allclose(stress, relaxed) and len(calls) == 2
    for dt in (.05, .05, .02):
        replay, _, _ = plan.update(strain, state, dt)
    assert len(calls) == 4
    np.testing.assert_array_equal(stress, replay)


def test_maxwell_all_state_fields_and_variable_time(backend):
    xp, put = backend
    law = _maxwell()
    plan = bind_material(law, xp, put, 4)
    assert plan.state_names == tuple(v.name for v in law.state_schema.variables)
    assert plan.modulus_bound == 84.
    state = plan.initial_state()
    previous = [law.initial_state() for _ in range(4)]
    for i, strain in enumerate(_path()):
        dt = (.13, .07, .6)[i % 3]
        value = put(strain)
        stress, candidate, ok = plan.update(value, state, dt)
        assert ok and (candidate[-1] >= state[-1]).all()
        value[...] = 0.  # Trial state must own the accepted strain.
        refs = [law.update(old, e, dt) for e, old in zip(strain, previous, strict=True)]
        previous = [r.state_new for r in refs]
        packed = np.concatenate([np.asarray(a).reshape(4, -1) for a in candidate], axis=1)
        np.testing.assert_allclose(stress, [r.stress for r in refs], rtol=2.e-13, atol=1.e-14)
        np.testing.assert_allclose(packed, previous, rtol=2.e-12, atol=1.e-14)
        state = candidate
    assert (state[-1] > 0.).all()


def test_maxwell_dissipation_short_ramp_and_relaxation(backend):
    xp, put = backend
    law = laws.IsotropicGeneralizedMaxwell(10., 3., [8.], [0.], [1.])
    plan = bind_material(law, xp, put, 1)
    shear = .004
    strain = put(np.array([[[0., shear, 0.], [shear, 0., 0.], [0., 0., 0.]]]))
    points, weights = np.polynomial.legendre.leggauss(40)
    for dt in (1.e-13, 1.e-7, .0499999, .05, .35, 3., 10.):
        stress, state, ok = plan.update(strain, plan.initial_state(), dt)
        assert ok
        # Independent quadrature of 2*q(t)^2/(2G*tau), with two shear entries.
        q = -16. * shear * np.expm1(-dt * (1. + points) / 2.) / dt
        integral = dt * np.dot(weights, q*q) / 16.
        np.testing.assert_allclose(state[-1], [integral], rtol=3.e-12, atol=0.)
        end = -16. * shear * np.expm1(-dt) / dt
        assert float(stress[0, 0, 1]) == pytest.approx(6.*shear + end, rel=2.e-14)
        relaxed, after, ok = plan.update(strain, state, .6)
        assert ok
        target = 6.*shear + np.exp(-.6)*end
        assert float(relaxed[0, 0, 1]) == pytest.approx(target, rel=2.e-14)
        released = end**2 * (-np.expm1(-1.2)) / 16.
        np.testing.assert_allclose(after[-1] - state[-1], [released], rtol=3.e-13, atol=0.)


def _regions():
    return ((_j2(), [5, 0]), (_elastic(), [2]), (_j2("linear"), [4]),
            (_maxwell(), [3, 1]))


def test_region_views_keep_original_order_and_history_owned(backend):
    xp, put = backend
    a = np.array([0, 1, 2, 3])
    b = np.array([4, 6, 5, 7])  # Same span as a slice, with two points swapped.
    plan = bind_material(((_j2(), a), (_maxwell(), b)), xp, put, 8)
    local = bind_material(_maxwell(), xp, put, 4)
    value = np.concatenate([list(_path())[3], list(_path())[-1]])
    points = put(value.copy())
    stress, updated, valid = plan.update_points(points, plan.initial_state(), .05)
    reference, history, _ = local.update(put(value[b]), local.initial_state(), .05)
    assert valid.all()
    np.testing.assert_array_equal(np.asarray(stress)[b], reference)
    points[...] = np.nan
    for new, wanted in zip(updated[2:], history, strict=True):
        np.testing.assert_array_equal(new, wanted)
    assert all(np.isfinite(np.asarray(v)).all() for v in updated[:2])


def test_compact_regions_reject_together_then_retry(backend):
    xp, put = backend
    regions = _regions()
    plan = bind_material(regions, xp, put, 6)
    assert plan.state_names == ("R0_plastic", "R0_peeq", "R2_plastic", "R2_peeq",
                                "R3_strain", "R3_shear_overstress", "R3_bulk_overstress",
                                "R3_dissipated_energy")
    parts = [bind_material(law, xp, put, len(ids)) for law, ids in regions]
    assert plan.modulus_bound == max(part.modulus_bound for part in parts)
    separate = [part.initial_state() for part in parts]
    accepted = plan.initial_state()
    restored = bind_material(_regions(), xp, put, 6)
    assert plan.identity == restored.identity
    for strain in _path():
        batch = np.concatenate([strain, strain[:2]*.6])
        trial = batch.copy()
        trial[1, 1, 2] += .001  # Finite but unsymmetric in the final region.
        saved = [np.asarray(value).copy() for value in accepted]
        _, rejected, ok = plan.update(put(trial), accepted, .15)
        assert not ok
        for value in rejected:
            value[...] = np.nan
        for old, copy in zip(accepted, saved, strict=True):
            np.testing.assert_array_equal(old, copy)
        stress, candidate, ok = plan.update(put(batch), accepted, .15)
        assert ok
        restart = tuple(map(put, saved))
        replay, repeated, ok = restored.update(put(batch), restart, .15)
        assert ok
        np.testing.assert_array_equal(stress, replay)
        for a, b in zip(candidate, repeated, strict=True):
            np.testing.assert_array_equal(a, b)
        for i, (part, (_, ids)) in enumerate(zip(parts, regions, strict=True)):
            local, separate[i], valid = part.update(put(batch[ids]), separate[i], .15)
            assert valid
            np.testing.assert_array_equal(np.asarray(stress)[ids], local)
        for a, b in zip(candidate, sum(separate, ()), strict=True):
            np.testing.assert_array_equal(a, b)
        accepted = candidate


def test_binding_freezes_spectra_and_mapping_and_covers_restart_dependencies():
    def bind(regions, n=4):
        return bind_material(regions, np, np.copy, n)

    ids = np.array([3, 1])
    law = _maxwell()
    plan = bind(((law, ids), (_j2(), [2, 0])))
    control = bind(((_maxwell(), [3, 1]), (_j2(), [2, 0])))
    assert plan.identity == control.identity
    ids[:] = [1, 3]
    assert bind(((law, ids), (_j2(), [2, 0]))).identity != plan.identity
    law.relaxation_times[1] *= 3.
    assert bind(((law, [3, 1]), (_j2(), [2, 0]))).identity != plan.identity
    assert bind(((_maxwell(), [2, 1]), (_j2(), [3, 0]))).identity != plan.identity
    assert bind(_j2()).identity != bind(_j2(), 5).identity
    assert bind(_j2("linear")).identity != bind(_j2("constant")).identity
    assert bind(_elastic()).identity != bind(_elastic(.31)).identity
    strain = list(_path())[3]
    a, b, ok = plan.update(strain, plan.initial_state(), .1)
    c, d, valid = control.update(strain, control.initial_state(), .1)
    assert ok and valid
    np.testing.assert_array_equal(a, c)
    for left, right in zip(b, d, strict=True):
        np.testing.assert_array_equal(left, right)


def test_no_silent_law_substitution_or_incomplete_partition():
    class OtherProvider(laws.J2LinearIsotropicHardening):
        pass

    for unsupported in (object(), OtherProvider(100., .25, .3), laws.thermoelastic(
            young=100., poisson=.25, density=1., thermal_expansion=.01,
            conductivity=2., specific_heat=3.)):
        with pytest.raises(TypeError, match="Resident material"):
            bind_material(unsupported, np, np.copy, 2)
    with pytest.raises(ValueError, match="temperature history"):
        bind_material(replace(_maxwell(), shift=laws.WLFShift(300., 8., 40.)), np, np.copy, 2)
    for n in (True, 0, 2., -2):
        with pytest.raises(ValueError):
            bind_material(_elastic(), np, np.copy, n)
    for ids in ((), ([], [0, 1]), ([0], [0]), ([0, 0],), ([1],), ([0], [2]), ([-1], [0]),
                ([[0]], [1]), ([0.], [1]), ([True], [False]), ([0, True],), ([0, 1], [1])):
        with pytest.raises(ValueError):
            bind_material(tuple((_j2(), indices) for indices in ids), np, np.copy, 2)


def test_invalid_history_and_inputs_are_rejected(backend):
    xp, put = backend
    plan = bind_material(_regions(), xp, put, 6)
    strain = put(np.zeros((6, 3, 3)))
    for index, selector, value in ((0, (0, 0, 0), .1), (1, 0, -.2), (2, (0, 1, 2), .1),
                                   (3, 0, np.nan), (4, (0, 0, 2), .1), (5, (0, 0, 0, 1), .1),
                                   (6, (0, 1), .1), (7, 0, -.2)):
        state = plan.initial_state()
        state[index][selector] = value
        assert not plan.update(strain, state, .1)[-1]
    state = plan.initial_state()
    for dt in (0., -1., np.nan, np.inf, True):
        with pytest.raises(ValueError, match="time increment"):
            plan.update(strain, state, dt)
    for invalid in (strain[:-1], put(np.zeros((6, 3, 3), np.float32))):
        with pytest.raises(ValueError, match="float64"):
            plan.update(invalid, state, .1)
    with pytest.raises(ValueError, match="layout"):
        plan.update(strain, state[:-1], .1)
    with pytest.raises(ValueError, match="float64"):
        plan.update(strain, tuple(reversed(state)), .1)
    strain[-1, :, :] = np.nan
    assert not plan.update(strain, state, .1)[-1]


def test_torch_update_stays_resident(monkeypatch):
    torch = pytest.importorskip("torch")
    plan = bind_material(_regions(), torch, torch.tensor, 6)
    assert plan.identity == bind_material(_regions(), np, np.copy, 6).identity
    state = plan.initial_state()
    strain = torch.full((6, 3, 3), .005, dtype=torch.float64)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected host access during a resident material update")

    with monkeypatch.context() as patch:
        for name in ("__bool__", "__float__", "item", "cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(torch, "as_tensor", forbidden)
        patch.setattr(torch, "tensor", forbidden)
        for _ in range(3):
            stress, state, ok = plan.update(strain, state, .1)
    assert ok and ok.dtype == torch.bool and ok.ndim == 0
    assert all(x.dtype == torch.float64 and x.device == strain.device for x in (stress, *state))


def test_cuda_graph_mixed_material_replay():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    from agentfem.time._cuda_step import replay_window

    def put(value):
        return torch.as_tensor(value, device="cuda")

    plan = bind_material(_regions(), torch, put, 6)
    cpu = bind_material(_regions(), np, np.copy, 6)
    strain = np.concatenate([list(_path())[3], list(_path())[-1][:2]])
    increment = put(strain)
    state = (*plan.initial_state(), torch.isfinite(increment).all())

    def advance(previous):
        stress, fields, valid = plan.update(increment, previous[:-1], .03)
        return (*fields, previous[-1] & valid), stress

    stress = replay_window(torch, state, advance, 9, lambda *_: None)
    assert state[-1]
    history = cpu.initial_state()
    for _ in range(9):
        expected, history, ok = cpu.update(strain, history, .03)
        assert ok
    for actual, reference in zip((stress, *state[:-1]), (expected, *history), strict=True):
        np.testing.assert_allclose(actual.cpu().numpy(), reference, rtol=2.e-12, atol=2.e-14)
