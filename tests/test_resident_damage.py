# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference work, directional failure, objectivity and transaction controls."""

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


def _law():
    # Exact binary thresholds at stretches 9/8 and 3/2.
    start, end = 17/128, 5/8
    return laws.fiber_damage(
        matrix=laws.neo_hookean(young=75., poisson=.25, density=2.),
        directions=((1., 0., 0.), (0., 1., 0.)), stiffness=(64., 32.),
        onset_energy=(32*start**2, 16*start**2), failure_energy=(32*start*end, 16*start*end))


def test_directional_loading_work_unloading_and_complete_break(backend):
    xp, put = backend
    law = _law()
    plan = bind_material(law, xp, put, 2)
    matrix = bind_material(law.matrix, xp, put, 2)
    assert plan.state_names == ("peak_strain", "damage", "dissipated_energy")
    assert plan.history_bytes == 2 * 2 * 3 * 8
    assert plan.kinematics == "finite_strain" and law.density == 2.
    history = plan.initial_state()
    work = old_e = old_q = 0.
    # Prescribe the independent piecewise linear envelope in Green strain.
    # Include every corner so trapezoids give exact reference-volume work.
    e0, ef, strength = 17/128, 5/8, 8.5
    mid = .5 * (e0 + ef)
    path = ((0., 0.), (e0, strength), (mid, strength/2),
            (mid/2, strength/4), (0., 0.), (-.1, 0.), (0., 0.),
            (mid, strength/2), (ef, 0.), (.8, 0.), (mid, 0.))
    for i, (e, q) in enumerate(path):
        stretch = np.sqrt(1. + 2.*e)
        gradients = put(np.array([np.diag([stretch, 1., 1.]), np.diag([1., stretch, 1.])]))
        stress, new, ok = plan.update(gradients, history, .1)
        base, _, _ = matrix.update(gradients, (), .1)
        assert ok and all((a >= b).all() for a, b in zip(new, history, strict=True))
        target = np.zeros((2, 3, 3))
        target[0, 0, 0], target[1, 1, 1] = stretch*q, .5*stretch*q
        np.testing.assert_allclose(stress-base, target, atol=2.e-14)
        work += .5 * (q+old_q) * (e-old_e)
        old_e, old_q = e, q
        stored = plan.energy(gradients, new) - matrix.energy(gradients, ())
        np.testing.assert_allclose(stored, [.5*q*e, .25*q*e], atol=1.e-14)
        np.testing.assert_allclose(stored + new[2].sum(axis=1), [work, .5*work], atol=1.e-14)
        np.testing.assert_array_equal(np.asarray(new[1])[[0, 1], [1, 0]], [0., 0.])
        if i == 1:
            assert (new[1] == 0.).all()
        if 2 <= i < 8:
            assert 0. < new[1][0, 0] < 1.
        if i >= 8:
            assert new[1][0, 0] == 1. and new[1][1, 1] == 1.
            np.testing.assert_array_equal(new[2], np.diag(law.failure_energy))
        history = new


def test_rotated_families_are_objective_and_conjugate_to_pk1(backend):
    xp, put = backend
    q = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
    law = replace(_law(), directions=((.6, .8, 0.), (0., .6, .8)))
    gradients = np.array([[[1.3, .16, .01], [.04, 1.12, -.12], [0., 0., 1.09]],
                          [[.82, .11, 0.], [-.12, .91, 0.], [0., .17, 1.41]]])
    plan = bind_material(law, xp, put, 2)
    old = plan.initial_state()
    p, state, ok = plan.update(put(gradients), old, .2)
    assert ok and (state[1] > 0.).any()
    kirchhoff = np.asarray(p) @ gradients.swapaxes(1, 2)
    np.testing.assert_allclose(kirchhoff, kirchhoff.swapaxes(1, 2), atol=2.e-14)
    for f, rotation in ((gradients, q), (.94 * gradients, q.T)):
        # Same accepted material coordinates, independent observer at each step.
        a, unrotated, ok = plan.update(put(f), state, .2)
        b, rotated, valid = plan.update(put(rotation @ f), state, .2)
        assert ok and valid
        np.testing.assert_allclose(b, rotation @ np.asarray(a), atol=2.e-13)
        np.testing.assert_allclose(plan.energy(put(f), unrotated),
                                   plan.energy(put(rotation @ f), rotated), atol=2.e-13)
        for x, y in zip(unrotated, rotated, strict=True):
            np.testing.assert_allclose(x, y, atol=3.e-14)

    def response(f):
        p, candidate, admissible = plan.update(put(f), old, .2)
        assert admissible
        work = plan.energy(put(f), candidate) + candidate[2].sum(axis=1)
        return np.asarray(p), np.asarray(work)

    # Differentiate loading work, including dissipation. The unloading
    # derivative would instead hold all damage variables fixed.
    derivatives, tangent = [], []
    h = 1.e-5
    for perturbation in np.eye(9).reshape(9, 3, 3):
        plus, wplus = response(gradients + h*perturbation)
        minus, wminus = response(gradients - h*perturbation)
        derivatives.append((wplus-wminus)/(2.*h))
        tangent.append((plus-minus)/(2.*h))
    np.testing.assert_allclose(p, np.stack(derivatives, axis=-1).reshape(2, 3, 3),
                               rtol=1.e-8, atol=2.e-8)
    plan.tangent_envelope.validate_response(gradients, np.stack(tangent, axis=-1).reshape(2, 9, 9))


def _regions():
    law = _law()
    return ((law, [3, 1]), (law.matrix, [2]), (replace(law, stiffness=(60., 20.)), [0]))


def test_regional_invalid_trial_then_retry_from_unchanged_state(backend):
    xp, put = backend
    plan = bind_material(_regions(), xp, put, 4)
    assert plan.kinematics == "finite_strain" and plan.state_names[-1] == "R2_dissipated_energy"
    assert plan.identity == bind_material(_regions(), np, np.copy, 4).identity
    f = np.stack([np.diag([1.31, 1., 1.]), np.eye(3), np.diag([1.2, .8, .97]),
                  np.diag([1., 1.2, 1.])])
    _, accepted, ok = plan.update(put(f), plan.initial_state(), .2)
    assert ok
    saved = [np.asarray(x).copy() for x in accepted]
    invalid = f.copy()
    invalid[3, 1, 1] = 1.7
    invalid[0, 1, 1] = -1.
    _, rejected, ok = plan.update(put(invalid), accepted, .2)
    assert not ok
    for x in rejected:
        x[...] = np.nan
    for x, y in zip(accepted, saved, strict=True):
        np.testing.assert_array_equal(x, y)
    trial = .975*f
    stress, candidate, ok = plan.update(put(trial), accepted, .2)
    assert ok
    energy = plan.energy(put(trial), candidate)
    for material, ids in _regions():
        local = bind_material(material, xp, put, len(ids))
        _, previous, _ = local.update(put(f[ids]), local.initial_state(), .2)
        p, new, valid = local.update(put(trial[ids]), previous, .2)
        assert valid
        np.testing.assert_allclose(np.asarray(stress)[ids], p, atol=1.e-14)
        np.testing.assert_allclose(np.asarray(energy)[ids], local.energy(put(trial[ids]), new),
                                   atol=1.e-14)
    for index, value in ((0, -.1), (0, 1.8), (1, .5), (1, 1.01), (2, -.01), (2, np.nan), (2, .1)):
        bad = tuple(map(put, saved))
        bad[index][0, 0] = value
        assert not plan.update(put(f), bad, .2)[-1]


def test_parameter_validation_and_material_identity():
    law = _law()
    for params in (dict(directions=((0., 0., 0.), (0., 1., 0.))),
                   dict(directions=((0., 0.), (0., 1.))), dict(stiffness=(3.,)),
                   dict(onset_energy=(np.nan, 1.)), dict(stiffness=(-1., 2.)),
                   dict(failure_energy=law.onset_energy), dict(onset_energy=(0., 1.))):
        with pytest.raises(ValueError):
            replace(law, **params)
    with pytest.raises(TypeError):
        replace(law, matrix=laws.neo_hookean_plane_stress(young=125., poisson=.2))
    plan = bind_material(law, np, np.copy, 1)
    for key in ("directions", "stiffness", "onset_energy", "failure_energy"):
        changed = replace(law, **{key: getattr(law, key)[::-1]})
        assert plan.identity != bind_material(changed, np, np.copy, 1).identity


def test_finite_torch_no_host_access(monkeypatch):
    torch = pytest.importorskip("torch")
    plan = bind_material(_regions(), torch, torch.tensor, 4)
    f = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1)
    f[:, 0, 0] += .31
    history = plan.initial_state()

    def forbidden(*args, **kwargs):
        pytest.fail("Resident update accessed host state")

    with monkeypatch.context() as patch:
        for name in ("__bool__", "__float__", "item", "cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(torch, "tensor", forbidden)
        patch.setattr(torch, "as_tensor", forbidden)
        stress, history, ok = plan.update(f, history, .03)
        stored = plan.energy(f, history)
        r, u, valid = plan.polar(f)
    assert ok and valid and ok.ndim == valid.ndim == 0
    assert all(v.dtype == torch.float64 for v in (stress, stored, r, u, *history))


def test_finite_cuda_graph_replay():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    from agentfem.time._cuda_step import replay_window

    def put(value):
        return torch.as_tensor(value, device="cuda")

    plan = bind_material(_regions(), torch, put, 4)
    identity = np.repeat(np.eye(3)[None], 4, axis=0)
    increment = np.array([np.diag([v, .03, 0.]) for v in (.061, .009, .032, .026)])
    df = put(increment)
    state = (put(identity), *plan.initial_state(), torch.isfinite(df).all())

    def advance(previous):
        f = previous[0] + df
        p, candidate, ok = plan.update(f, previous[1:-1], .1)
        r, u, valid = plan.polar(f)
        return (f, *candidate, previous[-1] & ok & valid), (p, plan.energy(f, candidate), r, u)

    outputs = replay_window(torch, state, advance, 9, lambda *_: None)
    assert state[-1]
    cpu = bind_material(_regions(), np, np.copy, 4)
    history = cpu.initial_state()
    for i in range(1, 10):
        f = identity + i * increment
        p, history, ok = cpu.update(f, history, .1)
        assert ok
    expected = (p, cpu.energy(f, history), identity, f, *history)
    for actual, reference in zip((*outputs, *state[1:-1]), expected, strict=True):
        np.testing.assert_allclose(actual.cpu().numpy(), reference, atol=3.e-13, rtol=1.e-12)
