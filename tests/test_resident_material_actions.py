# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical controls for matrix damage and fixed-history pointwise derivatives."""

from dataclasses import replace
import shutil
import subprocess
import sys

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


def _damage():
    matrix = laws.neo_hookean(young=100., poisson=.25, density=2.)
    return laws.matrix_damage(matrix=matrix, onset_energy=.3125, failure_energy=1.25)


def _finite():
    damage = _damage()
    fibers = laws.fiber_damage(
        matrix=damage.matrix, directions=((.6, .8, 0.), (.8, -.6, 0.)),
        stiffness=(55., 120.), onset_energy=(.08, .18), failure_energy=(.65, 1.4))
    return ((damage, [4, 1]), (fibers, [0, 2, 5]), (damage.matrix, [3]))


def _small():
    law = laws.J2LinearIsotropicHardening(100., .25, .2, 3.)
    table = laws.TabulatedIsotropicHardening((0., .001, .005), (.2, .206, .23))
    return ((law, [5, 2]), (laws.J2TabulatedIsotropicHardening(100., .25, table), [0]),
            (laws.isotropic_elastic(young=130., poisson=.22, density=1.), [3]),
            (laws.IsotropicGeneralizedMaxwell(21., 12., [0., 5.], [3., 0.], [.08, .45]), [4, 1]))


def test_matrix_simple_shear_work_and_reversal(backend):
    xp, put = backend
    law = _damage()
    plan = bind_material(law, xp, put, 1)
    assert law.density == 2. and plan.history_bytes == 24
    assert plan.state_names == ("peak_equivalent_strain", "damage", "dissipated_energy")
    # J=1 in simple shear. The undamaged PK1 shear is 40 gamma.
    # The triangular work fixes first damage at 1/8 and failure at 1/2.
    path = ((0., 0.), (.125, 5.), (.3125, 2.5), (.15625, 1.25), (0., 0.),
            (-.3125, -2.5), (-.5, 0.), (-.6, 0.), (.2, 0.))
    state = plan.initial_state()
    work = prev = force = 0.
    for gamma, shear in path:
        f = np.eye(3)[None]
        f[0, 0, 1] = gamma
        p, updated, valid = plan.update(put(f), state, .2)
        assert valid and all((v >= old).all() for v, old in zip(updated, state, strict=True))
        expected = np.array([[[0., shear, 0.], [shear, 0., 0.], [0., 0., 0.]]])
        np.testing.assert_allclose(p, expected, atol=1.e-14)
        work += .5 * (gamma-prev) * (force+shear)
        stored = plan.energy(put(f), updated)
        np.testing.assert_allclose(stored, [.5*gamma*shear], atol=2.e-15)
        np.testing.assert_allclose(stored + updated[2], [work], atol=2.e-15)
        if gamma == .125:
            assert updated[1][0] == 0.
        if gamma <= -.5:
            assert updated[1][0] == 1. and updated[2][0] == law.failure_energy
        prev, force, state = gamma, shear, updated
    assert state[1][0] == 1. and work == 1.25


def test_matrix_dilation_and_compression_are_objective(backend):
    xp, put = backend
    plan = bind_material(_damage(), xp, put, 2)
    q = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
    s = np.array([.94, 1.06])
    f = s[:, None, None] * q
    p, state, ok = plan.update(put(f), plan.initial_state(), .3)
    assert ok and (state[1] > 0.).all() and (state[1] < 1.).all()
    # The 3D bulk energy is positive for both signs of log(J).
    value = 60.*(s**2 - 1. - 2.*np.log(s)) + 180.*np.log(s)**2
    np.testing.assert_allclose(state[0], np.sqrt(value/20.), atol=1.e-14)
    scalar = 40.*(s-1./s) + 120.*np.log(s)/s
    factor = 1. - np.asarray(state[1])
    np.testing.assert_allclose(p, (factor*scalar)[:, None, None]*q, atol=2.e-14)
    np.testing.assert_allclose(plan.energy(put(f), state), factor*value, atol=1.e-14)


@pytest.mark.parametrize("finite", [False, True])
def test_regional_tangent_action_against_frozen_history_difference(backend, finite):
    xp, put = backend
    plan = bind_material(_finite() if finite else _small(), xp, put, 6)
    rng = np.random.default_rng(209)
    direction = rng.normal(size=(6, 3, 3))
    if finite:
        strain = np.repeat(np.eye(3)[None], 6, axis=0)
        strain[:, 0, 1] = [.29, .31, -.23, .21, -.27, .24]
        strain[5, 0, 0] = 1.07
    else:
        raw = rng.normal(scale=.0023, size=direction.shape)
        direction += direction.swapaxes(1, 2)
        strain = raw + raw.swapaxes(1, 2)
        strain[5] = 0.
    history = plan.initial_state()
    for scale in (1., .93):
        base = np.eye(3) if finite else 0.
        x = base + scale*(strain-base)
        action, mask = plan.tangent_action(put(x), history, .15, put(direction))
        assert mask.shape == (6,) and mask.all()
        h = 2.e-6 if finite else 2.e-8
        plus, _, a = plan.update(put(x+h*direction), history, .15)
        minus, _, b = plan.update(put(x-h*direction), history, .15)
        assert a and b
        np.testing.assert_allclose(action, (plus-minus)/(2*h), rtol=3.e-8, atol=3.e-8)
        _, history, ok = plan.update(put(x), history, .15)
        assert ok


def test_matrix_slope_bound_and_corners(backend):
    xp, put = backend
    law = _damage()
    plan = bind_material(law, xp, put, 6)
    f = np.repeat(np.eye(3)[None], 6, axis=0)
    f[:, 0, 1] = [0., .125, .25, .5, .65, .375]
    virgin = plan.initial_state()
    h = f.copy()
    h[:5, 0, 1] = 0.
    _, state, _ = plan.update(put(h), virgin, .05)
    columns = []
    for basis in np.eye(9).reshape(9, 3, 3):
        direction = put(np.broadcast_to(basis, f.shape).copy())
        action, valid = plan.tangent_action(put(f), state, .05, direction)
        assert valid.all()
        columns.append(np.asarray(action))
    tangent = np.stack(columns, axis=-1).reshape(6, 9, 9)
    plan.tangent_envelope.validate_response(f, tangent)
    # Elastic at initiation, descending slope on the open loading branch,
    # failed at the upper bound, unloading slope at a prior peak.
    np.testing.assert_allclose(tangent[:, 1, 1], [40., 40., -5/.375, 0., 0., (5./3.)/.375],
                               atol=5.e-14)


def test_point_mask_maps_history_and_gradient_exceptions_back_to_global_order(backend):
    xp, put = backend
    plan = bind_material(_finite(), xp, put, 6)
    f = np.repeat(np.eye(3)[None], 6, axis=0)
    f[3, 1, 1] = -1.
    bad = plan.initial_state()
    bad[1][1] = .2  # Global 1 has no corresponding peak.
    bad[4][2, 1] = np.nan  # Global 5, second fiber.
    stress, candidate, mask = plan.update_points(put(f), bad, .1)
    np.testing.assert_array_equal(mask, [True, False, True, False, True, False])
    assert not plan.update(put(f), bad, .1)[-1]
    direction = np.zeros_like(f)
    direction[0, 0, 1] = np.nan
    _, valid = plan.tangent_action(put(f), bad, .1, put(direction))
    np.testing.assert_array_equal(valid, [False, False, True, False, True, False])
    for field in (stress, *candidate):
        field[...] = 0.
    assert bad[1][1] == .2 and np.isnan(np.asarray(bad[4])[2, 1])


@pytest.mark.parametrize("n", [7, 513])
def test_small_invalid_points_are_not_hidden_by_fast_reductions(n):
    law = _small()[-1][0]
    plan = bind_material(law, np, np.copy, n)
    strain = np.zeros((n, 3, 3))
    state = plan.initial_state()
    state[1][3, 1, 0, 1] = 1.
    strain[-1, 0, 0] = np.nan
    strain[2, 1, 2] = 2.e-12
    _, _, valid = plan.update_points(strain, state, .2)
    np.testing.assert_array_equal(np.flatnonzero(~valid), [2, 3, n-1])
    assert not plan.update(strain, state, .2)[-1]


def test_matrix_parameters_and_identity():
    law = _damage()
    for params in (dict(onset_energy=0.), dict(failure_energy=np.nan),
                   dict(failure_energy=.31), dict(failure_energy=True),
                   dict(matrix=replace(law.matrix, poisson=-.2))):
        with pytest.raises(ValueError):
            replace(law, **params)
    with pytest.raises(TypeError):
        replace(law, matrix=laws.neo_hookean_plane_stress(young=120., poisson=.23))
    a = bind_material(law, np, np.copy, 2)
    b = bind_material(replace(law, failure_energy=.8), np, np.copy, 2)
    assert a.identity != b.identity


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_point_actions_keep_fixed_shapes_and_device_status(device, monkeypatch):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    from agentfem.time._cuda_step import replay_window

    def put(x):
        return torch.tensor(x, device=device)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected host access during a trial")

    for finite, regions in ((False, _small()), (True, _finite())):
        plan = bind_material(regions, torch, put, 6)
        value = np.full((6, 3, 3), .003)
        if finite:
            value += np.eye(3)
            value[:, 0, 1] = .25
        x, direction = put(value), put(.1*value)
        state = plan.initial_state()

        def advance(accepted, plan=plan, x=x, direction=direction):
            action, valid = plan.tangent_action(x, accepted, .1, direction)
            _, new, ok = plan.update_points(x, accepted, .1)
            return new, (action, valid & ok)

        if device == "cuda":
            action, valid = replay_window(torch, state, advance, 6, lambda *_: None)
        else:
            with monkeypatch.context() as patch:
                for name in ("__bool__", "__float__", "item", "cpu", "numpy", "tolist"):
                    patch.setattr(torch.Tensor, name, forbidden)
                for _ in range(6):
                    state, (action, valid) = advance(state)
        assert valid.all() and valid.device == action.device == x.device
        assert torch.isfinite(action).all()


def test_notebook_allowlist_retains_j2_and_maxwell_without_ufl(tmp_path):
    from validation.portability.export_impact_notebook import PACKAGE, SOLID_MODULES

    pkg = tmp_path / "agentfem"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    for relative in SOLID_MODULES:
        dest = pkg / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE / relative, dest)
    script = """
import numpy as np
import sys
sys.path.insert(0, sys.argv[1])
for dependency in ("dolfinx", "ufl", "torch", "mpi4py", "petsc4py"):
    sys.modules[dependency] = None
from agentfem.constitutive.plasticity import J2LinearIsotropicHardening
from agentfem.constitutive.viscoelasticity import IsotropicGeneralizedMaxwell
from agentfem.constitutive._resident_material import bind_material
a = J2LinearIsotropicHardening(100., .25, .2, 3.)
b = IsotropicGeneralizedMaxwell(20., 12., [1.], [3.], [.15])
plan = bind_material(((a, [1]), (b, [0])), np, np.copy, 2)
strain = np.full((2, 3, 3), .02)
assert plan.update(strain, plan.initial_state(), .1)[-1]
assert plan.tangent_action(strain, plan.initial_state(), .1, strain)[-1].all()
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path)], check=True, cwd=tmp_path)
