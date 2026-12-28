# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent sliding, objectivity, power and force-transfer controls."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentfem.boundary_models._resident_contact import bind_contact


@pytest.fixture(params=["numpy", "torch-cpu"])
def backend(request):
    xp = np if request.param == "numpy" else pytest.importorskip("torch")
    return xp, np.copy if xp is np else xp.as_tensor


SQUARE = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
QUAD = [[0, 1, 2, 3]]
TRI = [[0, 1, 2], [0, 2, 3]]
COEFFICIENT, SPEED, DT = .36, .2, .1


def pair(faces=QUAD, **changes):
    return dict(query=[4], faces=faces, penalty=100., motion=.5,
                friction=COEFFICIENT, slip_speed=SPEED) | changes


def _assembled(plan, result, xyz):
    residual = np.zeros_like(xyz)
    np.add.at(residual, plan.incidence, np.vstack(result[:2]))
    np.testing.assert_allclose(residual.sum(axis=0), 0., atol=8.e-14)
    np.testing.assert_allclose(np.cross(xyz, residual).sum(axis=0), 0., atol=8.e-14)
    return residual


@pytest.mark.parametrize("faces", [QUAD, TRI])
def test_sliding_direction_saturation_release_and_seam_transfer(backend, faces):
    xp, put = backend
    xyz = np.vstack((SQUARE, [.36, .41, -.025]))
    plan = bind_contact(xp, put, xyz, [pair(faces)])
    assert plan.has_friction and (plan.damping_bound > 0.).all()
    # Constant compression then release. Cross the shared diagonal, slow
    # substantially below the regularization speed, reverse and slide back.
    previous = xyz
    advance = plan.window(put(previous), DT, capture=False)
    for i, increment in enumerate((0., .14, .001, -.001, -.14, -.04)):
        end = previous + [.007, -.003, .002]
        end[4, 0] += increment
        if i == 5:
            end[4, 2] += .05
        result = plan.evaluate(put(end), put(previous), DT, diagnostics=True)
        for field, reference in zip(advance(put(end)), result, strict=True):
            np.testing.assert_array_equal(field, reference)
        sec, _, gap, energy, ok, force, slip, loss = result
        assert ok
        pressure = 2.5 if i != 5 else 0.
        expected = -COEFFICIENT * pressure * np.tanh(increment / (DT*SPEED))
        np.testing.assert_allclose(gap, [-.025 if pressure else .025], atol=1.e-14)
        np.testing.assert_allclose(energy, [.0125*pressure], atol=1.e-14)
        np.testing.assert_allclose(sec, [[-expected, 0., -pressure]], atol=2.e-13)
        np.testing.assert_allclose(force, [[expected, 0., 0.]], atol=2.e-13)
        np.testing.assert_allclose(slip, [[increment if pressure else 0., 0., 0.]], atol=2.e-14)
        np.testing.assert_allclose(loss, [-expected*increment], atol=1.e-14)
        assert float(loss[0]) >= 0.
        residual = _assembled(plan, result, end)
        if pressure:
            np.testing.assert_allclose(np.sum(residual*(end-previous)), loss, atol=2.e-14)
        previous = end


@pytest.mark.parametrize("faces", [QUAD, TRI, [[1, 2, 3, 0]]])
def test_corotation_stretch_and_shear_match_independent_svd(backend, faces):
    xp, put = backend
    initial = np.vstack((SQUARE, [.27, .37, -.02]))
    rotation = Rotation.from_rotvec([.21, -.12, .11]).as_matrix()
    deformation = np.array([[1.07, .18], [-.07, .93]])
    u, _, vh = np.linalg.svd(deformation)
    polar = np.eye(3)
    polar[:2, :2] = u @ vh
    transform = rotation @ polar
    plan = bind_contact(xp, put, initial, [pair(faces, motion=.8)])
    plain = bind_contact(xp, put, initial, [pair(faces, motion=.8, friction=0., slip_speed=None)])
    for ds in (np.zeros(3), np.array([.036, -.017, 0.])):
        end = initial.copy()
        end[4] += ds
        end[:, :2] = end[:, :2] @ deformation.T
        end = end @ rotation.T + [.03, -.02, .01]
        result = plan.evaluate(put(end), put(initial), DT, diagnostics=True)
        assert result[4]
        actual = _assembled(plan, result, end)
        normal = _assembled(plain, plain.evaluate(put(end), put(initial)), end)
        force, slip, loss = (np.asarray(field) for field in result[5:])
        norm = np.linalg.norm(ds)
        expected = transform @ ds
        traction = -COEFFICIENT*2.*np.tanh(norm/(DT*SPEED)) * expected / (norm or 1.)
        np.testing.assert_allclose(slip[0], expected, atol=2.e-14)
        np.testing.assert_allclose(force[0], traction, atol=2.e-13)
        np.testing.assert_allclose(loss[0], -traction@expected, atol=2.e-14)
        # Rotate the old frame before taking increments. Straight world-space
        # chords would include work from a finite common rigid rotation.
        corotated = end - initial @ transform.T
        np.testing.assert_allclose(np.sum((actual-normal)*corotated), loss[0], atol=2.e-14)


def test_warped_sliding_moment_and_rigid_frame(backend):
    xp, put = backend
    face = SQUARE.copy()
    face[2, 2] = .4

    def state(u, v):
        normal = np.array([-.4*v, -.4*u, 1.])
        normal /= np.linalg.norm(normal)
        return np.vstack((face, [u, v, .4*u*v] - .017*normal)), normal

    old, _ = state(.37, .43)
    current, normal = state(.49, .52)
    model = bind_contact(xp, put, old, [pair(motion=1.)])
    result = model.evaluate(put(current), put(old), DT, diagnostics=True)
    assert result[4]
    delta = current[4] - old[4]
    expected = delta - (delta @ normal) * normal
    residual = _assembled(model, result, current)
    np.testing.assert_allclose(result[6][0], expected, atol=2.e-14)
    np.testing.assert_allclose((residual[4]+1.7*normal) @ delta, result[7][0], atol=2.e-14)
    # A finite 3D rotation about an oblique axis must dissipate nothing.
    spin = Rotation.from_rotvec([.24, .21, -.32]).as_matrix()
    rotated = old @ spin.T + [.05, .08, -.04]
    rigid = model.evaluate(put(rotated), put(old), DT, diagnostics=True)
    assert rigid[4]
    np.testing.assert_allclose(rigid[5], 0., atol=2.e-14)
    np.testing.assert_allclose(rigid[6], 0., atol=2.e-15)
    np.testing.assert_allclose(rigid[7], 0., atol=2.e-28)


def test_multiple_pairs_diagnostics_identity_and_rejection(backend):
    xp, put = backend
    xyz = np.vstack((SQUARE, [.31, .45, .015]))
    plain = pair(TRI, friction=0., slip_speed=None)
    options = [plain, pair()]
    plan = bind_contact(xp, put, xyz, options)
    assert len(plan.evaluate(put(xyz))) == 5
    assert plan.evaluate(put(xyz))[-1]
    for changed in (pair(friction=.45), pair(slip_speed=1.)):
        assert plan.identity != bind_contact(xp, put, xyz, [plain, changed]).identity
    end = xyz.copy()
    end[4] += [.03, -.01, -.025]
    assert not plan.evaluate(put(end))[-1]  # no prior kinematics during compression
    for bad in (None, True, -1., 0., np.inf, np.nan):
        with pytest.raises(ValueError, match="time increment"):
            plan.evaluate(put(end), put(xyz), bad)
    result = plan.evaluate(put(end), put(xyz), DT, diagnostics=True)
    assert result[4]
    _assembled(plan, result, end)
    for values in result[5:]:
        np.testing.assert_array_equal(np.asarray(values)[0], 0.)
        assert np.linalg.norm(np.asarray(values)[1]) > 0.
    for values, with_details in zip(plan.evaluate(put(end), put(xyz), DT), result[:5], strict=True):
        np.testing.assert_array_equal(values, with_details)
    bad = end.copy()
    bad[4, 0] += 1.
    assert not plan.evaluate(put(bad), put(end), DT, diagnostics=True)[4]
    for expected, actual in zip(result, plan.evaluate(put(end), put(xyz), DT, diagnostics=True), strict=True):
        np.testing.assert_array_equal(expected, actual)
    for options in ([], [plain]):
        model = bind_contact(xp, put, xyz, options)
        assert not model.has_friction and not model.damping_bound.any()
        for empty in model.evaluate(put(xyz), diagnostics=True)[5:]:
            assert not np.asarray(empty).any()


def test_friction_parameter_guard_and_arm_limit(backend):
    xp, put = backend
    xyz = np.vstack((SQUARE, [.3, .4, -.025]))
    for change in (dict(friction=-.3), dict(friction=np.nan), dict(friction=True),
                   dict(friction=[.4]), dict(slip_speed=0.), dict(slip_speed=None),
                   dict(slip_speed=np.inf), dict(slip_speed=1j), dict(friction=0.)):
        with pytest.raises(ValueError):
            bind_contact(xp, put, xyz, [pair(**change)])
    model = bind_contact(xp, put, xyz, [pair(motion=1.)])
    deep = xyz.copy()
    deep[4, 2] = -.85
    assert not model.evaluate(put(deep), put(xyz), DT)[-1]
    assert model.evaluate(put(xyz), put(xyz), DT)[-1]


def test_frozen_damping_dominates_tangential_velocity_jacobian():
    initial = np.vstack((SQUARE, [.33, .44, -.025]))
    model = bind_contact(np, np.copy, initial, [pair(motion=.001)])

    def friction_residual(v):
        old = initial - DT*v
        response = model.evaluate(initial, old, DT)
        assert response[-1]
        return _assembled(model, response, initial).ravel()

    unit = np.eye(initial.size).reshape(-1, *initial.shape)*1.e-6
    tangent = np.column_stack([(friction_residual(d) - friction_residual(-d))/(2.e-6) for d in unit])
    np.testing.assert_allclose(tangent, tangent.T, atol=2.e-8)
    eigenvalues = np.linalg.eigvalsh(.5*(tangent + tangent.T))
    assert eigenvalues[0] >= -2.e-8 and eigenvalues[-1] > 1.
    assert eigenvalues[-1] <= model.damping_bound.max()


def test_torch_no_host_reads_during_friction(monkeypatch):
    torch = pytest.importorskip("torch")
    xyz = np.vstack((SQUARE, [.43, .32, .01]))
    plan = bind_contact(torch, torch.tensor, xyz, [pair(), pair(TRI)])
    previous = torch.tensor(xyz)
    current = previous.clone()
    current[4] += torch.tensor([.03, 0., -.02], dtype=torch.float64)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected scalar, dynamic index or transfer in a trial")

    with monkeypatch.context() as patch:
        for name in ("item", "__bool__", "numpy", "tolist", "cpu", "nonzero"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(torch, "as_tensor", forbidden)
        response = plan.evaluate(current, previous, DT, diagnostics=True)
        rolling = plan.window(previous, DT, capture=True)(current)
    for field, reference in zip(rolling, response, strict=True):
        np.testing.assert_array_equal(field, reference)
    assert response[4] and (response[7] > 0.).all()


@pytest.mark.parametrize("rolling", [False, True])
def test_cuda_graph_sliding_reversal_and_release(rolling):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    xyz = np.vstack((SQUARE, [.34, .38, .02]))
    pairs = [pair(), pair(TRI)]
    reference = bind_contact(np, np.copy, xyz, pairs)

    def upload(a):
        return torch.as_tensor(a, device="cuda")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        plan = bind_contact(torch, upload, xyz, pairs)
        previous, current = upload(xyz), upload(xyz)
        if rolling:
            advance = plan.window(current, DT, capture=True)
        else:
            def advance(positions):
                return plan.evaluate(positions, previous, DT, diagnostics=True)
        for _ in range(3):
            advance(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = advance(current)
        old = xyz.copy()
        for x, z in ((.51, -.01), (.32, -.02), (.34, .01)):
            end = old.copy()
            end[4] = [x, .38, z]
            if not rolling:
                previous.copy_(upload(old))
            current.copy_(upload(end))
            graph.replay()
            expected = reference.evaluate(end, old, DT, diagnostics=True)
            assert replay[4] and expected[4]
            for actual, control in zip(replay, expected, strict=True):
                np.testing.assert_allclose(actual.cpu().numpy(), control, atol=3.e-13)
            old = end


def test_random_panel_batch_against_independent_polar_transport(backend):
    """Separated moving panels with a known material coordinate at each endpoint."""
    xp, put = backend
    rng = np.random.default_rng(5128)
    n = 2048

    def perturb(limit, *shape):
        return rng.uniform(-limit, limit, (n, *shape))

    origin = np.column_stack((np.arange(n) % 46, np.arange(n) // 46, np.zeros(n))) * 6.
    old = origin[:, None] + SQUARE
    uv = rng.uniform(.2, .8, (n, 2))
    p0 = origin + np.column_stack((uv, perturb(.03)))
    rotation = Rotation.from_rotvec(perturb(.1, 3)).as_matrix()
    deformation = np.eye(2) + perturb(.1, 2, 2)
    axes = rotation[:, :, :2]
    transform = axes @ deformation
    shift = origin + perturb(.07, 3)
    ds = perturb(.08, 2)
    depth = rng.uniform(.003, .05, n)
    moved = SQUARE[:, :2] @ transform.transpose((0, 2, 1)) + shift[:, None]
    p1 = shift + np.einsum("nij,nj->ni", transform, uv+ds) - depth[:, None]*rotation[:, :, 2]
    xyz = np.vstack((old.reshape(-1, 3), p0))
    end = np.vstack((moved.reshape(-1, 3), p1))
    mu, stiffness, speed, dt = .33, 42., .3, .08
    options = pair(np.arange(4*n).reshape(-1, 4), query=np.arange(4*n, 5*n), motion=.9,
                   friction=mu, penalty=stiffness, slip_speed=speed)
    plan = bind_contact(xp, put, xyz, [options])
    result = plan.evaluate(put(end), put(xyz), dt, diagnostics=True)
    sec, pri, _, _, ok, force, slip, work = map(np.asarray, result)
    assert ok and plan.search_stats["max_candidates"] == 1
    left, _, right = np.linalg.svd(deformation)
    expected = np.einsum("nij,nj->ni", axes @ left @ right, ds)
    norm = np.linalg.norm(ds, axis=1)
    analytic = -(mu*stiffness*depth*np.tanh(norm/(dt*speed))/norm)[:, None]*expected
    np.testing.assert_allclose(slip, expected, atol=2.e-13, rtol=0.)
    np.testing.assert_allclose(force, analytic, atol=3.e-12, rtol=0.)
    np.testing.assert_allclose(work, -(analytic*expected).sum(axis=1), atol=1.e-13, rtol=0.)
    primary = pri.reshape(n, 4, 3)
    np.testing.assert_allclose(sec + primary.sum(axis=1), 0., atol=2.e-14)
    np.testing.assert_allclose(np.cross(moved-p1[:, None], primary).sum(axis=1), 0., atol=2.e-14)
