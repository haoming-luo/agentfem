# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent geometry, path and first-variation controls for resident contact."""

import numpy as np
import pytest


@pytest.fixture(params=["numpy", "torch-cpu"])
def backend(request):
    from agentfem.boundary_models._resident_contact import bind_contact

    xp = np if request.param == "numpy" else pytest.importorskip("torch")
    upload = np.copy if xp is np else xp.as_tensor
    return lambda xyz, pairs: bind_contact(xp, upload, xyz, pairs), upload


SQUARE = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
QUAD = [[0, 1, 2, 3]]
TRI = [[0, 1, 2], [2, 3, 0]]


def pair(faces=QUAD, **changes):
    return dict(query=[4], faces=faces, penalty=37., motion=1.) | changes


def test_empty_identity_and_bound_inputs(backend):
    bind, upload = backend
    xyz = np.vstack((SQUARE, [.5, .5, .1]))
    empty = bind(xyz, iter(()))
    secondary, primary, gaps, energy, ok = empty.evaluate(upload(xyz))
    assert ok and len(empty.query) == len(empty.incidence) == 0
    assert np.isinf(empty.motion) and not empty.stiffness_bound.any()
    assert secondary.shape == primary.shape == (0, 3)
    assert gaps.shape == energy.shape == (0,)
    p = pair(penalty=np.array([37.]))
    plan = bind(xyz, [p])
    assert plan.identity == bind(xyz, iter([pair()])).identity
    for pairs in ([], [pair(TRI)], [pair(motion=.1)], [pair(penalty=4.)],
                  [pair(), pair(TRI)], [pair([[3, 2, 1, 0]])]):
        assert plan.identity != bind(xyz, pairs).identity
    assert plan.identity != bind(xyz + 1, [pair()]).identity
    assert bind(xyz, [pair(), pair(TRI)]).identity != bind(xyz, [pair(TRI), pair()]).identity
    p["penalty"][0] = 500.
    xyz[4, 2] = -.1
    np.testing.assert_allclose(plan.evaluate(upload(xyz))[3], [.185], atol=1.e-14)
    with pytest.raises(ValueError, match="FP64"):
        plan.evaluate(upload(xyz.astype(np.float32)))


@pytest.mark.parametrize("scale", [1.e-5, 1., 1.e5])
def test_moving_warped_surface_edges_corners_and_history(backend, scale):
    """Analytical graph z = h*u*v, including all four corners and 28 edge points."""
    bind, upload = backend
    u, v = np.mgrid[0.:1.:9j, 0.:1.:9j].reshape(2, -1)
    weights = np.column_stack(((1.-u)*(1.-v), u*(1.-v), u*v, (1.-u)*v))
    stiffness = np.linspace(5., 37., len(u))

    def state(h, angle, gap):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        normal = np.column_stack((-h*v, -h*u, np.ones_like(u)))
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        query = np.column_stack((u, v, h*u*v)) + gap * normal
        face = SQUARE.copy()
        face[2, 2] = h
        xyz = np.vstack((face, query)) @ rotation.T + [angle, -angle, 2*angle]
        return scale * xyz, normal @ rotation.T

    previous = state(.28, 0., .03)[0]
    model = bind(previous, [pair(query=np.arange(4, len(previous)), penalty=stiffness, motion=scale)])
    active = []
    for i, gap in enumerate([.02, -.01, -.025, -.005, .015]):
        xyz, normal = state(.28+.03*i, .015*i, gap)
        values = model.evaluate(upload(xyz), previous=upload(previous))
        assert values[-1]
        secondary, primary, gaps, energy = (np.asarray(a) for a in values[:-1])
        active.append(np.count_nonzero(energy))
        pressure = stiffness * max(-gap, 0.)
        expected = pressure[:, None] * normal
        np.testing.assert_allclose(gaps/scale, gap, atol=2.e-14, rtol=0.)
        np.testing.assert_allclose(energy/scale**2, -.5*gap*pressure, atol=2.e-14)
        np.testing.assert_allclose(-secondary/scale, expected, atol=2.e-13, rtol=0.)
        np.testing.assert_allclose(primary.reshape(-1, 4, 3)/scale,
                                   expected[:, None, :]*weights[..., None], atol=2.e-13, rtol=0.)
        previous = xyz
    assert active == [0, 81, 81, 81, 0]


@pytest.mark.parametrize("faces", [TRI, [[0, 1, 2, 3], [1, 4, 5, 2]]])
def test_change_nearest_face_and_cross_shared_seam(backend, faces):
    bind, upload = backend
    xyz = np.vstack((SQUARE, [2., 0., 0.], [2., 1., 0.], [.1, .5, -.01]))
    plan = bind(xyz, [pair(faces, query=[6], motion=2.)])
    seam = .5 if faces == TRI else 1.
    previous = xyz.copy()
    for x in (seam-.1, seam, seam+.1):
        xyz[6, 0] = x
        s, p, g, e, valid = plan.evaluate(upload(xyz), upload(previous))
        assert valid
        np.testing.assert_allclose(s, [[0., 0., -.37]], atol=2.e-14)
        local = np.vstack((s, p))
        np.testing.assert_allclose(local.sum(axis=0), 0., atol=2.e-14)
        np.testing.assert_allclose(np.cross(xyz[plan.incidence], local).sum(axis=0), 0., atol=2.e-14)
        assert np.count_nonzero(np.asarray(p).reshape(2, -1).sum(axis=1)) == 1
        previous = xyz.copy()
    xyz[6] = [-.1, .3, -.01]
    assert not plan.evaluate(upload(xyz))[-1]  # off-normal active open edge
    xyz[6] = [-.1, -.1, .02]
    assert plan.evaluate(upload(xyz))[-1]  # separated corner


def test_two_tools_shared_query_force_moment_and_work(backend):
    from agentfem._q1_surface_geometry import q1_closest_point

    bind, upload = backend
    xyz = np.vstack((SQUARE, [.2, -1., -1.], [.2, 3., -1.], [.2, -1., 3.], [.3, .4, .06]))
    xyz[2, 2] = .3
    tool1 = pair(query=[7], penalty=100.)
    tool2 = pair([[4, 5, 6]], query=[7], penalty=80., motion=.5)
    plan = bind(xyz, [tool1, tool2])
    assert plan.motion == .5
    np.testing.assert_array_equal(plan.incidence, [7, 7, 0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(plan.stiffness_bound, [100.]*4 + [80.]*3 + [180.])
    assert (np.asarray(plan.evaluate(upload(xyz))[2]) > 0.).all()
    end = xyz.copy()
    end[:4, 2] += .04
    end[2, 2] += .06
    end[4:7, 0] += .13
    sec, pri, gaps, energy, valid = plan.evaluate(upload(end), upload(xyz))
    assert valid
    _, basis, _, normal, distance = q1_closest_point(end[:4], end[7])
    expected = np.array([100.*distance*normal, [2.4, 0., 0.]])
    np.testing.assert_allclose(gaps, [-distance, -.03], atol=2.e-14)
    np.testing.assert_allclose(energy, [50.*distance**2, .036], atol=2.e-14)
    np.testing.assert_allclose(sec, -expected, atol=2.e-13)
    np.testing.assert_allclose(pri[:4], basis[:, None]*expected[0], atol=2.e-13)
    residual = np.zeros_like(xyz)
    np.add.at(residual, plan.incidence, np.vstack((sec, pri)))
    np.testing.assert_allclose(residual.sum(axis=0), 0., atol=2.e-14)
    np.testing.assert_allclose(np.cross(end, residual).sum(axis=0), 0., atol=2.e-14)
    # Independent first variation, perturbing both deformable tools and the point.
    direction = np.random.default_rng(41).normal(size=end.shape)

    def potential(delta):
        result = plan.evaluate(upload(end + delta*direction))
        assert result[-1]
        return float(result[3].sum())

    work = (potential(1.e-6) - potential(-1.e-6)) / 2.e-6
    assert work == pytest.approx(np.sum(residual * direction), rel=0., abs=2.e-9)


@pytest.mark.parametrize("width", [3, 4])
def test_tunneling_between_positive_endpoints_and_retry(backend, width):
    """Plane z=t(x-.2), point x=.8-.6t at constant height.

    The entire family has positive endpoint gaps, yet it reaches the plane
    between them whenever the height is <= .15. Every such step must reject.
    """
    bind, upload = backend
    face = np.array([[-1., -1., 0.], [2., -1., 0.], [-1., 2., 0.], [2., 2., 0.]])
    order = [0, 1, 2] if width == 3 else [0, 1, 3, 2]
    for height in (.02, .07, .12, .14999, .15, 1.5):
        xyz = np.vstack((face, [.8, 0., height]))
        final = xyz.copy()
        final[:4, 2] = face[:, 0] - .2
        final[4, 0] = .2
        plan = bind(xyz, [pair([order], motion=2.)])
        for state in (xyz, final):
            *_, gap, _, ok = plan.evaluate(upload(state))
            assert ok and gap[0] > 0.
        trial = plan.evaluate(upload(final), upload(xyz))
        assert bool(trial[-1]) == (height > .15)
        # A shared endpoint between accepted increments still needs a
        # continuous sweep, even if both endpoints were separated.
        advance = plan.window(upload(xyz), .1, capture=False)
        assert advance(upload(xyz))[-1]
        assert bool(advance(upload(final))[-1]) == bool(trial[-1])
        if height < .15:
            mid = .5*(xyz + final)
            first = plan.evaluate(upload(mid), upload(xyz))
            assert first[-1] and first[2][0] < 0. and first[3][0] > 0.
            assert plan.evaluate(upload(final), upload(mid))[-1]
            retry = plan.window(upload(xyz), .05, capture=False)
            assert retry(upload(mid))[-1] and retry(upload(final))[-1]
    # A large tangential increment may be cleared by a separating plane.
    xyz[4, 2] = 1.e-7
    plan = bind(xyz, [pair([order])])
    moved = xyz.copy()
    moved[4, 0] -= .5
    assert plan.evaluate(upload(moved), upload(xyz))[-1]


def test_reject_ambiguity_motion_escape_and_transient_collapse(backend):
    bind, upload = backend
    saddle = SQUARE.copy()
    saddle[:, 2] = [1., -1., 1., -1.]
    xyz = np.vstack((saddle, [.5, .5, .35]))
    # The center is stationary with two equally close minima off center.
    assert not bind(xyz, [pair()]).evaluate(upload(xyz))[-1]
    xyz = np.vstack((SQUARE, SQUARE, [.5, .5, .05]))
    faces = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert not bind(xyz, [pair(faces, query=[8])]).evaluate(upload(xyz))[-1]
    xyz[4:8, 0] += 5.
    model = bind(xyz, [pair(faces, query=[8], motion=.1)])
    good = model.evaluate(upload(xyz))
    assert good[-1] and len(model.incidence) == 5
    bad = xyz.copy()
    bad[4:8, 0] -= 5.  # a face omitted by the initial bound
    assert not model.evaluate(upload(bad))[-1]
    assert not model.evaluate(upload(xyz), upload(bad))[-1]
    np.testing.assert_array_equal(model.evaluate(upload(xyz))[2], good[2])
    model = bind(xyz, [pair(query=[8], motion=2.)])
    end = xyz.copy()
    end[:4] = end[[2, 3, 0, 1]]  # both endpoint orientations valid, collapse halfway
    assert model.evaluate(upload(end))[-1]
    assert not model.evaluate(upload(end), upload(xyz))[-1]


def test_reject_invalid_interactions(backend):
    bind, _ = backend
    xyz = np.vstack((SQUARE, [.4, .3, .02]))
    for change in (dict(motion=0.), dict(motion=np.nan), dict(query=[4, 4]),
                   dict(query=[0]), dict(query=[5]), dict(faces=[[0, 1]]),
                   dict(faces=[[0, 2, 1, 3]]), dict(faces=[[0, 0, 1]]),
                   dict(penalty=[.1, .2]), dict(penalty=1j), dict(penalty=-2.),
                   dict(friction=.1)):
        with pytest.raises(ValueError):
            bind(xyz, [pair(**change)])


def test_shortlist_and_transfer_against_all_q1_polynomial_minima(backend):
    from agentfem._q1_surface_geometry import q1_closest_point

    bind, upload = backend
    rng = np.random.default_rng(73)
    nodes = np.array([[float(i), float(j), 0.] for j in range(2) for i in range(6)])
    nodes += rng.uniform(-.08, .08, nodes.shape)
    faces = np.array([[i, i+1, i+7, i+6] for i in range(5)])
    u, v = rng.uniform(.1, .9, (2, 35))
    basis = np.column_stack(((1.-u)*(1.-v), u*(1.-v), u*v, (1.-u)*v))
    points = np.einsum("ij,ijk->ik", basis, nodes[faces[np.arange(35) % 5]])
    xyz = np.vstack((nodes, points - [0., 0., .03]))
    query = np.arange(len(nodes), len(xyz))
    plan = bind(xyz, [pair(faces, query=query, motion=.1)])
    assert len(plan.incidence) < len(query) * (1 + faces.size)
    end = xyz + rng.uniform(-.01, .01, xyz.shape)
    sec, pri, gap, energy, ok = plan.evaluate(upload(end), upload(xyz))
    assert ok
    # Scalar oracle eliminates u, enumerates polynomial roots and checks
    # every segment. No shortlist, Newton proposals or array certificates.
    expected = np.zeros_like(end)
    signed = []
    for i in query:
        results = [q1_closest_point(end[f], end[i]) for f in faces]
        winner = np.argmin([r[-1] for r in results])
        _, weights, _, normal, distance = results[winner]
        signed.append(-distance)
        expected[i] = -37.*distance*normal
        expected[faces[winner]] -= weights[:, None]*expected[i]
    residual = np.zeros_like(end)
    np.add.at(residual, plan.incidence, np.vstack((sec, pri)))
    np.testing.assert_allclose(residual, expected, atol=4.e-13, rtol=0.)
    np.testing.assert_allclose(gap, signed, atol=4.e-14, rtol=0.)
    np.testing.assert_allclose(energy, 18.5*np.square(signed), atol=4.e-14, rtol=0.)


def test_torch_trial_does_not_read_host_or_reupload(monkeypatch):
    torch = pytest.importorskip("torch")
    from agentfem.boundary_models._resident_contact import bind_contact

    xyz = np.vstack((SQUARE, [.2, .4, .05]))
    plan = bind_contact(torch, torch.as_tensor, xyz, [pair(), pair(TRI)])
    old = torch.tensor(xyz)
    current = old.clone()
    current[-1, 2] = -.01

    def forbidden(*args, **kwargs):
        raise AssertionError("Host access inside a resident trial")

    with monkeypatch.context() as patch:
        for name in ("item", "__bool__", "numpy", "tolist", "cpu", "nonzero"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(torch, "as_tensor", forbidden)
        result = plan.evaluate(current, old)
    assert result[-1]


def test_mixed_cuda_graph_recomputes_from_live_geometry():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Optional NVIDIA hardware")
    from agentfem.boundary_models._resident_contact import bind_contact

    xyz = np.vstack((SQUARE, [.25, .3, .02]))
    pairs = [pair(), pair(TRI)]
    reference = bind_contact(np, np.copy, xyz, pairs)

    def upload(a):
        return torch.as_tensor(a, device="cuda")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        model = bind_contact(torch, upload, xyz, pairs)
        previous, current = upload(xyz), upload(xyz)
        for _ in range(3):
            model.evaluate(current, previous)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = model.evaluate(current, previous)
        for x, z in ((.2, -.03), (.3, -.02), (.4, .01)):
            updated = xyz.copy()
            updated[4] = [x, .3, z]
            current.copy_(upload(updated))
            graph.replay()
            expected = reference.evaluate(updated, xyz)
            assert result[-1] and expected[-1]
            for actual, control in zip(result[:-1], expected[:-1], strict=True):
                np.testing.assert_allclose(actual.cpu().numpy(), control, atol=2.e-13)


@pytest.mark.parametrize("faces", [TRI, QUAD])
def test_bounded_search_checks_euclidean_distance_and_both_endpoints(backend, faces):
    bind, upload = backend
    xyz = np.vstack((SQUARE, [-.08, .4, .02]))
    options = pair(faces, search_radius=.1, motion=.05)
    plan = bind(xyz, [options])
    assert plan.identity != bind(xyz, [options | dict(search_radius=.2)]).identity
    assert plan.evaluate(upload(xyz))[-1]
    escaped = xyz.copy()
    escaped[-1, 0] -= .04  # projected normal gap is unchanged at +.02
    assert not plan.evaluate(upload(escaped), upload(xyz))[-1]
    assert not plan.evaluate(upload(xyz), upload(escaped))[-1]
    assert plan.evaluate(upload(xyz), upload(xyz))[-1]
    for radius in (None, -1., np.inf, 0., np.nan, True):
        with pytest.raises(ValueError):
            bind(xyz, [options | dict(search_radius=radius)])


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
def test_deforming_triangle_release_against_exhaustive_impact(device):
    if device != "cpu":
        pytest.importorskip("torch")
    from validation.portability.verify_resident_solid import DT, STEPS, ResidentSolid, compare, model, scalar

    data = model(2, tabulated=True)
    args = data.copy()
    item = {key: args.pop(key) for key in ("query", "faces", "penalty", "motion")}
    body = ResidentSolid(**args, interactions=[item], device=device)
    result = body.advance(DT, STEPS, record_contact=True)
    oracle = scalar(data, STEPS)
    errors = compare(result, oracle, data)
    assert errors["force_history"] < 2.e-12
    # Small positive clearance on a rotating face immediately after release.
    gaps = result["gap_history"]
    assert np.any((gaps[:-1] < 0.) & (gaps[1:] > 0.))


def test_warped_patch_short_tangential_path_and_hidden_crossing(backend):
    """Along v=1-u, z=.4*u*v rises 4e-7 above the chord at the midpoint."""
    bind, upload = backend
    patch = SQUARE.copy()
    patch[2, 2] = .4
    for height in (2.e-7, 4.e-7, 1.e-5):
        old = np.vstack((patch, [.499, .501, .4*.499*.501 + height]))
        end = old.copy()
        end[4, :2] = [.501, .499]
        end += [.007, -.001, .003]
        plan = bind(old, [pair(motion=.02)])
        for xyz in (old, end):
            result = plan.evaluate(upload(xyz))
            assert result[-1] and result[2][0] > 0.
        center = plan.evaluate(upload(.5*(old+end)))
        assert center[-1]
        assert bool(center[2][0] > 1.e-14) == (height > 4.e-7)
        # The endpoint distance sum is far smaller than the relative
        # travel. No plane separates the endpoints from the corner hull.
        swept = plan.evaluate(upload(end), upload(old))
        assert bool(swept[-1]) == (height > 4.e-7)


@pytest.mark.parametrize("scale", [1.e-5, 1., 1.e5])
@pytest.mark.parametrize("faces", [QUAD, [[0, 1, 2]]])
def test_first_touch_roundoff_preserves_gap_and_swept_guard(backend, scale, faces):
    bind, upload = backend
    initial = scale * np.vstack((SQUARE, [.7, .2, .01]))
    plan = bind(initial, [pair(faces, motion=2.*scale)])
    end = initial.copy()
    end[-1, 2] = 2 * np.spacing(scale)
    for earlier, later in ((initial, end), (end, initial)):
        sec, pri, gap, energy, valid = plan.evaluate(upload(later), upload(earlier))
        assert valid and float(gap[0]) > 0. and float(energy[0]) == 0.
        assert not np.any(np.asarray(sec)) and not np.any(np.asarray(pri))

    # A near-touch endpoint alone cannot certify the path. The rotating
    # supporting plane z=t*(x-.4) moves past the point and back.
    start = scale * np.vstack((SQUARE, [.85, .1, 1.e-15]))
    moved = start.copy()
    moved[:4, 2] = start[:4, 0] - .4 * scale
    moved[4, 0] = .35 * scale
    plan = bind(start, [pair(faces, motion=2.*scale)])
    for x in (start, moved):
        _, _, gap, _, valid = plan.evaluate(upload(x))
        assert valid and float(gap[0]) > 0.
    assert not plan.evaluate(upload(moved), upload(start))[-1]
