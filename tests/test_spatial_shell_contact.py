# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical-face and vector slip checks on installed public declarations."""

import numpy as np
import pytest
from mpi4py import MPI
from agentfem import (
    amplitudes,
    boundary_models as bm,
    constitutive,
    interactions,
    mesh,
    models,
    operators,
    solvers,
    steps,
    studies,
)


def blank(kind="triangle", nx=1, ny=1, width=2.0, length=1.0, thickness=0.2, *, study=None, layers=5):
    domain = mesh.mapped_grid(
        axes=(np.linspace(0, length, nx + 1), np.linspace(0, width, ny + 1)),
        cell_type=kind,
        mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))),
        comm=MPI.COMM_SELF,
    )
    if study is None:
        study = studies.static_solid(dimension=3, assumption="shell")
    model = models.create(study=study, mesh=domain)
    model.material(
        constitutive.Hill48Plasticity(
            young=1000.0,
            poisson=0.3,
            plastic_strain=(0.0, 1.0),
            yield_stress=(20.0, 220.0),
            ratios=(1.0,) * 6,
        )
    )
    return model, operators.plastic_shell(model, thickness=thickness, layers=layers)


def stage(model, shell, n=2, duration=2.0, **kw):
    return model.step(
        kind="nonlinear_static",
        target=shell,
        amplitude=amplitudes.constant(1.0),
        incrementation=steps.fixed(n),
        duration=duration,
        solver_options=solvers.NonlinearSolverOptions(atol=1.0e-9, rtol=1.0e-10, max_it=30),
        **kw,
    )


def pair(mu=None, k=1000.0):
    return interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(k),
        friction=None if mu is None else bm.penalty_coulomb_friction_law(mu, 100.0),
    )


def sandwich(kind, mu=None, k=1000.0, control=None, *, punch_degree=4, **kwargs):
    model, shell = blank(kind, **kwargs)
    model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
    bottom = bm.rigid_plane(point=(0.0, 0.0, -0.1), normal=(0.0, 0.0, 1.0))
    top = bm.triangulated_rigid_surface(
        vertices=[(-2, -2, 0.1), (-2, 4, 0.1), (4, 4, 0.1), (4, -2, 0.1)], triangles=[(0, 1, 2), (0, 2, 3)]
    )
    translate = bm.PrescribedRigidMotionSchedule.translation
    model.add_boundary_model(pair(k=k).shell_surface(bottom, side="bottom", name="die"))
    model.add_boundary_model(
        pair(mu, k).shell_surface(
            top,
            side="top",
            name="punch",
            rim="reject",
            quadrature_degree=punch_degree,
            force_control=control,
            motion=None if control is not None else translate((0.06, 0.08, -0.02), end_time=2.0),
        )
    )
    return model, shell


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral"])
def test_sandwich(kind):
    model, shell = sandwich(kind)
    load = stage(model, shell)
    assert abs(load.contact_preflight()["punch"]["minimum_gap"]) < 1.0e-12
    load.solve()
    np.testing.assert_allclose(
        shell.displacement.collapse().x.array.reshape(-1, 3)[:, 2], -0.01, atol=1.0e-10
    )
    np.testing.assert_allclose(load.contact_resultant("punch").force, [0, 0, -20], atol=1.0e-8)
    np.testing.assert_allclose(load.contact_resultant("punch").moment, [-20, 10, 0], atol=1.0e-8)
    np.testing.assert_allclose(load.contact_resultant("die").force, [0, 0, 20], atol=1.0e-8)
    assert load.contact_work("punch") == pytest.approx(0.2)


def test_independent_tool_quadratures_keep_balance_and_release():
    model, shell = sandwich("quadrilateral", mu=.25, punch_degree=8)
    load = stage(model, shell)
    load.solve()
    assert len(load.contact_samples("die")["weight"]) == 9
    assert len(load.contact_samples("punch")["weight"]) == 25
    np.testing.assert_allclose(load.contact_resultant("die").force, [0, 0, 20], atol=1.e-8)
    np.testing.assert_allclose(load.contact_resultant("punch").force, [3, 4, -20], atol=1.e-8)
    # Linear growth in normal and tangential forces under prescribed travel.
    assert load.contact_work("punch") == pytest.approx(.5*(3*.06+4*.08+20*.02))
    frozen = load.frozen_contact_load("punch")
    assert frozen.measure.metadata()["quadrature_degree"] == 8
    with pytest.raises(NotImplementedError, match="Q1 shell"):
        stage(*sandwich("triangle", punch_degree=8))


def test_read_static_scene_and_reject_misaligned_record(tmp_path):
    pytest.importorskip("pyvista")
    import json
    from agentfem import results

    root = tmp_path/"source"
    root.mkdir()
    model, shell = sandwich("quadrilateral", mu=.25, punch_degree=8)
    step = stage(model, shell)
    result = results.SimulationResult("Supported coupon")
    with results.AcceptedFields.shell_series(result, root/"plate.xdmf", length_unit="mm") as frames:
        step.solve(accepted=frames.with_tools(step, root/"tools", result=result, prefix="press_"))
    manifest = root/"result.json"
    result.write_manifest(manifest)
    scene = results.read_shell_scene(manifest, prefix="press_")
    np.testing.assert_allclose(scene["surfaces"]["punch"]["vertices"][0], [-1.94, -1.92, .08])
    np.testing.assert_allclose(scene["surfaces"]["die"]["point"], [0., 0., -.1])
    np.testing.assert_allclose(scene["history"]["tools"]["punch"]["resultant"]["force"],
                               [3., 4., -20.], atol=1.e-8)
    assert scene["history"]["time"] == 2.
    history = root/"tools/history.jsonl"
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    rows[-1]["time"] = np.nextafter(2., 3.)
    history.write_text("".join(json.dumps(row)+"\n" for row in rows))
    # A fresh valid seal cannot excuse a mismatch in the stored clocks.
    result.write_manifest(manifest)
    with pytest.raises(ValueError, match="sheet clock"):
        results.read_shell_scene(manifest, prefix="press_")


def test_vector_slide_and_checkpoint(tmp_path):
    model, shell = sandwich("triangle", mu=0.25)
    load = stage(model, shell, n=1, duration=1.0)
    load.solve()
    saved = tmp_path / "state.json"
    shell.save(saved, path_identity="compression")
    load.solve()
    after = load.contact_samples("punch")
    np.testing.assert_allclose(load.contact_resultant("punch").force, [3.0, 4.0, -20.0], atol=1e-7)
    assert np.all(after["dissipation"] > 0)
    # Change of tool law must be caught before continuing.
    wrong, other = sandwich("triangle", mu=0.2)
    other.load(saved, path_identity="compression")
    with pytest.raises(ValueError, match="changed"):
        stage(wrong, other)
    new, resumed = sandwich("triangle", mu=0.25)
    resumed.load(saved, path_identity="compression")
    cont = stage(new, resumed, n=1, duration=1.0)
    np.testing.assert_allclose(cont.contact_resultant("punch").force, [1.5, 2.0, -10.0], atol=1e-7)
    cont.solve()
    for key, v in cont.contact_samples("punch").items():
        np.testing.assert_allclose(v, after[key], rtol=1e-10, atol=1e-11)
    assert cont.contact_work("punch") == pytest.approx(load.contact_work("punch"))
    np.testing.assert_allclose(shell.state.x.array, resumed.state.x.array, atol=1e-11)


@pytest.mark.parametrize("mu", [None, 0., .3])
def test_force_only_curved_face_preserves_trial_fields_and_history(mu):
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    tool = bm.rigid_sphere((0., 0., 0.), 5.)
    projector = ToolProjector(pair(mu).shell_surface(tool, name="sphere", side="bottom"))
    reference = old = None
    for shift, height in ((0., 5.01), (.001, 4.99), (.1, 4.99), (-.1, 4.99),
                          (-.1, 5.02), (.1, 4.99)):
        # Simultaneous flight, stick and slip; normals turn even during opening.
        x = np.array([[shift, .002, height], [.01*shift, 0., height], [.5, .1, 5.1]])
        position = np.array([0., .003*shift, 0.])
        reference, _ = face_response(projector, x, position, reference)
        before = {} if old is None else {k: v.copy() for k, v in old.items()}
        trial, K = face_response(projector, x, position, old, tangent=False)
        assert K is None and trial.keys() == reference.keys()
        for key in trial:
            np.testing.assert_array_equal(trial[key], reference[key])
        for key in before:
            np.testing.assert_array_equal(old[key], before[key])
            assert not np.shares_memory(trial[key], old[key])
        old = trial
    if mu == .3:
        assert old["released"][0] > 0. and old["dissipation"][0] > 0.


def test_force_only_face_rejects_bad_history_and_normal_reversal():
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    tool = bm.rigid_sphere((0., 0., 0.), 5.)
    projector = ToolProjector(pair(.3).shell_surface(tool, name="sphere", side="bottom"))
    x = np.array([[0., 0., 4.99]])
    zero = np.zeros(3)
    old, _ = face_response(projector, x, zero)
    with pytest.raises(ValueError, match="normal reversal"):
        face_response(projector, -x, zero, old, tangent=False)
    with pytest.raises(ValueError, match="tangent plane"):
        face_response(projector, x, zero, dict(old, elastic_slip=x), tangent=False)
    with pytest.raises(ValueError, match="negative"):
        face_response(projector, x, zero, dict(old, released=np.array([-1.])), tangent=False)


def test_force_only_face_honors_law_overrides_and_rejects_energy_overflow():
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    class RejectFriction(bm.PenaltyCoulombFrictionLaw):
        def evaluate(self, **kwargs):
            raise ValueError("custom friction refusal")

    plane = bm.rigid_plane(point=(0., 0., 0.), normal=(0., 0., 1.))
    prop = interactions.ContactProperty(normal=pair().normal, friction=RejectFriction(.3, 100.))
    projector = ToolProjector(prop.shell_surface(plane, name="die", side="bottom"))
    with pytest.raises(ValueError, match="custom friction refusal"):
        face_response(projector, np.array([[0., 0., -.01]]), np.zeros(3), tangent=False)
    # Finite pressure does not imply finite stored energy.
    projector = ToolProjector(pair().shell_surface(plane, name="die", side="bottom"))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="energy"):
        face_response(projector, np.array([[0., 0., -1.e154]]), np.zeros(3), tangent=False)


@pytest.mark.parametrize("increment", [0.0001, 0.1])
def test_curved_slide_consistent_tangent(increment):
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    tool = bm.rigid_sphere((0.0, 0.0, 0.0), 5.0)
    projector = ToolProjector(pair(0.3).shell_surface(tool, name="sphere", side="bottom"))
    zero = np.zeros(3)
    first, _ = face_response(projector, np.array([[0.0, 0.0, 4.99]]), zero)
    x0 = np.array([[0.001, 0.002, 4.99]])
    old, _ = face_response(projector, x0, zero, first)
    x = x0 + np.array([[increment, 0.0, 0.0]])
    v = np.array([[0.21, 0.09, 0.31]])
    _, K = face_response(projector, x, zero, old)
    exact = K[0] @ v[0]

    def value(y):
        return face_response(projector, y, zero, old)[0]["traction"][0]

    for h in (1.0e-5, 1.0e-6, 1.0e-7):
        np.testing.assert_allclose(
            (value(x + h * v) - value(x - h * v)) / (2 * h), exact, rtol=1e-5, atol=1e-5
        )


def test_planar_limit_matches_profile_every_frame():
    model, shell = blank()
    model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
    for sign, name in ((-1.0, "die"), (1.0, "punch")):
        binding = interactions.ShellContact(property=pair(), plane="xz", signed_offset=0.1 * sign)
        plane = bm.rigid_plane(point=(0.0, sign * 0.1), normal=(0.0, -sign))
        motion = (
            bm.PrescribedRigidMotionSchedule.translation((0.0, -0.02), end_time=2.0) if sign > 0 else None
        )
        model.add_boundary_model(binding.tool(plane, motion=motion, name=name))

    def series(m, s):
        step = stage(m, s, n=5)
        data = []

        def sample(target, f):
            data.append(
                [
                    f,
                    *step.contact_resultant("punch").force,
                    *step.contact_resultant("die").force,
                    *target.state.x.array,
                ]
            )

        step.solve(accepted=sample)
        return np.array(data)

    np.testing.assert_allclose(series(model, shell), series(*sandwich("triangle")), atol=1.0e-8)


def test_curve_projection_vs_exhaustive_and_rims():
    from agentfem.boundary_models.shell_surface import ToolProjector

    u, v = np.meshgrid(np.linspace(-1, 1, 10), np.linspace(-1, 1, 7), indexing="ij")
    vertices = np.column_stack([u.ravel(), v.ravel(), (0.05 * u * u + 0.07 * v * v).ravel()])
    tool = bm.triangulated_rigid_surface(
        vertices=vertices, triangles=mesh.triangle_grid_connectivity(u.shape)
    )

    def project(rim):
        return ToolProjector(pair().shell_surface(tool, side="bottom", name="die", rim=rim))

    p = project("leave")
    points = np.random.default_rng(55).uniform([-1.1, -1.2, -0.2], [1.2, 1.1, 0.15], (400, 3))
    b = p.search.query(points)
    a = p.tree._candidate_evidence(points, None, require_same_normal=False)
    np.testing.assert_allclose(a.closest_points, b.closest_points, atol=1e-10, rtol=0.0)
    np.testing.assert_array_equal(a.ambiguous, b.ambiguous)
    plane = bm.triangulated_rigid_surface(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], triangles=[(0, 1, 2)])
    with pytest.raises(ValueError, match="rim"):
        pair().shell_surface(plane, side="top", name="tool")
    point = np.array([[0.4, -0.2, -0.1]])
    for policy in ("leave", "reject"):
        proj = ToolProjector(pair().shell_surface(plane, side="top", name="tool", rim=policy))
        if policy == "leave":
            assert proj.evaluate(point)[2][0]
        else:
            with pytest.raises(ValueError, match="active free rim"):
                proj.evaluate(point)


def test_sloped_plane_sliding_static_balance():
    # CGS-4 analogue, frictional plane and horizontal spring. Forces in N.
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    normal = np.array([-0.1, 0.0, 1.0]) / np.sqrt(1.01)
    tangent = np.array([1.0, 0.0, 0.1]) / np.sqrt(1.01)
    tool = bm.rigid_plane(point=(0.0, 0.0, 0.0), normal=normal)
    prop = interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(1.0e5),
        friction=bm.penalty_coulomb_friction_law(0.1, 1.0e4),
    )
    p = ToolProjector(prop.shell_surface(tool, name="slope", side="bottom"))
    zero = np.zeros(3)
    first, _ = face_response(p, np.array([-0.001 * normal]), zero)
    from scipy.optimize import root

    def residual(y):
        dist, depth = y
        row, _ = face_response(p, np.array([dist * tangent - depth * normal]), zero, first)
        return row["traction"][0, [0, 2]] + np.array([1500.0 - 9 * 98 * dist * tangent[0], -3058.0])

    answer = root(residual, [1.0, 0.03])
    assert answer.success
    assert answer.x[0] * tangent[0] == pytest.approx(1.0, abs=0.001)


def test_cyclic_slip_release_recontact_and_rollback(monkeypatch):
    model, shell = blank("quadrilateral")
    for field in (shell.displacement, shell.rotation):
        model.fix(field, on=mesh.everywhere(), components=("x", "y", "z"))
    tool = bm.rigid_plane(point=(0.0, 0.0, 0.1), normal=(0.0, 0.0, -1.0))
    x = amplitudes.tabular(range(6), [0.0, 0.1, -0.1, -0.2, 0.8, 0.8])
    z = amplitudes.tabular(range(6), [0.0, -0.01, -0.01, 0.01, 0.01, -0.01])
    model.add_boundary_model(
        pair(0.25).shell_surface(
            tool, name="tool", side="top", translation=(x, amplitudes.constant(0.0), z)
        )
    )
    step = stage(model, shell, n=1, duration=1.0)
    step.solve()
    old = step.contact_samples("tool")
    assert old["sliding"].all()
    np.testing.assert_allclose(step.contact_resultant("tool").force, [5.0, 0.0, -20.0], atol=1e-9)
    with monkeypatch.context() as patch:

        def reject(time):
            raise RuntimeError("injected rejection")

        patch.setattr(shell, "_accept_current", reject)
        with pytest.raises(RuntimeError, match="injected"):
            step.solve()
    assert shell.accepted_increment == 1
    for key, value in old.items():
        np.testing.assert_array_equal(step.contact_samples("tool")[key], value)
    step.solve()
    np.testing.assert_allclose(step.contact_resultant("tool").force, [-5.0, 0.0, -20.0], atol=1e-9)
    after = step.contact_samples("tool")
    assert np.all(after["dissipation"] > old["dissipation"])
    step.solve()
    assert (step.contact_samples("tool")["released"] > 0.0).all()
    np.testing.assert_allclose(step.contact_resultant("tool").force, 0.0)
    step.solve()
    step.solve()
    np.testing.assert_allclose(step.contact_resultant("tool").force, [0.0, 0.0, -20.0], atol=1e-9)
    np.testing.assert_allclose(step.contact_samples("tool")["dissipation"], after["dissipation"])


def test_detached_predictor_resets_but_tool_can_recontact(monkeypatch):
    model, shell = blank("quadrilateral")
    for field in (shell.displacement, shell.rotation):
        model.fix(field, on=mesh.everywhere(), components=("x", "y", "z"))
    plane = bm.rigid_plane(point=(0.0, 0.0, 0.1), normal=(0.0, 0.0, -1.0))
    z = amplitudes.tabular(range(5), [0., -.01, .01, .02, -.01])
    zero = amplitudes.constant(0.)
    model.add_boundary_model(pair().shell_surface(
        plane, name="tool", side="top", translation=(zero, zero, z)))
    step = model.step(kind="nonlinear_static", target=shell, duration=4.,
                      amplitude=amplitudes.constant(1.),
                      incrementation=steps.automatic(initial=.25, maximum=.25, minimum=.01))
    advance = step._faces.advance
    solve = shell.solve_increment
    starts, forces = [], []

    def perturb(*args, **kw):
        if kw["time"] >= 3.:
            shell.state.x.array[0] += 1.e-13  # injected secant predictor drift
        return advance(*args, **kw)

    def observe(*args, **kw):
        starts.append(np.max(np.abs(shell.state.x.array-shell._accepted_state.x.array)))
        return solve(*args, **kw)

    monkeypatch.setattr(step._faces, "advance", perturb)
    monkeypatch.setattr(shell, "solve_increment", observe)
    step.solve(accepted=lambda *_: forces.append(step.contact_resultant("tool").force[2]))
    np.testing.assert_array_equal(starts, np.zeros(4))
    np.testing.assert_allclose(forces, [-20., 0., 0., -20.], atol=1.e-9)


def test_raw_shell_archive(tmp_path):
    from agentfem import results
    import json
    from xml.etree import ElementTree

    step = stage(*sandwich("quadrilateral", mu=0.25))
    step.solve()
    result = results.SimulationResult("archive")
    paths = results.export_accepted_contact_points(
        step, tmp_path, result=result, units={"pressure": "MPa"}, vtk_view=True
    )
    for key, shape in (("normal_pressure", ()), ("friction_traction", (3,))):
        field = result.fields[f"rigid_contact_{key}_raw"]
        assert field.unit == "MPa" and field.as_dict()["value_shape"] == shape
    meta = json.loads(paths["contact_point_metadata"].read_text())
    assert meta["accepted_increment"] == 2 and meta["coordinate_value"] == 2.0
    with np.load(paths["contact_points"], allow_pickle=False) as data:
        i = data["pair_index"] == 1
        np.testing.assert_allclose(
            data["reference_weights"][i] @ data["surface_friction_tractions"][i], [-3, -4, 0], atol=1e-8
        )
        root = ElementTree.parse(paths["contact_point_view"])
        assert int(root.find(".//Piece").attrib["NumberOfPoints"]) == len(i)
    assert len(result.fields) == 2


def test_offset_region_and_interference_diagnostic():
    gaps = []
    for t in (0.2, 0.4):
        model, shell = blank("quadrilateral", nx=2, thickness=t)
        selection = mesh.cell_region(model.domain, tag=2, name="left", marker=lambda x: x[0] < 0.51)
        tool = bm.rigid_plane(point=(0.0, 0.0, 0.3), normal=(0.0, 0.0, -1.0))
        model.add_boundary_model(pair().shell_surface(tool, side="top", name="tool", region=selection))
        entry = stage(model, shell).contact_preflight()["tool"]
        assert entry["points"] == 9
        gaps.append(entry["minimum_gap"])
    assert gaps[0] - gaps[1] == pytest.approx(0.1)
    model, shell = blank()
    inverted = bm.rigid_plane(point=(0.0, 0.0, 0.2), normal=(0.0, 0.0, 1.0))
    model.add_boundary_model(pair().shell_surface(inverted, side="top", name="inverted"))
    with pytest.raises(ValueError, match="inverted: initial interference"):
        stage(model, shell).contact_preflight()


def test_eccentric_sphere_discretization_and_integral():
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    R, h, k, e = 50.8, 50.795, 10000.0, 8.0
    sphere = bm.rigid_sphere((e, 0.0, h), R)

    def project(tool, rim=None):
        return ToolProjector(pair(k=k).shell_surface(tool, name="offset", side="top", rim=rim))

    p = project(sphere)
    angles = np.arange(64) * np.pi / 32
    radius = np.sqrt(R**2 - h**2)
    r, w = np.polynomial.legendre.leggauss(16)
    r = (1 + r) * radius / 2
    w = w * r * radius * np.pi / len(angles)
    samples = np.stack(
        (e + np.outer(r, np.cos(angles)), np.outer(r, np.sin(angles)), np.zeros((len(r), len(angles)))),
        axis=2,
    ).reshape(-1, 3)
    state, _ = face_response(p, samples, np.zeros(3))
    force = state["traction"]
    F = np.pi * k * h * (R - h) ** 2
    weights = np.repeat(w, len(angles))
    np.testing.assert_allclose(weights @ force, [0, 0, -F], rtol=1.0e-8, atol=1.0e-8)
    np.testing.assert_allclose(weights @ np.cross(samples, force), [0, e * F, 0], rtol=1.0e-8, atol=1.0e-8)
    errors = []
    for n in (6, 12, 24):
        a = np.linspace(-2.0, 2.0, n + 1)
        x, y = np.meshgrid(a, a, indexing="ij")
        vertices = np.stack([x + e, y, h - np.sqrt(R**2 - x * x - y * y)], axis=-1).reshape(-1, 3)
        cap = bm.triangulated_rigid_surface(
            vertices=vertices, triangles=mesh.triangle_grid_connectivity(x.shape)[:, ::-1]
        )
        q = project(cap, "reject")
        pts = samples[::17]
        c = q.search.query(pts)
        # Exhaustive triangle scan, independent of the query tree.
        from agentfem.boundary_models._batch_triangle import _closest

        triangles = vertices[cap.triangles]
        for pt, nearest in zip(pts, c.closest_points):
            points, _ = _closest(np.broadcast_to(pt, (len(triangles), 3)), triangles)
            assert abs(np.linalg.norm(pt - nearest) - np.linalg.norm(points - pt, axis=1).min()) < 1.0e-8
        g = q.evaluate(pts)[0].signed_gaps
        errors.append(np.linalg.norm(g - state["gap"][::17]))
    assert errors[2] < errors[1] < errors[0]


@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0), (0.6, 0.8)])
def test_sliding_seam_and_torque_balance(direction):
    from dolfinx import fem

    model, shell = blank("quadrilateral")
    for field in (shell.displacement, shell.rotation):
        model.fix(field, on=mesh.everywhere(), components=("x", "y", "z"))
    tool = bm.triangulated_rigid_surface(
        vertices=[(-3, -2.5, 0.1), (-3, 5.5, 0.1), (5, 5.5, 0.1), (5, -2.5, 0.1)],
        triangles=[(0, 1, 2), (0, 2, 3)],
    )
    dx, dy = direction
    motion = bm.PrescribedRigidMotionSchedule.translation((dx, dy, -0.01), end_time=2.0)
    model.add_boundary_model(
        pair(0.25).shell_surface(tool, side="top", name="plate", motion=motion, rim="reject")
    )
    step = stage(model, shell, n=4)
    ids = []
    step.solve(accepted=lambda s, f: ids.append(step.contact_samples("plate")["facets"]))
    F = np.array([5 * dx, 5 * dy, -20.0])
    M = np.cross([0.5, 1.0, 0.1], F)
    contact = step.contact_resultant("plate")
    np.testing.assert_allclose(contact.force, F, atol=1.0e-9)
    np.testing.assert_allclose(contact.moment, M, atol=1.0e-9)
    if dx * dy == 0:
        assert np.any(ids[0] != ids[-1])
    # Recover clamp reactions independently from the unmodified weak form.
    residual = fem.assemble_vector(fem.form(shell.residual - step.work)).array.copy()
    V, u = shell.displacement.function_space.collapse()
    _, r = shell.rotation.function_space.collapse()
    reactions = residual[u].reshape(-1, 3)
    moments = residual[r].reshape(-1, 3)
    origin = V.tabulate_dof_coordinates()
    np.testing.assert_allclose(reactions.sum(axis=0) + F, 0.0, atol=1.0e-8)
    np.testing.assert_allclose(
        np.cross(origin, reactions).sum(axis=0) + moments.sum(axis=0) + M, 0.0, atol=1.0e-8
    )


def test_torus_normal_derivative_and_invalid_axes():
    tool = bm.rigid_torus((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5.0, 1.0)
    x = np.array([[4.0, 1.0, 0.7], [5.2, 1.1, -0.3]])
    dx = np.array([[0.1, 0.5, 0.2], [0.2, -0.4, 0.5]])
    H = tool.gap_differential(tool.project(x)).hessian
    h = 1.0e-6
    fd = (tool.project(x + h * dx).normals - tool.project(x - h * dx).normals) / (2 * h)
    np.testing.assert_allclose(fd, np.einsum("ijk,ik->ij", H, dx), rtol=1.0e-6)
    with pytest.raises(ValueError, match="singular"):
        tool.project(np.zeros((1, 3)))


def test_clamped_swept_profile_work_and_release():
    def strip(spatial):
        model, shell = blank(nx=4, ny=2)
        for field in (shell.displacement, shell.rotation):
            model.fix(field, on=mesh.plane("x", 0.0), components=("x", "y", "z"))
        translate = bm.PrescribedRigidMotionSchedule.translation
        if spatial:
            plane = bm.triangulated_rigid_surface(
                vertices=[(-1, -1, 0.1), (-1, 3, 0.1), (2, 3, 0.1), (2, -1, 0.1)],
                triangles=[(0, 1, 2), (0, 2, 3)],
            )
            tool = pair(k=100.0).shell_surface(
                plane,
                side="top",
                name="load",
                rim="reject",
                motion=translate((0.0, 0.0, -0.08), end_time=2.0),
            )
        else:
            plane = bm.rigid_plane(point=(0.0, 0.1), normal=(0.0, -1.0))
            prop = interactions.ShellContact(
                property=pair(k=100.0), plane="xz", signed_offset=0.1, track_work=True
            )
            tool = prop.tool(plane, name="load", motion=translate((0.0, -0.08), end_time=2.0))
        model.add_boundary_model(tool)
        step = stage(model, shell, n=10)
        forces = []
        step.solve(accepted=lambda s, f: forces.append(abs(step.contact_resultant("load").force[2])))
        work = step.contact_work("load")
        release = model.stage("free", inherit_model_boundaries=False)
        release.activate_load(step.frozen_contact_load("load"))
        model.step(
            kind="nonlinear_static",
            target=shell,
            configuration=release,
            duration=1.0,
            amplitude=amplitudes.ramp(1.0, 0.0),
            incrementation=steps.fixed(10),
        ).solve()
        return max(forces), work, shell.displacement.collapse().x.array.copy()

    for old, new in zip(strip(False), strip(True)):
        assert np.linalg.norm(old) > 1.0e-6
        assert np.linalg.norm(old - new) / np.linalg.norm(old) < 0.02


def test_result_metadata_and_corrupt_checkpoint(tmp_path):
    model, shell = sandwich("triangle", mu=0.25)
    step = stage(model, shell)
    result = step.solve_result()
    assert result.metadata["spatial_contact"]["increment"] == 2
    import json

    saved = tmp_path / "shell.json"
    shell.save(saved, path_identity="run")
    file = json.loads(saved.read_text())["spatial_contact"]["pairs"]["punch"]["file"]
    (tmp_path / file["path"]).write_bytes(b"truncated")
    with pytest.raises((ValueError, RuntimeError)):
        shell.load(saved, path_identity="run")
    np.testing.assert_allclose(step.contact_resultant("punch").force, [3.0, 4.0, -20.0], atol=1.0e-8)


def test_zero_friction_and_rotating_tools_rejected():
    model, shell = sandwich("triangle", mu=0.0)
    step = stage(model, shell)
    step.solve()
    np.testing.assert_allclose(step.contact_samples("punch")["friction"], 0.0)
    tool = bm.rigid_plane(point=(0.0, 0.0, 0.1), normal=(0.0, 0.0, -1.0))
    motion = bm.PrescribedRigidMotionSchedule(
        bm.prescribed_rigid_motion(translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.1, 0.0)), 0.0, 1.0
    )
    with pytest.raises(ValueError, match="translation"):
        pair().shell_surface(tool, side="top", name="unsupported", motion=motion)


def test_interrupted_series_preserves_only_committed_frames(tmp_path):
    import json
    from xml.etree import ElementTree

    import h5py
    from agentfem import results

    model, shell = sandwich("quadrilateral", mu=0.25)
    draw = stage(model, shell)
    result = results.SimulationResult("aborted")
    output = tmp_path / "draw.xdmf"
    checkpoint = tmp_path / "resume.json"
    with (
        pytest.raises(InterruptedError),
        results.AcceptedFields.shell_series(result, output, length_unit="mm") as frames,
    ):
        record = frames.with_tools(draw, tmp_path / "tools", result=result)
        record(shell)

        def stop(state, fraction):
            record(state, fraction)
            state.save(checkpoint, path_identity="stop")
            raise InterruptedError("simulated interruption after commit")

        draw.solve(accepted=stop)
    assert not output.exists()
    xml = ElementTree.parse(tmp_path / "draw.partial.xdmf")
    times = [float(t.get("Value")) for t in xml.findall(".//Time")]
    assert times == [0.0, 1.0]
    location = xml.findall(".//Attribute[@Name='U']/DataItem")[-1].text.split(":")[1]
    with h5py.File(tmp_path / "draw.h5", "r") as h5:
        np.testing.assert_allclose(h5[location][:, 2], -0.005, atol=1.0e-10)
    other, new = sandwich("quadrilateral", mu=0.25)
    new.load(checkpoint, path_identity="stop")
    remaining = stage(other, new, n=1, duration=1.0)
    with results.AcceptedFields.shell_series(
        result, tmp_path / "continued.xdmf", length_unit="mm"
    ) as frames:
        record = frames.with_tools(
            remaining, tmp_path / "continued", result=results.SimulationResult("tail")
        )
        remaining.solve(accepted=record)
    rows = [
        json.loads(line)
        for folder in ("tools", "continued")
        for line in (tmp_path / folder / "history.jsonl").read_text().splitlines()
    ]
    assert [row["increment"] for row in rows] == [0, 1, 2]
    assert [row["time"] for row in rows] == [0.0, 1.0, 2.0]
    np.testing.assert_allclose(remaining.contact_resultant("punch").force, [3.0, 4.0, -20.0], atol=1.0e-9)


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral"])
def test_force_controlled_spatial_tool_and_restart(kind, tmp_path):
    import json
    from agentfem import results

    force = amplitudes.tabular([0.0, 1.0, 2.0], [0.0, 10.0, 20.0])
    control = interactions.ForceControlledTranslation((0.0, 0.0, -1.0), force, (0.0, 0.05), 0.007, 1.0e-8)
    model, shell = sandwich(kind, mu=0.2, control=control)
    step = stage(model, shell, n=1, duration=1.0)
    assert step.tool_travel == 0.0
    assert step.contact_preflight()["punch"]["force_control"]["direction"] == (0.0, 0.0, -1.0)
    step.solve()
    assert step.tool_travel == pytest.approx(0.01)
    assert shell.accepted_increment == 1
    saved = tmp_path / "force.json"
    shell.save(saved, path_identity="control")
    step.solve()
    new, resumed = sandwich(kind, mu=0.2, control=control)
    resumed.load(saved, path_identity="control")
    again = stage(new, resumed, n=1, duration=1.0)
    assert again.tool_travel == pytest.approx(0.01)
    again.solve()
    assert resumed.accepted_increment == 2
    assert again.tool_travel == pytest.approx(0.02)
    assert again.contact_work("punch") == pytest.approx(0.2)
    np.testing.assert_allclose(again.contact_resultant("punch").force, [0.0, 0.0, -20.0], atol=1.0e-8)
    np.testing.assert_allclose(step.shell.state.x.array, resumed.state.x.array, atol=1.0e-10)
    meta = results.export_accepted_contact_points(again, tmp_path / "export")["contact_point_metadata"]
    assert json.loads(meta.read_text())["pairs"][1]["translation"][2] == pytest.approx(-0.02)


def test_spatial_unreachable_force_rolls_back():
    force = amplitudes.tabular([0.0, 1.0, 2.0], [0.0, 10.0, 80.0])
    control = interactions.ForceControlledTranslation((0.0, 0.0, -1.0), force, (0.0, 0.05), 0.007, 1.0e-8)
    model, shell = sandwich("quadrilateral", mu=0.2, control=control)
    step = stage(model, shell, n=1, duration=1.0)
    step.solve()
    before = step.contact_samples("punch")
    layers = shell.section.snapshot()
    with pytest.raises(ValueError, match="travel_bounds"):
        step.solve()
    assert shell.accepted_increment == 1 and shell.accepted_time == 1.0
    assert step.tool_travel == pytest.approx(0.01)
    for k, value in before.items():
        np.testing.assert_array_equal(value, step.contact_samples("punch")[k])
    for k, value in layers.items():
        np.testing.assert_array_equal(value, shell.section.snapshot()[k])


def test_require_consistent_tool_control_dimension():
    ctrl = interactions.ForceControlledTranslation((0.0, -1.0), 10.0, (0.0, 0.05), 0.007, 1.0e-8)
    with pytest.raises(ValueError, match="3D"):
        sandwich("triangle", control=ctrl)
    tool = bm.rigid_plane(point=(0.0, 0.1), normal=(0.0, -1.0))
    ctrl3 = interactions.ForceControlledTranslation((0.0, 0.0, -1.0), 10.0, (0.0, 0.05), 0.007, 1.0e-8)
    with pytest.raises(ValueError, match="2D"):
        interactions.ShellContact(property=pair(), plane="xz", signed_offset=0.1).tool(
            tool, force_control=ctrl3
        )


@pytest.mark.parametrize("surface", ["plane", "sphere"])
@pytest.mark.parametrize("increment", [0.002, 0.16])
def test_first_touch_tangent_includes_active_fraction(surface, increment):
    """The slip accumulated after first touch must stay in the tangent plane."""
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    tool = (
        bm.rigid_plane(point=(0.0, 0.0, 5.0), normal=(0.0, 0.0, 1.0))
        if surface == "plane"
        else bm.rigid_sphere((0.0, 0.0, 0.0), 5.0)
    )
    projector = ToolProjector(pair(0.3).shell_surface(tool, name="tool", side="bottom"))
    zero = np.zeros(3)
    old, _ = face_response(projector, np.array([[0.0, 0.0, 5.02]]), zero)
    x = np.array([[increment, 0.0, 4.99]])
    state, K = face_response(projector, x, zero, old)
    assert old["gap"][0] > 0 > state["gap"][0]
    assert bool(state["sliding"][0]) == (increment > 0.1)
    for h in (1.0e-6, 1.0e-7):
        for vector in np.eye(3):
            plus = face_response(projector, x + h * vector, zero, old)[0]["traction"]
            minus = face_response(projector, x - h * vector, zero, old)[0]["traction"]
            np.testing.assert_allclose((plus - minus)[0] / (2 * h), K[0] @ vector, rtol=1.0e-5, atol=1.0e-5)


def test_ambiguous_trial_requests_cutback_but_preserves_initial_and_fixed_errors(monkeypatch):
    from agentfem.boundary_models.shell_surface import AmbiguousProjection

    model, shell = sandwich("quadrilateral", mu=0.2)
    initial = stage(model, shell)
    face = initial.contacts["punch"]

    def invalid(*args, **kwargs):
        raise AmbiguousProjection("two possible contact points")

    with monkeypatch.context() as patch:
        patch.setattr(face, "trial", invalid)
        with pytest.raises(ValueError, match="two possible"):
            initial.contact_preflight()
    original = face.trial

    def reject_trial(*args, **kwargs):
        return original(*args, **kwargs) if kwargs.get("initial") else invalid()

    monkeypatch.setattr(face, "trial", reject_trial)
    with pytest.raises(ValueError, match="two possible"):
        initial.solve()
    assert shell.accepted_increment == 0
    step = model.step(
        kind="nonlinear_static",
        target=shell,
        amplitude=amplitudes.constant(1.0),
        duration=2.0,
        incrementation=steps.automatic(initial=1.0, maximum=1.0, minimum=0.1, cutback_factor=0.5),
    )
    punch = step.contacts["punch"]
    trial = punch.trial

    def reject_large(time, *args, **kwargs):
        if time - shell.accepted_time > 1.01:
            invalid()
        return trial(time, *args, **kwargs)

    monkeypatch.setattr(punch, "trial", reject_large)
    accepted = []
    step.solve(accepted=lambda s, f: accepted.append(s.accepted_time))
    assert accepted == [1.0, 2.0]
    np.testing.assert_allclose(step.contact_resultant("punch").force[2], -20.0, atol=1.0e-7)


@pytest.mark.parametrize("supported", [False, True])
def test_open_tools_screen_free_motion_and_first_contact(supported):
    model, shell = blank("quadrilateral")
    model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
    if supported:
        model.fix(shell.displacement, on=mesh.plane("x", 0.), components=("z",))
    for name, side, sign in (("punch", "top", 1.), ("die", "bottom", -1.)):
        surface = bm.rigid_plane(point=(0., 0., sign*.11), normal=(0., 0., -sign))
        motion = (bm.PrescribedRigidMotionSchedule.translation((.06, .08, -.04), end_time=2.)
                  if sign > 0 else None)
        model.add_boundary_model(pair(.25).shell_surface(surface, name=name, side=side, motion=motion))
    probe = stage(model, shell).contact_preflight()
    assert probe["punch"]["minimum_gap"] == pytest.approx(.01)
    assert probe["punch"]["first_trial_time"] == 1.
    assert "first_trial_time" not in probe["die"]
    assert probe["die"].get("free_translation_axes", []) == ([] if supported else ["z"])
    assert shell.accepted_increment == 0 and not shell._spatial_states
    if supported:
        step = model.step(kind="nonlinear_static", target=shell, duration=2.,
                          amplitude=amplitudes.constant(1.), incrementation=steps.at(.2, .3, .5, .75, 1.))
        assert "warnings" not in step.contact_preflight()["punch"]
        forces = []
        step.solve(accepted=lambda *_: forces.append(step.contact_resultant("punch").force[2]))
        assert forces[0] == 0. and forces[1] < 0.
        assert step.contact_resultant("die").force[2] > 0.
        assert np.max(step.contact_samples("punch")["dissipation"]) > 0.


def test_explicit_shell_scope_agrees_with_preflight():
    from agentfem.step_providers import StepCapabilityError

    study = studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")
    model, shell = sandwich("quadrilateral", mu=.25, layers=7, study=study)
    options = dict(dt=1.e-7, steps=2)
    report = models.step_capability(model, target=shell, options=options)
    assert not report["supported"] and not report["ready"]
    with pytest.raises(StepCapabilityError, match="AFM-SHELL-EXPLICIT-SCOPE") as caught:
        model.step(target=shell, **options)
    reasons = caught.value.details()["rejection_reasons"]
    assert reasons == report["rejection_reasons"]
    assert any("density" in r["message"] for r in reasons)
    assert shell.accepted_increment == 0


def _trial_step(policy):
    model, shell = sandwich("quadrilateral", mu=.25, layers=7)
    return model.step(kind="nonlinear_static", target=shell, amplitude=amplitudes.constant(1.),
                      duration=2., incrementation=policy)


def test_material_return_cutback_preserves_contacts_and_layers(monkeypatch):
    from agentfem._trial_failures import MaterialReturnError

    ref = _trial_step(steps.fixed(2))
    ref.solve()
    step = _trial_step(steps.automatic(initial=1., maximum=1., minimum=.1, cutback_factor=.5))
    shell = step.shell
    material = shell.section.material
    evaluate = material.update_array_batch
    trials, frames = [], []

    def reject_after_contact(request):
        trials.append(request.time_increment)
        if len(trials) == 2:
            # The first residual has already evaluated both moving faces.
            raise MaterialReturnError("synthetic return", {"residual_inf": .03}, point_id=10)
        return evaluate(request)

    monkeypatch.setattr(material, "update_array_batch", reject_after_contact)
    step.solve(accepted=lambda s, f: frames.append(s.accepted_time))
    assert trials[:3] == [2., 2., 1.]
    assert frames == [1., 2.] and shell.accepted_increment == 2
    np.testing.assert_allclose(shell.state.x.array, ref.shell.state.x.array, atol=1.e-11, rtol=0.)
    for key, values in ref.shell.section.snapshot().items():
        np.testing.assert_allclose(shell.section.snapshot()[key], values, atol=1.e-10, rtol=1.e-11)
    for name in ("die", "punch"):
        assert step.contact_work(name) == pytest.approx(ref.contact_work(name), abs=1.e-12)
        for key, values in ref.contact_samples(name).items():
            np.testing.assert_allclose(step.contact_samples(name)[key], values, atol=1.e-10, rtol=1.e-11)
    np.testing.assert_allclose(step.contact_resultant("punch").force, [3., 4., -20.], atol=1.e-8)


def test_cutback_from_yielded_shell_preserves_layer_work(monkeypatch):
    from agentfem._trial_failures import MaterialReturnError

    def tension(policy):
        model, shell = blank("quadrilateral", layers=7)
        edges = mesh.partition_boundaries(model.domain, right=lambda x: np.isclose(x[0], 1.))
        model.fix(shell.displacement, on=mesh.plane("x", 0.), components=("x",))
        model.fix(shell.displacement, on=mesh.plane("y", 0.), components=("y",))
        model.fix(shell.displacement, on=mesh.everywhere(), components=("z",))
        model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
        model.traction((6., 0., 0.), on=edges["right"])
        return model.step(kind="nonlinear_static", target=shell, duration=1.,
                          amplitude=amplitudes.ramp(0., 1.), incrementation=policy,
                          solver_options=solvers.NonlinearSolverOptions(atol=1.e-10, rtol=1.e-11))

    step = tension(steps.automatic(initial=.25, maximum=.25, minimum=.01, cutback_factor=.5))
    law = step.shell.section.material
    integrate = law.update_array_batch
    rejected = []
    def fail_once(request):
        if request.time == 1. and not rejected:
            rejected.append(request.state_old.copy())
            raise MaterialReturnError("return failed", {"residual_inf": .01}, point_id=0)
        if request.time == .875:
            np.testing.assert_array_equal(request.state_old, rejected[0])
        return integrate(request)

    monkeypatch.setattr(law, "update_array_batch", fail_once)
    times = []
    step.solve(accepted=lambda s, _: times.append(s.accepted_time))
    assert times == [.25, .5, .75, .875, 1.]
    assert len(rejected) == 1 and np.min(rejected[0][:, 9]) > 0.
    ref = tension(steps.at(*times))
    ref.solve()
    np.testing.assert_allclose(step.shell.state.x.array, ref.shell.state.x.array, atol=1.e-10, rtol=0.)
    for actual, expected in zip(step.shell.section.layers, ref.shell.section.layers, strict=True):
        a, b = actual.committed_state_vectors(), expected.committed_state_vectors()
        np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(law.plastic_work_density(a[:, 9]),
                                   law.plastic_work_density(b[:, 9]), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize("mode", ["fixed", "exhausted", "invalid", "unrelated"])
def test_rejected_shell_diagnosis_and_retry_limits(monkeypatch, mode):
    from agentfem._trial_failures import MaterialReturnError
    from agentfem.diagnostics import ComputationalFailure

    step = _trial_step(steps.fixed(1) if mode == "fixed" else
                       steps.automatic(initial=1., maximum=1., minimum=.1, max_cutbacks=1, cutback_factor=.5))
    shell = step.shell
    accepted = shell.section.snapshot()
    trials = []

    def fail(request):
        trials.append(request.time_increment)
        if mode == "invalid":
            raise ValueError("corrupt history")
        if mode == "unrelated":
            raise RuntimeError("PETSc error 101: Hill material-point return did not converge")
        raise MaterialReturnError("synthetic return", {"residual_inf": .02}, point_id=10)

    monkeypatch.setattr(shell.section.material, "update_array_batch", fail)
    if mode in ("fixed", "exhausted"):
        with pytest.raises(ComputationalFailure, match="last accepted time=0") as exc:
            step.solve()
        data = exc.value.as_dict()
        from agentfem.cli import _rank_error
        import json
        record = _rank_error(exc.value, rank=0)
        assert record["details"] == data and record["stage"] == "material_update"
        assert record["code"] == data["code"]
        json.dumps(record, allow_nan=False)
        from agentfem.feedback import _support_suggestions
        assert "last accepted time" in _support_suggestions(record)[0]
        assert data["code"] == "AF-SHELL-MATERIAL-RETURN"
        assert data["accepted_increment"] == 0 and data["dt"] == trials[-1]
        assert data["failures"] == [dict(rank=0, cell=0, original_cell_index=0,
                                         point=2, section_point=4, replay={"residual_inf": .02})]
    else:
        with pytest.raises(RuntimeError, match="corrupt history" if mode == "invalid" else "101"):
            step.solve()
    assert trials == ([2., 1.] if mode == "exhausted" else [2.])
    assert shell.accepted_time == 0 and not shell._spatial_states
    np.testing.assert_array_equal(shell.state.x.array, 0.)
    for key, values in accepted.items():
        np.testing.assert_array_equal(shell.section.transaction.trial[key].values, values)
        np.testing.assert_array_equal(shell.section.transaction.committed[key].values, values)


def test_force_bracket_moves_locally_in_both_directions():
    from agentfem.operators._spatial_shell import force_bracket

    for target in (0.03, 0.93):
        poses = []

        def probe(x, poses=poses, target=target):
            poses.append(x)
            return x - target

        a, b = force_bracket(probe, 0.5, (0.0, 1.0), target)
        assert a < target < b
        assert max(abs(np.diff(poses))) <= 0.10000001


def coordinated_step(kind, stroke=.009, bound=.05, target=20., **solver):
    # Three overlapping reference patches with independently known equilibrium.
    model, shell = blank(kind)
    model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
    stages = amplitudes.tabular([0., 1., 2.], [0., 10., target])
    control = interactions.ForceControlledTranslation((0,0,-1), stages, (0.,bound), .006, 1.e-8)
    motion = bm.PrescribedRigidMotionSchedule.translation((0.,0.,-2*stroke), end_time=2.)
    top = bm.rigid_plane(point=(0.,0.,.1), normal=(0.,0.,-1.))
    bot = bm.rigid_plane(point=(0.,0.,-.1), normal=(0.,0.,1.))
    model.add_boundary_model(pair().shell_surface(top, name="holder", side="top", force_control=control))
    model.add_boundary_model(pair().shell_surface(top, name="punch", side="top", motion=motion))
    model.add_boundary_model(pair().shell_surface(bot, name="die", side="bottom"))
    shell.guess_translation(component="z", value=-.003)
    policy = steps.automatic(initial=.5, maximum=.5, minimum=.125, max_cutbacks=2)
    return shell, model.step(kind="nonlinear_static",target=shell, duration=1., incrementation=policy,
                              amplitude=amplitudes.constant(1.),
                              solver_options=solvers.NonlinearSolverOptions(atol=1.e-9, max_it=20, **solver))


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral"])
@pytest.mark.parametrize("stroke", [.009,.015])
def test_force_and_travel_share_one_equilibrium(kind,stroke,tmp_path):
    shell,step = coordinated_step(kind,stroke)
    step.solve()
    cp = tmp_path/"press.json"
    shell.save(cp,path_identity="press")
    resumed, again = coordinated_step(kind,stroke)
    resumed.load(cp,path_identity="press")
    for run in (step,again):
        run.solve()
        z = (stroke+.005)/2
        assert run.tool_travel == pytest.approx(2*(z+.005))
        expected=[-20.,-4000*(stroke-z),4000*z]
        for name, target in zip(["holder","punch","die"],expected):
            assert run.contact_resultant(name).force[2] == pytest.approx(target,abs=1e-7)
    np.testing.assert_allclose(shell.displacement.collapse().x.array,
                               resumed.displacement.collapse().x.array,atol=1e-10)


def test_adaptive_force_bounds_preserve_last_committed_tool_state():
    from agentfem.diagnostics import ComputationalFailure
    shell, step = coordinated_step("quadrilateral",bound=.0121)
    step.solve()
    before = step.contact_samples("holder")
    with pytest.raises(ComputationalFailure):
        step.solve()
    assert shell.accepted_time == 1.
    assert step.tool_travel == pytest.approx(.012)
    for key,value in before.items():
        np.testing.assert_array_equal(step.contact_samples("holder")[key],value)


def test_layer_stretch_guard_is_objective_and_two_sided():
    from agentfem.operators._coupled_shell_tool import check_stretch
    from agentfem.constitutive._surface_quadrature import SectionTrialRejected

    old = np.array([[[1.,.2],[0.,1.2],[0.,0.]]])
    new = old[:,[2,0,1],:]
    check_stretch(old, new)
    check_stretch(old, 1.011*new)
    for scale in (.987,1.013,np.nan):
        with pytest.raises(SectionTrialRejected):
            check_stretch(old, scale*new)


def test_coordinated_stage_outputs_remain_distinct(tmp_path):
    import json
    from agentfem import results

    shell,step = coordinated_step("quadrilateral")
    result = results.SimulationResult("Two stages")
    with results.AcceptedFields.shell_series(result, tmp_path/"out.xdmf", length_unit="mm") as frames:
        for stage in ("first","next"):
            step.solve(accepted=frames.with_tools(step,tmp_path/stage,result=result,prefix=stage+"_"))
    for stage,end in (("first",1), ("next",2)):
        assert result.artifacts[stage+"_tool_definitions"].is_file()
        data = result.artifacts[stage+"_tool_history"].read_text().splitlines()
        assert [json.loads(x)["time"] for x in data] == [end-.5, end]



def test_zero_target_does_not_choose_an_arbitrary_released_pose():
    shell,step = coordinated_step("quadrilateral",target=0.)
    step.solve()
    with pytest.raises(ValueError,match="positive finite target"):
        step.solve()
    # At 1.5 the 5 N holder is still in equilibrium. Only t=2 is invalid.
    assert shell.accepted_time == 1.5
    assert step.contact_resultant("holder").force[2] == pytest.approx(-5.)
    compression = 5. / (2. * 1000.)  # force / (area * normal penalty)
    assert step.tool_travel == pytest.approx((.0135 + compression) / 2 + compression)


def test_joint_solve_rejects_unsupported_linear_options_before_commit():
    shell,step = coordinated_step("quadrilateral", ksp_type="gmres")
    with pytest.raises(ValueError,match="serial direct LU"):
        step.solve()
    assert shell.accepted_increment == 0


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral"])
@pytest.mark.parametrize("side,sign", [("top", 1.), ("bottom", -1.)])
def test_isochoric_offset_virtual_work_and_tangent(kind, side, sign):
    """Stretch a unit chart then rotate it. Differentiate a plane penalty by hand."""
    import ufl
    from dolfinx import fem
    from agentfem.operators._spatial_shell import _Face

    model, shell = blank(kind)
    theta = .41
    c, s = np.cos(theta), np.sin(theta)
    n = sign * np.array([s, 0., c])
    a, b = 1.3, .94
    shell.displacement.interpolate(lambda x: np.vstack(((a*c-1)*x[0], (b-1)*x[1], -a*s*x[0])))
    shell.rotation.interpolate(lambda x: np.vstack((0*x[0], theta+0*x[0], 0*x[0])))
    plane = bm.rigid_plane(point=tuple(.07*n), normal=tuple(-n))
    space = shell.state.function_space
    direction = fem.Function(space)
    direction.sub(0).interpolate(lambda x: np.vstack((c*x[0], 0*x[0], -s*x[0])))
    test = ufl.TestFunction(space)
    for mode in ("isochoric", "fixed_nominal"):
        contact = pair().shell_surface(plane, side=side, name="tool", thickness_mode=mode)
        face = _Face(shell, contact, test)
        row = face.trial(0., face.trial(0., None, initial=True))
        h = .1/(a*b) if mode == "isochoric" else .1
        np.testing.assert_allclose(row["gap"], .07-h, atol=1.e-13)
        np.testing.assert_allclose(row["force"], -2000*(h-.07)*n, atol=1.e-10)
        work = ufl.action(face.work, direction)
        tangent = ufl.derivative(work, shell.state, direction)
        W = fem.assemble_scalar(fem.form(work))
        K = fem.assemble_scalar(fem.form(tangent))
        # W = -d[area * penalty * (h - clearance)^2 / 2]/da.
        dh = -h/a if mode == "isochoric" else 0.
        assert W == pytest.approx(-2000*(h-.07)*dh, abs=1.e-10)
        assert K == pytest.approx(-2000*(dh**2-2*(h-.07)*dh/a), abs=1.e-9)


def test_shell_thickness_policy_restart_and_release(tmp_path):
    def make(mode, bottom_mode=None):
        model, shell = blank("quadrilateral")
        model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
        model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
        for side, sign in (("top", 1.), ("bottom", -1.)):
            plane = bm.rigid_plane(point=(0., 0., sign*.1), normal=(0., 0., -sign))
            motion = bm.PrescribedRigidMotionSchedule.translation((0., 0., -sign*.01), end_time=1.)
            model.add_boundary_model(pair().shell_surface(
                plane, side=side, name=side, motion=motion,
                thickness_mode=mode if sign > 0 else bottom_mode or mode))
        return model, shell

    with pytest.raises(ValueError, match="thickness_mode"):
        make("unknown")
    with pytest.raises(ValueError, match="thickness_mode"):
        stage(*make("isochoric", "fixed_nominal"))
    model, shell = make("isochoric")
    step = stage(model, shell, n=1, duration=1.)
    assert step.contact_preflight()["top"]["thickness_mode"] == "isochoric"
    step.solve()
    assert step.frozen_contact_load("top").summary()["thickness_mode"] == "isochoric"
    cp = tmp_path/"thickness.json"
    shell.save(cp, path_identity="check")
    model, other = make("fixed_nominal")
    other.load(cp, path_identity="check")
    with pytest.raises(ValueError, match="changed"):
        stage(model, other)


def test_interrupted_callback_preserves_checkpoint(monkeypatch, tmp_path):
    """A wrapped interrupt is neither a recoverable trial nor a new generation."""
    model, shell = sandwich("quadrilateral", mu=.25, layers=7)
    first = stage(model, shell, n=1, duration=1.)
    first.solve()
    before = shell.section.snapshot()
    u = shell.state.x.array.copy()
    work = first.contact_work("punch")
    calls = []

    def interrupt(**kw):
        calls.append(kw["time"])
        shell.state.x.array[:] = 1.
        raise KeyboardInterrupt

    def wrapped(work, bcs, options, time, update):
        try:
            update()
        except KeyboardInterrupt as error:
            raise RuntimeError("wrapped callback") from error

    monkeypatch.setattr(shell, "refresh", interrupt)
    for key in ("_snes_increment", "_serial_increment"):
        monkeypatch.setattr(shell, key, wrapped)
    with pytest.raises(KeyboardInterrupt):
        first.solve()
    assert calls == [2.]
    assert shell.accepted_increment == 1 and shell.accepted_time == 1.
    np.testing.assert_array_equal(shell.state.x.array, u)
    assert first.contact_work("punch") == work
    for name, values in shell.section.snapshot().items():
        np.testing.assert_array_equal(values, before[name])
    shell.save(tmp_path/"accepted.json", path_identity="tool-v1")
    _, restored = sandwich("quadrilateral", mu=.25, layers=7)
    restored.load(tmp_path/"accepted.json", path_identity="tool-v1")
    np.testing.assert_array_equal(restored.state.x.array, u)
    assert restored.accepted_increment == 1


def test_mixed_distance_points_use_bounded_search(monkeypatch):
    """A few remote points cannot force an entire sheet onto the scalar heap."""
    from agentfem.boundary_models import _batch_triangle as batch
    from agentfem.boundary_models.search import triangle_surface_bvh

    axes = np.linspace(-2., 2., 81)
    x, y = np.meshgrid(axes, axes, indexing="ij")

    def plane(u, v):
        return np.column_stack((u.ravel(), v.ravel(), (.7*u + .35*v).ravel()))

    tool = bm.triangulated_rigid_surface(vertices=plane(x, y),
        triangles=mesh.triangle_grid_connectivity(x.shape))
    tree = triangle_surface_bvh(tool)
    normal = np.array([-.7, -.35, 1.])
    normal /= np.linalg.norm(normal)
    foot = plane(*np.random.default_rng(5).uniform(-.7, .7, (2, 256)))
    queries = foot + np.where(np.arange(256)[:, None] % 2 == 0, 4., .02)*normal

    def no_scalar(*args, **kwargs):
        pytest.fail("Whole points fit bounded traversal; scalar fallback was not needed.")

    monkeypatch.setattr(type(tree), "_candidate_evidence", no_scalar)
    for prefer_native in (True, False):
        if not prefer_native:
            monkeypatch.setattr(batch, "_paired_kernel", lambda: None)
        search = batch.FeatureSearch(tree)
        result = search.query(queries, leave_rim=True)
        assert search.diagnostics()["scalar_points"] == 0
        assert 0 < search.diagnostics()["peak_batch_pairs"] <= 65536
        np.testing.assert_allclose(result.closest_points, foot, atol=1.e-10, rtol=0.)
        assert result.has_candidate.all() and not result.ambiguous.any()
