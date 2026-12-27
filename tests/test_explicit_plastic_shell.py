# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical controls; no project geometry, implicit trajectory or fitted loads."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dolfinx import fem
from agentfem import amplitudes, boundary_models as bm, constitutive, mesh, models, operators, studies, time
from agentfem.time._spatial_inertia import _compose, _moment
from test_spatial_shell_contact import blank, pair, sandwich


def study():
    return studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")


def press(n=100, mu=.25, k=1000., **options):
    model, shell = sandwich("quadrilateral", study=study(), mu=mu, k=k, layers=7)
    args = dict(dt=2/n, steps=n, density=1000., **options)
    assert models.step_capability(model, target=shell, options=args)["ready"]
    return model.step(target=shell, **args)


def test_spatial_rotation_work_and_rigid_motion():
    # Compose about two different axes, then differentiate a point-force
    # potential in the rotation chart independently of the time integrator.
    angle = np.array([[.7, 0., 0.]])
    theta = _compose(angle, np.array([[0., -.6, .3]]))
    R = Rotation.from_rotvec(theta[0]).as_matrix()
    np.testing.assert_allclose(R, Rotation.from_rotvec([0., -.6, .3]).as_matrix()
                               @ Rotation.from_rotvec(angle[0]).as_matrix(), atol=1e-14)
    arm, force = np.array([.13, -.24, .1]), np.array([.4, 2., -1.])
    def potential(delta):
        return force @ Rotation.from_rotvec(theta[0]+delta).apply(arm)
    q = np.array([(potential(d)-potential(-d))/2.e-6 for d in np.eye(3)*1.e-6])
    np.testing.assert_allclose(_moment(theta, q[None])[0], np.cross(R@arm, force), atol=3e-10)
    m, s = blank("quadrilateral", study=study())
    step = m.step(target=s, density=1000., dt=.001, steps=3, initial_velocity=(.2, .3, -.1))
    W = s.state.function_space
    coords = W.sub(0).sub(0).collapse()[0].tabulate_dof_coordinates()
    s.state.x.array[step.inertia.u] = coords @ (R-np.eye(3)).T
    s.state.x.array[step.inertia.r] = theta
    try:
        s.refresh(time=.001, dt=.001)
        np.testing.assert_allclose(step._evaluate()[0], 0., atol=1e-11)
    finally:
        s.section.rollback()
        s.state.x.array[:] = 0.
    step.solve()
    np.testing.assert_allclose(s.state.x.array[step.inertia.u],
                               np.tile([.0006, .0009, -.0003], (4, 1)), atol=1e-14)
    assert step.summary()["inertia"]["physical_mass"] == pytest.approx(400.)
    assert step.summary()["inertia"]["numerical_inertia_per_axis"] == pytest.approx(4/3)
    assert step.summary()["energy"]["kinetic"] == pytest.approx(28.)
    for layer in s.section.layers:
        assert not layer.committed["equivalent_plastic_strain"].values.any()


def test_double_face_oscillator_and_friction():
    # Areal mass m, two springs k, upper face moving down at speed v.
    # m*z'' + 2*k*z = -k*v*t. No reference to the solver's force history.
    errors = []
    for n in (40, 80):
        step = press(n)
        history = []
        def observe(s, fraction, step=step, history=history):
            row = step.contact_resultant("punch", about=(.5, 1., 0.))
            z = s.state.x.array[step.inertia.u[:, 2]]
            history.append((s.accepted_time, z.mean(), *row.force, *row.moment))
        step.solve(accepted=observe)
        t, z, x, y, f, mx, my, mz = np.array(history).T
        w = np.sqrt(10.)
        expected = -.005*(t - np.sin(w*t)/w)
        errors.append(np.max(abs(z-expected)))
        np.testing.assert_allclose(f, -2000*(z+.01*t), atol=1e-10)
        np.testing.assert_allclose(x, -.15*f, atol=1e-10)
        np.testing.assert_allclose(y, -.20*f, atol=1e-10)
        np.testing.assert_allclose(mx, -(.1+z)*y, atol=1e-10)
        np.testing.assert_allclose(my, (.1+z)*x, atol=1e-10)
        np.testing.assert_allclose(mz, 0., atol=1e-10)
        assert step.contact_resultant("die").force[2] == pytest.approx(-2000*z[-1])
        assert np.min(step.contact_samples("punch")["dissipation"]) > 0.
    assert errors[1] < 4e-6 and errors[0]/errors[1] > 3.9


def test_shell_screen_scaling_and_open_translation():
    ref = press()
    scaled = press(mass_scaling=time.FixedMassScaling(2., 1.))
    assert scaled.stability.selected == pytest.approx(np.sqrt(2)*ref.stability.selected)
    assert scaled.summary()["inertia"]["added_mass_ratio"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="budget"):
        press(mass_scaling=time.FixedMassScaling(2., .5))
    with pytest.raises(ValueError, match="initial screen"):
        press(k=1.e7)
    smooth = press(n=20, mu=None)
    smooth.solve()
    np.testing.assert_allclose(smooth.contact_resultant("punch").force[:2], 0., atol=1e-12)


def test_angular_momentum_and_guarded_chart():
    model, shell = blank("quadrilateral", study=study())
    v = fem.Function(shell.state.function_space)
    v.sub(1).interpolate(lambda x: np.tile([[.3], [.4], [-.8]], (1, x.shape[1])))
    step = model.step(target=shell, density=1000., dt=.0005, steps=8, initial_velocity=v)
    u, r = step.inertia.u, step.inertia.r
    coords = shell.state.function_space.sub(0).sub(0).collapse()[0].tabulate_dof_coordinates()
    def momentum():
        p = step.inertia.mass*step.state.v.x.array
        return (np.cross(coords+shell.state.x.array[u], p[u])+p[r]).sum(axis=0)
    before = momentum()
    step.solve()
    np.testing.assert_allclose(momentum(), before, atol=1e-11)
    with pytest.raises(ValueError, match="chart"):
        _compose(np.array([[3.1, 0., 0.]]), np.array([[.1, 0., 0.]]))


def test_reverse_slide_liftoff_and_recontact():
    m, s = blank("quadrilateral", study=study())
    m.fix(s.displacement, on=mesh.everywhere(), components=("x", "z"))
    m.fix(s.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
    tool = bm.rigid_plane(point=(0., 0., .1), normal=(0., 0., -1.))
    x = amplitudes.tabular(range(6), [0., .1, -.1, -.1, .8, .8])
    z = amplitudes.tabular(range(6), [0., -.01, -.01, .01, .01, -.01])
    m.add_boundary_model(pair(.25).shell_surface(tool, name="punch", side="top",
                                                translation=(x, amplitudes.constant(0.), z)))
    step = m.step(target=s, density=1000., dt=.1, steps=50)
    dissipation = []
    for i, force in enumerate(((5., 0., -20.), (-5., 0., -20.), (0.,)*3, (0.,)*3, (0., 0., -20.)), 1):
        step.solve(until=10*i)
        np.testing.assert_allclose(step.contact_resultant("punch").force, force, atol=1e-10)
        row = step.contact_samples("punch")
        dissipation.append(row["dissipation"])
        if i >= 3:
            np.testing.assert_allclose(row["elastic_slip"], 0., atol=1e-12)
    assert np.min(np.diff(dissipation, axis=0)) >= 0.


def test_exact_motion_window_across_seam_and_after_rebuild():
    from agentfem.boundary_models._batch_triangle import FeatureSearch
    from agentfem.boundary_models.shell_surface import ToolProjector
    from agentfem.boundary_models._surface_response import face_response

    model, _ = sandwich("quadrilateral", mu=.25, study=study())
    tool = model.boundary_models[1]
    full = ToolProjector(tool)
    cached = ToolProjector(tool, motion_window=True)
    # Cross the diagonal, then leave the certified radius and change direction.
    x = np.array([[.49, .5, .11], [.2, .3, .15], [.2, .4, .08]])
    last = None
    for shift in (0., .015, .8, .799):
        p = np.array([0., shift, 0.])
        state, K = face_response(full, x, p, last)
        test, empty = face_response(cached, x, p, last, tangent=False)
        assert empty is None and K is not None
        for key in state:
            np.testing.assert_array_equal(test[key], state[key])
        if shift == .015:
            assert test["facets"][0] != last["facets"][0]
        last = state
    many = np.tile(x, (12000, 1))
    batch = FeatureSearch(full.tree, motion_window=True)
    a = batch.query(many)
    b = batch.query(many + [.02, 0., 0.])
    assert max(a.visited_node_counts) > 0 and max(b.visited_node_counts) == 0
    exact = full.search.query(x + [.02, 0., 0.])
    np.testing.assert_array_equal(b.entity_ids, np.tile(exact.entity_ids, 12000))
    np.testing.assert_array_equal(b.closest_points, np.tile(exact.closest_points, (12000, 1)))


def test_vertex_cannot_hide_closer_projection_on_an_incident_edge():
    from agentfem.boundary_models.shell_surface import ToolProjector
    geometry = bm.triangulated_rigid_surface(
        vertices=[(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (-1., 0., 0.)],
        triangles=[(0, 2, 3), (0, 1, 2)])
    tool = pair().shell_surface(geometry, name="die", side="bottom", rim="leave")
    x = np.array([[1.e-8, -1., 3.]])
    for cached in (True, False):
        projector = ToolProjector(tool, motion_window=cached)
        for dx in (0., 1.e-9):
            hit = projector.search.query(x + [dx, 0., 0.])
            assert not hit.ambiguous.any()
            np.testing.assert_allclose(hit.closest_points, [[1.e-8+dx, 0., 0.]], atol=1.e-15)


def test_remote_edge_roundoff_does_not_hide_real_ambiguity():
    from agentfem.boundary_models.shell_surface import ToolProjector, AmbiguousProjection
    def project(z, y, h):
        geometry = bm.triangulated_rigid_surface(
            vertices=[(-1., 0., 0.), (1., 0., 0.), (0., -1., z), (0., 1., h)],
            triangles=[(1, 0, 2), (0, 1, 3)])
        tool = pair().shell_surface(geometry, name="die", side="bottom", rim="leave")
        return ToolProjector(tool, motion_window=True).evaluate(np.array([[0., y, 3.]]))[0]
    # Both distances round to 3; the interior point is strictly nearer.
    p = project(-.1, 1.e-8, 0.)
    np.testing.assert_allclose(p.closest_points, [[0., 1.e-8, 0.]], atol=1e-15)
    with pytest.raises(AmbiguousProjection):
        project(.1, 0., .1)


def test_contact_failure_recovery_and_restart(tmp_path, monkeypatch):
    ref, first = press(n=20), press(n=20)
    ref.solve()
    first.solve(until=10)
    before = first.contact_samples("punch")
    journal = first.summary()
    with monkeypatch.context() as mp:
        def fail(**kwargs):
            raise RuntimeError("after friction")
        mp.setattr(first.shell, "refresh", fail)
        with pytest.raises(RuntimeError, match="after friction"):
            first.solve()
    assert first.summary() == journal
    for k, v in first.contact_samples("punch").items():
        np.testing.assert_array_equal(v, before[k])
    path = tmp_path/"stage.json"
    first.save(path, path_identity="press")
    resumed = press(n=20)
    resumed.load(path, path_identity="press")
    accepted = []
    resumed.solve(accepted=lambda s, _: accepted.append(s.accepted_increment))
    assert accepted == list(range(11, 21))
    assert resumed.summary() == ref.summary()
    for k in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(resumed.state, k).x.array, getattr(ref.state, k).x.array)
    for k, v in ref.shell.section.snapshot().items():
        np.testing.assert_array_equal(resumed.shell.section.snapshot()[k], v)
    for k, v in ref.contact_samples("punch").items():
        np.testing.assert_array_equal(resumed.contact_samples("punch")[k], v)
    different = press(n=40)
    with pytest.raises(ValueError, match="Incompatible"):
        different.load(path, path_identity="press")
    assert different.shell.accepted_increment == 0
    assert not different.shell.state.x.array.any()


def test_tool_history_tracks_dynamic_work(tmp_path):
    import json
    from agentfem import results

    step = press(n=40)
    output, tools = tmp_path/"sheet.xdmf", tmp_path/"tools"
    result = results.SimulationResult("dynamic press")
    with results.AcceptedFields.shell_series(result, output, length_unit="mm") as frames:
        record = frames.with_tools(step, tools, result=result)
        record(step.shell)
        step.solve(until=3, accepted=record)
    rows = [json.loads(line) for line in (tools/"history.jsonl").read_text().splitlines()]
    assert [r["increment"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["energy"]["kinetic"] == 0.
    assert rows[-1]["energy"] == step.energy
    assert step.energy["external_work"] > 0.
    assert rows[-1]["tools"]["punch"]["friction_dissipation"] > 0.


def strip(n, thickness, strength):
    from mpi4py import MPI
    d = mesh.mapped_grid(axes=(np.linspace(0., 1., n+1), [0., .1]),
                         cell_type="quadrilateral", comm=MPI.COMM_SELF,
                         mapping=lambda p: np.vstack((p, 0*p[0])))
    model = models.create(study=study(), mesh=d)
    model.material(constitutive.Hill48Plasticity(
        young=1000., poisson=0., plastic_strain=(0., 1.), yield_stress=(strength, strength+200.),
        ratios=(1.,)*6))
    shell = operators.plastic_shell(model, thickness=thickness, layers=5)
    left = mesh.where(lambda x: np.isclose(x[0], 0.), name="clamp")
    model.fix(shell.displacement, on=left, components=("x", "z"))
    model.fix(shell.rotation, on=left, components=("y",))
    model.fix(shell.displacement, on=mesh.everywhere(), components=("y",))
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "z"))
    return model, shell


def test_bending_frequency_and_modal_kick():
    from scipy.linalg import eigh
    # Euler-Bernoulli, L=1, E=rho=1000, nu=0. Thin enough for a beam limit.
    h = .05
    expected = 1.875104068711961**2*h/np.sqrt(12.)
    errors = []
    for n in (4, 8, 16):
        model, shell = strip(n, h, 20.)
        shell.refresh(time=.001, dt=.001)
        K = fem.assemble_matrix(fem.form(shell.jacobian)).to_scipy().toarray()
        shell.section.rollback()
        # Unit impulse applied via an initial velocity in the lowest mode.
        v = fem.Function(shell.state.function_space)
        from agentfem.time._shell_dynamics import _shell_inertia
        mass = _shell_inertia(shell, 1000.)[0]
        from agentfem import constraints
        free = np.ones(len(mass), dtype=bool)
        for a in constraints.constraint_assets(model.constraints):
            free[a.bc.dof_indices()[0]] = False
        values, modes = eigh(K[free][:, free], np.diag(mass[free]))
        omega = np.sqrt(values[0])
        errors.append(abs(omega/expected-1.))
        v.x.array[free] = modes[:, 0]*1.e-6
        step = model.step(target=shell, density=1000., dt=.01, steps=6, initial_velocity=v)
        step.solve()
        np.testing.assert_allclose(shell.state.x.array, v.x.array*np.sin(.06*omega)/omega,
                                   atol=1e-13)
    assert errors[0] > errors[1] > errors[2] and errors[-1] < .02, errors


def test_motion_window_matches_fresh_search_on_uneven_tool():
    from agentfem.boundary_models.shell_surface import ToolProjector

    rng = np.random.default_rng(421)
    indices = np.arange(12*12).reshape(12, 12)
    a, b, c, d = (block.ravel() for block in (
        indices[:-1, :-1], indices[:-1, 1:], indices[1:, 1:], indices[1:, :-1]))
    vertices = np.column_stack((indices.ravel() % 12, indices.ravel() // 12,
                                rng.uniform(-.25, .25, indices.size)))
    geom = bm.triangulated_rigid_surface(
        vertices=vertices, triangles=np.vstack((np.c_[a, b, c], np.c_[a, c, d])))
    tool = pair().shell_surface(geom, name="surface", side="bottom", rim="leave")
    live = ToolProjector(tool, motion_window=True).search
    exact = ToolProjector(tool).search
    points = rng.uniform([-1., -1., -.4], [12., 12., 4.], (512, 3))
    points[::3, 2] += 100.
    for step in (0., .04, .096, .4):
        shifted = points + rng.uniform(-.54, .54, points.shape) * step
        result, expected = live.query(shifted), exact.query(shifted)
        for key in ("closest_points", "entity_ids", "ambiguous"):
            np.testing.assert_array_equal(getattr(result, key), getattr(expected, key))


def test_installed_press_project_publishes_continuous_and_resumed_histories(tmp_path):
    import json
    import shutil
    from pathlib import Path
    from agentfem import cli
    from agentfem._project_records import load_record

    source = Path(__file__).resolve().parents[1] / "examples/explicit_shell_press"
    for filename in ("case.py", "agentfem.toml"):
        shutil.copyfile(source/filename, tmp_path/filename)

    def run(name, *args):
        before = set(tmp_path.rglob("execution.json"))
        command = ["run", "--project", str(tmp_path), "--name", name, "--json"]
        assert cli.main(command + (["--", *args] if args else [])) == 0
        path, = set(tmp_path.rglob("execution.json")) - before
        record, _ = load_record(path.parent, require_result=True)
        assert json.loads(path.read_text())["status"] == "completed"
        tool_path = path.parent / record["artifacts"]["tool_history"]
        rows = [json.loads(line) for line in tool_path.read_text().splitlines()]
        histories = {row["name"]: row for row in record["history_records"]}
        assert set(histories) == {"punch_Fz", "die_Fz"}
        assert all(h["unit"] == "N" and h["abscissa_unit"] == "s" for h in histories.values())
        assert {f"equivalent_plastic_strain_SP{i}" for i in range(1, 6)} <= set(record["fields"])
        return path.parent, record["artifacts"], rows, histories

    _, _, full, forces = run("continuous")
    directory, artifacts, a, first = run("press", "--until", "200")
    _, _, b, second = run("release", "--resume", str(directory/artifacts["press_checkpoint"]))
    assert [row["increment"] for row in full] == list(range(0, 401, 20))
    assert full == a + b[1:] and a[-1] == b[0]
    assert full[10]["tools"]["punch"]["translation"][2] == pytest.approx(-.09)
    assert full[-1]["tools"]["punch"]["translation"][2] == 0.
    for key, series in forces.items():
        assert len(series["values"]) == 400
        for field in ("abscissa", "values"):
            assert series[field] == first[key][field] + second[key][field]
