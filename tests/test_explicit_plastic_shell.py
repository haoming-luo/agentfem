# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical controls; no project geometry, implicit trajectory or fitted loads."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dolfinx import fem
from agentfem import amplitudes, boundary_models as bm, constitutive, mesh, models, operators, studies, time
from agentfem.step_providers import StepCapabilityError
from agentfem.time._spatial_inertia import _compose, _moment
from test_spatial_shell_contact import blank, pair, sandwich


def study():
    return studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")


def press(n=100, mu=.25, k=1000., **options):
    model, shell = sandwich("quadrilateral", study=study(), mu=mu, k=k, layers=7)
    args = dict(dt=2/n, steps=n, density=1000., **options)
    assert models.step_capability(model, target=shell, options=args)["ready"]
    return model.step(target=shell, **args)


def test_explicit_shell_reports_empty_support_before_assembly():
    model, shell = blank("quadrilateral", study=study())
    model.fix(shell.displacement, on=mesh.where(lambda x: x[0] > 10.), name="absent")
    args = dict(dt=.001, density=1000., steps=3)
    info = models.step_capability(model, target=shell, options=args)
    assert not info["ready"] and "absent" in str(info["rejection_reasons"])
    with pytest.raises(StepCapabilityError, match="absent.*no DOFs"):
        model.step(target=shell, **args)
    assert not model.steps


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


def _squeeze(mode="isochoric", *, bottom=None, k=1000., **options):
    model, shell = blank("quadrilateral", study=study())
    for name, sign in (("top", 1.), ("bottom", -1.)):
        plane = bm.rigid_plane(point=(0., 0., sign*.1), normal=(0., 0., -sign))
        model.add_boundary_model(pair(k=k).shell_surface(
            plane, side=name, name=name, thickness_mode=mode if sign > 0 else bottom or mode))
    velocity = fem.Function(shell.state.function_space)
    velocity.sub(0).interpolate(lambda x: np.vstack((-.2*x[0], 0*x[0], 0*x[0])))
    return model.step(target=shell, density=1000., initial_velocity=velocity,
                      dt=.001, steps=4, **options)


def test_isochoric_faces_apply_area_work_and_restart(tmp_path):
    step = _squeeze()
    step.solve(until=1)
    # Initial acceleration vanishes. x stretches by a; t/2 = h = .1/a.
    # Two equal and opposite normal forces do no net vertical work, but
    # their virtual work for an increment da is -d[2 A k (h-.1)^2 / 2]/da.
    a = 1. - .2*step.dt
    h = .1/a
    load = 2.*1000.*(h-.1)
    for side, sign in (("top", -1.), ("bottom", 1.)):
        np.testing.assert_allclose(step.contact_resultant(side).force,
                                   [0., 0., sign*load], atol=1.e-12)
    direction = fem.Function(step.shell.state.function_space)
    direction.sub(0).interpolate(lambda x: np.vstack((x[0], 0*x[0], 0*x[0])))
    work = step._forces[1] @ direction.x.array
    assert work == pytest.approx(2.*load*h/a, abs=1.e-12)
    path = tmp_path / "area.json"
    step.save(path, path_identity="area")
    restored = _squeeze()
    restored.load(path, path_identity="area")
    for run in (step, restored):
        run.solve()
    np.testing.assert_array_equal(restored.state.u.x.array, step.state.u.x.array)
    assert restored.energy == step.energy
    fixed = _squeeze("fixed_nominal")
    fixed.solve(until=1)
    np.testing.assert_allclose(fixed._forces[1], 0., atol=1.e-12)
    with pytest.raises(ValueError, match="Incompatible explicit shell history"):
        _squeeze("fixed_nominal").load(path, path_identity="area")
    with pytest.raises(NotImplementedError, match="thickness_mode"):
        _squeeze(bottom="fixed_nominal")


def test_isochoric_spring_bound_tracks_the_accepted_area():
    step = _squeeze()
    first = step.stability.contributions[1]
    assert first.method == "isochoric_face_frozen_gram_all_points"
    assert _squeeze(k=2000.).stability.contributions[1].spectral_radius_upper_bound == (
        pytest.approx(2*first.spectral_radius_upper_bound))
    scaled = _squeeze(mass_scaling=time.FixedMassScaling(2., 1.))
    assert scaled.stability.selected == pytest.approx(np.sqrt(2)*step.stability.selected)
    step.solve(until=1)
    current = step.recheck_stability().contributions[1]
    assert current.spectral_radius_upper_bound > first.spectral_radius_upper_bound


def _edge_band(degree, *, width=.1, side="top"):
    model, shell = blank("quadrilateral", study=study())
    sign = 1. if side == "top" else -1.
    normal = np.array([-.1, 0., -sign*np.sqrt(.99)])
    tool = bm.rigid_plane(point=(1., 0., sign*.1), normal=tuple(normal))
    motion = bm.PrescribedRigidMotionSchedule.translation(tuple(.1*width*normal), end_time=.001)
    model.add_boundary_model(pair().shell_surface(
        tool, side=side, name="tip", motion=motion, quadrature_degree=degree))
    return model.step(target=shell, density=1000., dt=.001, steps=2)


@pytest.mark.parametrize("side,sign", [("top", 1.), ("bottom", -1.)])
def test_narrow_contact_band_force_and_first_moment(side, sign):
    # The level initial blank has zero acceleration. At t=dt the tool
    # penetrates a strip of width b. p = k * .1 * (x - 1 + b)_+.
    b = .1
    load = 2.*1000.*.1*b**2/2
    expected = load*np.array([-.1, 0., -sign*np.sqrt(.99)])
    arm = np.array([1.-b/3., 0., 0.])
    for degree in (4, 16):
        step = _edge_band(degree, width=b, side=side)
        layers = step.shell.section.layers
        count = layers[0].committed["equivalent_plastic_strain"].values.size
        step.solve(until=1)
        samples = step.contact_samples("tip")
        assert len(samples["pressure"]) == (degree//2+1)**2
        assert samples["weight"].sum() == pytest.approx(2.)
        assert count == 4
        reaction = step.contact_resultant("tip", about=(0., 1., sign*.1))
        if degree == 4:
            # Negative control: even exact projection misses a patch
            # narrower than the distance to the outermost Gauss point.
            np.testing.assert_array_equal(reaction.force, 0.)
        else:
            np.testing.assert_allclose(reaction.force, expected, rtol=.01, atol=1.e-12)
            np.testing.assert_allclose(reaction.moment, np.cross(arm, expected),
                                       rtol=.01, atol=1.e-12)
            applied = step._forces[1][step.inertia.u].sum(axis=0)
            np.testing.assert_allclose(applied, reaction.force, rtol=1.e-12, atol=1.e-12)


def test_refined_contact_restart_binds_sample_rule(tmp_path):
    step = _edge_band(8)
    step.solve(until=1)
    path = tmp_path / "band.json"
    step.save(path, path_identity="edge")
    restored = _edge_band(8)
    restored.load(path, path_identity="edge")
    for run in (step, restored):
        run.solve()
    np.testing.assert_array_equal(step.state.u.x.array, restored.state.u.x.array)
    np.testing.assert_array_equal(step.contact_samples("tip")["pressure"],
                                  restored.contact_samples("tip")["pressure"])
    with pytest.raises(ValueError, match="Incompatible explicit shell history"):
        _edge_band(4).load(path, path_identity="edge")
    for degree in (True, 3, 4.5, 33):
        with pytest.raises(ValueError, match="quadrature_degree"):
            _edge_band(degree)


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
    counts = batch.diagnostics()
    assert counts["queries"] == 2 and counts["points"] == 2 * len(many)
    assert counts["cached_queries"] == counts["window_builds"] == 1
    assert counts["scalar_points"] == 0
    assert 0 < counts["peak_batch_pairs"] <= 65536 and counts["elapsed_s"] > 0.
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
    for y in (1.e-8, 7.e-12):
        p = project(-.1, y, 0.)
        np.testing.assert_allclose(p.closest_points, [[0., y, 0.]], atol=1e-15)
    with pytest.raises(AmbiguousProjection):
        project(.1, 0., .1)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_contact_failure_recovery_and_restart(tmp_path, monkeypatch, failure):
    ref, first = press(n=20), press(n=20)
    ref.solve()
    first.solve(until=10)
    before = first.contact_samples("punch")
    journal = first.summary()
    with monkeypatch.context() as mp:
        def fail(**kwargs):
            raise failure("after friction")
        mp.setattr(first.shell, "refresh", fail)
        with pytest.raises(failure, match="after friction"):
            first.solve()
    np.testing.assert_array_equal(first.shell.state.x.array, first.state.u.x.array)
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


def test_partial_commit_cannot_overwrite_checkpoint(tmp_path, monkeypatch):
    step = press(n=20)
    step.solve(until=10)
    path = tmp_path/"press.json"
    step.save(path, path_identity="press")
    record = path.read_bytes()

    def stop():
        raise KeyboardInterrupt

    monkeypatch.setattr(step.shell.section, "commit", stop)
    with pytest.raises(KeyboardInterrupt):
        step.solve()
    with pytest.raises(ValueError, match="accepted"):
        step.save(path, path_identity="press")
    assert path.read_bytes() == record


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
    punch = rows[-1]["tools"]["punch"]
    assert punch["friction_dissipation"] > 0.
    face, data = step._faces._accepted("punch")
    active = data["pressure"] > 0
    assert punch["active_points"] == active.sum() > 0
    assert punch["normal_elastic_energy"] == pytest.approx(
        -.5 * face.weights @ (data["gap"] * data["pressure"]))
    shear2 = np.sum(data["friction"]**2, axis=1)
    assert punch["tangential_elastic_energy"] == pytest.approx(
        .5 * face.weights @ shear2 / face.pair.friction.tangential_penalty)
    assert punch["tangential_elastic_energy"] > 0.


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


def test_motion_window_matches_fresh_search_on_uneven_tool(monkeypatch):
    from agentfem.boundary_models import _batch_triangle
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
        result = live.query(shifted)
        with monkeypatch.context() as m:
            m.setattr(_batch_triangle, "_paired_kernel", lambda: None)
            expected = exact.query(shifted)
        for key in ("closest_points", "entity_ids", "ambiguous", "local_coordinates", "normals"):
            np.testing.assert_array_equal(getattr(result, key), getattr(expected, key))


def test_native_triangle_input_bounds():
    from agentfem.boundary_models._batch_triangle import _paired_kernel

    kernel = _paired_kernel()
    if not kernel:
        pytest.skip("Native point-triangle arithmetic unavailable.")
    project, order = kernel
    x, tri = np.zeros((1, 3)), np.eye(3)[None]
    index = np.array([0], dtype=np.int64)
    for row, facet in ((index-1, index), (index, index+1)):
        with pytest.raises(IndexError):
            project(x, tri, row, facet, order)
    with pytest.raises(ValueError):
        project(x, tri, index, index.astype(np.float32), order)
    with pytest.raises(ValueError):
        project(x, tri, index, index[:0], order)


def test_explicit_worker_budget():
    stage = press(n=20)
    assert stage.summary()["last_step_sections"] is None
    for workers in (False, 0, 17, 1.5):
        with pytest.raises(ValueError, match="workers"):
            stage.solve(workers=workers)
    assert stage.shell.accepted_increment == 0
    stage.solve(workers=2)
    ref = press(n=20)
    ref.solve()
    assert stage.summary() == ref.summary()
    counts = stage.summary()["last_step_sections"]
    assert counts["standard"] + counts["fused"] == stage.shell.section.reference_field.point_count


def test_screen_keeps_adjacent_time_steps_distinguishable():
    model, sheet = sandwich("quadrilateral", study=study(), mu=.25, k=1000., layers=7)
    limit = press(n=20).stability.selected
    above = float(np.nextafter(limit, np.inf))
    with pytest.raises(ValueError, match="initial screen") as error:
        model.step(target=sheet, density=1000., dt=above, steps=20)
    assert str(above) in str(error.value) and str(limit) in str(error.value)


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

    whole, _, full, forces = run("continuous")
    directory, artifacts, a, first = run("press", "--until", "200")
    restored, _, b, second = run("release", "--resume", str(directory/artifacts["press_checkpoint"]))
    assert [row["increment"] for row in full] == list(range(0, 401, 20))
    assert full == a + b[1:] and a[-1] == b[0]
    assert full[10]["tools"]["punch"]["translation"][2] == pytest.approx(-.09)
    assert full[-1]["tools"]["punch"]["translation"][2] == 0.
    for key, series in forces.items():
        assert len(series["values"]) == 400
        for field in ("abscissa", "values"):
            assert series[field] == first[key][field] + second[key][field]

    # Moving an output must not re-run the case or apply U a second time.
    from importlib.util import find_spec
    if find_spec("pyvista") is not None:
        from agentfem import results
        moved = tmp_path/"moved results"
        whole.rename(moved)
        scene = results.read_shell_scene(moved, frame=10)
        raw = results.read_visualization_frame(moved/"sheet.xdmf", frame=10)
        np.testing.assert_array_equal(scene["sheet"].points, raw.points + raw["U"])
        assert scene["force_on"] == "shell" and scene["history"] == full[10]
        np.testing.assert_allclose(scene["surfaces"]["punch"]["center"], [.805, .19, .72])
        np.testing.assert_allclose(scene["surfaces"]["die"]["center"], [.47, .31, -.61])
        entry = results.read_shell_scene(restored/"result.json", frame=0)
        assert scene["history"] == entry["history"]
        np.testing.assert_array_equal(scene["sheet"].points, entry["sheet"].points)
        with pytest.raises(ValueError, match="tool_definitions"):
            results.read_shell_scene(moved, prefix="unknown_")
        with (moved/"tools/history.jsonl").open("a") as stream:
            stream.write("\n")
        with pytest.raises(ValueError, match="verified manifest"):
            results.read_shell_scene(moved)


def test_auto_duration_shares_fixed_clock_and_state():
    def model():
        return sandwich("quadrilateral", study=study(), mu=.25, k=1000., layers=7)

    m, sheet = model()
    options = dict(dt="auto", duration=2., density=1000.)
    assert models.step_capability(m, target=sheet, options=options)["ready"]
    for invalid in (dict(duration=-1.), dict(steps=1), dict(dt=.1), dict(dt=False)):
        assert not models.step_capability(m, target=sheet, options={**options, **invalid})["ready"]
    timed = m.step(target=sheet, **options)
    assert timed.dt <= timed.stability.selected
    assert timed.steps == 1 or 2./(timed.steps-1) > timed.stability.selected
    ref = press(n=timed.steps)
    timed.solve()
    ref.solve()
    assert sheet.accepted_time == pytest.approx(2.)
    assert timed.summary() == ref.summary()
    for name, values in ref.shell.section.snapshot().items():
        np.testing.assert_array_equal(sheet.section.snapshot()[name], values)


def test_mass_target_budget_and_spectral_bound(tmp_path):
    from scipy.linalg import eigvalsh

    def build(target, budget):
        m, sheet = sandwich("quadrilateral", study=study(), mu=.25, k=1000., layers=7)
        policy = time.InitialMassScaling.from_tangent(target_increment=target, maximum_added_mass_ratio=budget)
        return m.step(target=sheet, dt="auto", duration=2., density=1000., mass_scaling=policy)

    limit = press().stability.selected
    small = build(.5*limit, 0.)
    assert small.summary()["inertia"]["added_mass_ratio"] == 0.
    assert small.dt <= .5*limit
    with pytest.raises(ValueError, match="BUDGET"):
        build(1.5*limit, 0.)
    larger = build(1.5*limit, 10.)
    inertia = larger.inertia
    report = larger.summary()["inertia"]
    assert report["plan"]["scaled_nodes"] > 0
    assert 0. < report["added_mass_ratio"] <= 10.
    np.testing.assert_allclose(inertia.mass[inertia.r], inertia.mass[inertia.u]*(.2**2/12))
    shell = larger.shell
    shell.refresh(time=.1, dt=.1)
    try:
        matrix = fem.assemble_matrix(fem.form(shell.jacobian)).to_scipy().toarray()
        free = inertia.free
        spectrum = eigvalsh(matrix[free][:,free], np.diag(inertia.mass[free]))
        assert spectrum[-1] <= larger.stability.spectral_radius_upper_bound
    finally:
        shell.section.rollback()
    larger.solve(until=1)
    larger.save(tmp_path/"scaled.json", path_identity="scale")
    with pytest.raises(ValueError, match="Incompatible"):
        build(.5*limit, 0.).load(tmp_path/"scaled.json", path_identity="scale")


def test_frozen_contact_review_and_nonsymmetric_bound(tmp_path):
    from scipy.sparse import csr_matrix
    from agentfem.time.stability import _singular_tangent_bound, _frozen_tangent_screen
    raw = np.array([[4., 7., 3.], [1., 6., 3.], [0., 2., 3.]])
    active = np.array([True, True, False])
    m = np.array([1., 4., 9.])
    ref = raw[:2, :2]/np.sqrt(np.outer(m[:2], m[:2]))
    bound = _singular_tangent_bound(csr_matrix(raw), m, active)
    assert np.linalg.norm(ref, 2) <= bound <= np.linalg.norm(ref, np.inf)
    with pytest.raises(ValueError, match="symmetric"):
        _frozen_tangent_screen(csr_matrix(raw), m, active)
    step = press(n=40)
    assert step.recheck_stability() is step.stability
    step.solve(until=3)
    path = tmp_path / "sliding.json"
    step.save(path, path_identity="sliding")
    before = step.summary()
    limit = step.recheck_stability()
    assert step.summary() == before
    assert limit.selected > step.dt
    assert "contact:punch" in [c.name for c in limit.contributions]
    fresh = press(n=40)
    fresh.load(path, path_identity="sliding")
    assert fresh.recheck_stability().summary() == limit.summary()
    fresh.solve()
    step.solve()
    np.testing.assert_array_equal(step.shell.state.x.array, fresh.shell.state.x.array)
    fresh.shell.state.x.array[0] += 1.
    with pytest.raises(ValueError, match="accepted"):
        fresh.recheck_stability()


def test_explicit_refinement_at_restart_keeps_history_and_loading_clock(tmp_path):
    first = press()
    path = tmp_path/"step.json"
    with pytest.raises(ValueError, match="interior"):
        first.halve_time_step()
    first.solve(until=20)
    u = first.shell.state.x.array.copy()
    v = first.state.v.x.array.copy()
    first.halve_time_step()
    assert (first.steps, first.dt) == (180, .01)
    np.testing.assert_array_equal(first.shell.state.x.array, u)
    np.testing.assert_array_equal(first.state.v.x.array, v)
    with pytest.raises(ValueError, match="interior"):
        first.halve_time_step()

    fractions = []
    def collect(sheet, fraction):
        with pytest.raises(ValueError, match="between solves"):
            first.halve_time_step()
        assert sheet.accepted_time == pytest.approx(2*fraction)
        fractions.append(fraction)
    first.solve(until=60, accepted=collect)
    assert fractions[-1] == .4
    first.halve_time_step()
    first.solve(until=65)
    first.save(path, path_identity="refine")
    second = press()
    second.load(path, path_identity="refine")
    assert (second.steps, second.dt) == (300, .005)
    assert second.summary()["halved_after"] == [20,60]
    first.solve()
    second.solve()
    assert second.shell.accepted_time == 2.
    np.testing.assert_array_equal(first.shell.state.x.array, second.shell.state.x.array)
    np.testing.assert_array_equal(first.state.v.x.array, second.state.v.x.array)
    assert first.energy == second.energy
    with pytest.raises(ValueError, match="interior"):
        second.halve_time_step()
    with pytest.raises(ValueError, match="Incompatible"):
        press(n=200).load(path,path_identity="refine")


def test_refinement_rejects_inconsistent_ticks_before_accepting_a_state(tmp_path):
    import json
    step = press(n=20)
    step.solve(until=6)
    step.halve_time_step()
    step.solve(until=11)
    path = tmp_path/"history.json"
    step.save(path, path_identity="clock")
    saved = json.loads(path.read_text())
    fresh = press(n=20)
    for wrong in ([5], [0], [6, 6], [12], [True], [], [6.]):
        saved["motion"]["halved_after"] = wrong
        path.write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="accepted interior|Incompatible"):
            fresh.load(path, path_identity="clock")
        assert fresh.shell.accepted_increment == 0
        assert not fresh.shell.state.x.array.any()
        assert fresh.steps == 20
    saved["motion"]["halved_after"] = [6]
    path.write_text(json.dumps(saved))
    fresh.load(path, path_identity="clock")
    assert fresh.steps == 34 and fresh.shell.accepted_increment == 11


def test_initial_rates_match_uniform_translation_on_explicit_mitc4():
    model, shell = blank("quadrilateral", study=study(), layers=7)
    def rates(x):
        return (.2, .3, -.1), np.zeros_like(x)
    step = model.step(target=shell, density=1000., dt=.001, steps=3, initial_velocity=rates)
    step.solve()
    np.testing.assert_allclose(shell.state.x.array[step.inertia.u],
                               np.tile([.0006, .0009, -.0003], (4, 1)), atol=1.e-14)
