import numpy as np
import pytest

from tools.audit_draw_bend_free_section import free_from_plastic, natural_section
from tools.audit_draw_bend_quadrature import quadrature, step
from tools.measure_draw_bend_wall import benchmark_gate, measure_wall
from tools.measure_unloaded_flange import measure


def test_station_wrench_is_self_contained_and_checks_legacy_log(tmp_path):
    import json
    from tools.compare_draw_bend_stations import read_station

    root = tmp_path / "states"
    station = root / "stroke-2"
    station.mkdir(parents=True)
    wrench = np.arange(9.).reshape(3, 3)
    tools = dict(time=2., last_down=[0., 2., 0.], last_load=wrench[:, 1], work=[0.]*3)
    section = {f"layer_{i}_{key}": [0.] for i in range(5)
               for key in ("equivalent_plastic_strain", "plastic_deformation_gradient")}
    np.savez(station / "section.npz", cell_keys=[1], **section)
    (station / "shell.json").write_text(json.dumps(dict(time=2., path_identity="a",
                                                        section=dict(path="section.npz"))))
    log = tmp_path / "solve.log"
    log.write_text(f"punch 2 mm die/punch/holder [Fx,Fz,My] {wrench.tolist()} support\n")
    np.savez(station / "tools.npz", **tools)
    with pytest.raises(ValueError, match="supply its solve log"):
        read_station(root, 2.)
    np.testing.assert_array_equal(read_station(root, 2., log)[2], wrench)
    np.savez(station / "tools.npz", **tools, tool_wrench_x_z_my=wrench)
    np.testing.assert_array_equal(read_station(root, 2.)[2], wrench)
    log.write_text(f"punch 2 mm [Fx,Fz,My] {(wrench + 1.).tolist()} support\n")
    with pytest.raises(AssertionError):
        read_station(root, 2., log)


def test_portable_draw_bend_table_and_stop_guards(tmp_path):
    from pathlib import Path
    from agentfem.benchmarks.numisheet93 import _hardening_input
    from agentfem.benchmarks.numisheet93 import run_draw_bend

    table = Path(__file__).resolve().parents[1]/"examples/numisheet93_draw_bend/steel.csv"
    _, strain, stress = _hardening_input(table)
    np.testing.assert_allclose(strain,np.arange(51)/100)
    np.testing.assert_allclose(stress[[0,1,-1]],[167.,194.1,474.29])
    edited = tmp_path/"steel.csv"
    edited.write_bytes(table.read_bytes().replace(b"167.00",b"267.00"))
    with pytest.raises(ValueError,match="frozen"):
        _hardening_input(edited)
    with pytest.raises(ValueError,match="0.125"):
        run_draw_bend(table,tmp_path/"out",until_mm=.13)
    assert not (tmp_path/"out").exists()


def test_full_stroke_defaults_to_reference_pitch_without_reinterpreting_restart():
    from tools.verify_draw_bend_seating import full_mesh, path_identity, strip_mesh

    raw = b"frozen"
    controls = (20.0, 1, 16)
    legacy = [0.0, 35.0, 175.0]
    coords, cells = full_mesh(legacy, raw, controls)
    np.testing.assert_allclose(np.diff(np.unique(coords[:, 0])), 1.0)
    assert cells.shape == (350, 3)
    old = strip_mesh(legacy)
    identity = path_identity(raw, *old, controls)
    for actual, wanted in zip(
        full_mesh(legacy, raw, controls, checkpoint_identity=identity), old, strict=True
    ):
        np.testing.assert_array_equal(actual, wanted)
    with pytest.raises(ValueError, match="cannot change mesh"):
        full_mesh(legacy, raw, controls, True, identity)


def test_draw_bend_project_publishes_viewable_layer_frames(tmp_path, monkeypatch):
    """Exercise the result boundary without repeating a full forming solve."""
    import json
    import xml.etree.ElementTree as ET
    from mpi4py import MPI
    from agentfem import constitutive, mesh, models, operators, project, studies
    from agentfem.benchmarks import numisheet93

    domain = mesh.mapped_grid(axes=([0.,1.],[0.,1.]), mapping=lambda p:np.vstack((p,0*p[0])),
                              cell_type="triangle",comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(constitutive.FiniteStrainJ2Logarithmic(young=1000.,poisson=.3,
                                                         yield_stress=10.,hardening_modulus=100.))
    shell = operators.plastic_shell(model,thickness=.78,layers=5)
    def solve(table,out,*,accepted_frame,**options):
        out.mkdir()
        accepted_frame(shell,shell.state)
        shell.refresh(time=1.,dt=1.)
        shell._accept_current(1.)
        accepted_frame(shell,shell.state)
        return out
    monkeypatch.setattr(numisheet93,"run_draw_bend",solve)
    ctx = project.current_run(project_root=tmp_path)
    result = numisheet93.solve_draw_bend(ctx,steel_table="steel.csv",thickness_mm=.78,
        layers=5,holder_force_N=175.,stroke_mm=70.,unload=True,until_mm=.125)
    record = json.loads(ctx.publish(result).read_text())
    assert record["metadata"]["field_output"]["frame_times"] == [0.,1.]
    assert record["metadata"]["stage"] == "formed"
    for grid in ET.parse(ctx.artifact("results.xdmf")).findall(".//Grid[@GridType='Uniform']"):
        attrs = {a.get("Name"):a.get("Center") for a in grid.findall("Attribute")}
        assert attrs["U"] == "Node"
        assert attrs["UR_CELL"] == "Cell"
        assert all(attrs[f"equivalent_plastic_strain_SP{i}"] == "Cell" for i in range(1,6))


def test_signed_flange_keeps_order_and_quadrant():
    for sign in (-1.0, 1.0):
        p = np.array([[3.0, 4.0], [4.0, 4.0 + sign], [5.0, 4.0 + 2 * sign]])
        got = measure(p)
        assert got["angle_to_horizontal_deg"] == pytest.approx(45.0)
        assert got["ordered_angle_deg"] == pytest.approx(sign * 45.0)


def test_frozen_released_contours_distinguish_forming_meshes():
    from pathlib import Path
    from tools.measure_draw_bend_wall import measures

    folder = Path(__file__).resolve().parents[1] / "evidence/contact"
    for name, accepted in (("full-stroke", False), ("reference-pitch", True)):
        data = np.genfromtxt(folder / f"numisheet93-{name}-released.csv",
                             delimiter=",", names=True)
        result = benchmark_gate(measures(data))
        assert result["right_flange_in_experimental_envelope"] == accepted
        from agentfem.benchmarks.numisheet93 import measure_released_profile
        public = measure_released_profile(folder / f"numisheet93-{name}-released.csv")
        assert public["comparison"] == result
        assert set(public["edges"]) == {"edge_0", "edge_5"}


def test_wall_chord_and_radius():
    # The planar measurement is invariant to translation. Positive and
    # negative circular sections can have the same unsigned radius.
    for side in (-1.0, 1.0):
        alpha = np.linspace(0, 0.5, 1001)
        x = side * 200 * (1 - np.cos(alpha))
        z = 200 * np.sin(alpha)
        got = measure_wall(np.column_stack((x + 21, z - 67)))
        assert got["radius_mm"] == pytest.approx(200.0, rel=2e-4)
        assert np.sign(got["signed_curvature_per_mm"]) == -side
    assert (
        measure_wall(np.array([[0.0, 0.0], [0.0, 25.0], [0.0, 60.0]]))["radius_mm"]
        is None
    )


def test_right_magnitude_wrong_direction_is_not_an_experimental_pass():
    for angle, passed in (
        (17.1, False),
        (-17.1, True),
        (-8.99, False),
        (-23.01, False),
    ):
        g = benchmark_gate(
            {
                k: {"outer_flange_deg": angle, "inner_window_flange_deg": angle}
                for k in ("edge_0", "edge_5")
            }
        )
        assert g["right_flange_in_experimental_envelope"] == passed


def test_benchmark_gate_cannot_pass_a_missing_or_contradictory_window():
    row = {"outer_flange_deg": -17.1, "inner_window_flange_deg": -17.1}
    with pytest.raises(ValueError, match="both width edges"):
        benchmark_gate({"edge_0": row})
    assert not benchmark_gate(
        {"edge_0": row, "edge_5": {**row, "inner_window_flange_deg": 17.1}}
    )["right_flange_in_experimental_envelope"]


def test_frozen_full_stroke_does_not_pass_by_running_to_completion():
    from pathlib import Path
    from tools.measure_draw_bend_wall import measures

    profile = (
        Path(__file__).resolve().parents[1]
        / "evidence/contact/numisheet93-full-stroke-released.csv"
    )
    rows = measures(np.genfromtxt(profile, delimiter=",", names=True))
    assert not benchmark_gate(rows)["right_flange_in_experimental_envelope"]
    for row in rows.values():
        assert row["outer_flange_deg"] == pytest.approx(2.4344, abs=0.001)


@pytest.mark.parametrize("method", ["gauss5", "simpson5"])
def test_free_laminate_with_known_natural_stretch_and_curvature(method):
    z, w = quadrature(method)
    z *= 0.39
    w *= 0.39
    prescribed = np.array([[1.0, 0.0], [1.015, -0.2], [0.998, 0.12]])
    eigenstrain = np.log(prescribed @ np.stack([np.ones_like(z), z]))
    got = natural_section(eigenstrain, z, w, modulus=206000.0 / 0.91)
    np.testing.assert_allclose(got, prescribed, atol=1.0e-11, rtol=0.0)


def test_independent_fiber_return_yields_and_elastic_unload_preserves_history():
    # Diagonal metric and Poisson=0 give a uniaxial, perfectly plastic oracle.
    C = 200000.0 * np.eye(2)
    A = np.eye(2)
    plastic = np.zeros((2, 2))
    eq = np.zeros(2)
    trial = step(np.array([0.01, -0.01]), plastic, eq, C, A, [0.0, 1.0], [200.0, 200.0])
    np.testing.assert_allclose(trial, [200.0, -200.0], atol=1e-7)
    np.testing.assert_allclose(eq, 0.009, atol=1e-12)
    old = eq.copy()
    out = step(
        np.array([0.0095, -0.0095]), plastic, eq, C, A, [0.0, 1.0], [200.0, 200.0]
    )
    np.testing.assert_allclose(out, [100.0, -100.0], atol=1e-7)
    np.testing.assert_array_equal(eq, old)


@pytest.mark.parametrize("vertices_only,n", [(False, 6), (True, 3)])
def test_lumped_contact_integrates_rigid_work(vertices_only, n):
    from tools.local_draw_bend_mesh import contact_nodes

    pts, w = contact_nodes(vertices_only=vertices_only)
    assert pts.shape == (n, 2) and np.all(w > 0)
    np.testing.assert_allclose(w.sum(), 0.5)
    np.testing.assert_allclose(w @ pts, [1 / 6, 1 / 6])
    # Constant force and virtual rigid rotation: independent analytic moment.
    np.testing.assert_allclose(w @ (3.0 * pts[:, 0] - 2.0 * pts[:, 1]), 1 / 6)


def test_explicit_reference_time_is_not_linear_punch_travel():
    from tools.compare_draw_bend_energy_figure import travel_mm

    assert [travel_mm(t) for t in [0.0, 0.001, 0.015, 0.029, 0.1]] == pytest.approx(
        [0, 0, 35, 70, 70]
    )
    for t in np.linspace(0.001, 0.015, 15):
        assert travel_mm(t) + travel_mm(0.030 - t) == pytest.approx(70.0)
    # Independent integration of quintic smooth-step velocity, peak 5 m/s.
    t = np.linspace(0.001, 0.008, 1001)
    u = (t - 0.001) / 0.014
    velocity = 5000 * u**3 * (10 - 15 * u + 6 * u**2)
    assert travel_mm(t[-1]) == pytest.approx(np.trapezoid(velocity, t), rel=2e-6)


def test_layer_plastic_work_includes_piecewise_hardening_and_plateau():
    from tools.compare_draw_bend_energy_figure import plastic_work_density

    eq = np.array([0, 0.005, 0.01, 0.02, 0.03])
    np.testing.assert_allclose(
        plastic_work_density(eq, [0, 0.01, 0.02], [100, 200, 220]),
        [0, 0.625, 1.5, 3.6, 5.8],
    )


def test_free_section_uses_plastic_metric_not_arbitrary_intermediate_rotation():
    z = 0.39 * np.polynomial.legendre.leggauss(5)[0]
    p = np.array([np.diag([1.01 + 0.12 * s, 1.0, 1.0 / (1.01 + 0.12 * s)]) for s in z])
    mat = {"young": 206000.0, "poisson": 0.3}
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    a = free_from_plastic(p, mat, 0.78)[0]
    b = free_from_plastic(rot @ p, mat, 0.78)[0]
    np.testing.assert_allclose(a, [1.01, 0.12], atol=1e-11, rtol=0)
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def test_patch_membrane_projection_preserves_mean_and_all_layer_differences():
    from tools.isolate_draw_bend_reverse import mean_membrane_stretch

    l = np.linspace(0.94, 1.06, 60).reshape(4, 3, 5)
    v = mean_membrane_stretch(l)
    np.testing.assert_allclose(np.diff(l, axis=2), np.diff(v, axis=2), atol=3e-16)
    np.testing.assert_allclose(
        v[..., 2].reshape(-1, 6).mean(1), l[..., 2].reshape(-1, 6).mean(1)
    )
    np.testing.assert_allclose(np.ptp(v[..., 2].reshape(-1, 6), axis=1), 0, atol=1e-15)


def test_contact_cut_wrench_changes_origin_by_force_lever_only():
    from tools.audit_draw_bend_cut_wrench import normals, wrench

    # Midpoint of the straight faces, outside the upper holder end.
    x = np.array([25.0, 26.0])
    z = np.array([-12.0, -12.0])
    w = np.ones(2)
    die, punch, _ = normals(x, z, 0.0, 40.0)
    np.testing.assert_allclose([die[0][1], die[1][1], die[2][1]], [0, -1, 0])
    np.testing.assert_allclose([punch[0][0], punch[1][0], punch[2][0]], [0, 1, 0])
    f = np.array([5.0, 3.0])
    g = np.array([-1.0, 2.0])
    old = wrench(x, z, f, g, w, [0, 0])
    new = wrench(x, z, f, g, w, [3, -2])
    np.testing.assert_allclose(new, old + [0, 0, 2 * old[0] + 3 * old[1]])


def test_section_force_replay_preserves_bend_and_committed_plastic_history():
    from tools.isolate_draw_bend_reverse import membrane_control

    z, w = np.polynomial.legendre.leggauss(5)
    w *= 0.39
    C = np.eye(2) * 200000.0
    A = np.eye(2)
    l = np.array([1.0 + 0.008 * z, 1.0 - 0.004 * z])
    expected = l + np.array([0.002, -0.001])[:, None]
    p = np.zeros((*l.shape, 2))
    eq = np.zeros_like(l)
    tau = step(np.log(expected), p.copy(), eq.copy(), C, A, [0.0, 1.0], [200.0, 450.0])
    got = membrane_control(
        l, (tau / expected) @ w, w, p, eq, C, A, [0.0, 1.0], [200.0, 450.0]
    )
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0.0)
    assert not np.any(p) and not np.any(eq)


@pytest.mark.parametrize("stroke", [60., 70.])
def test_released_profile_reporting_retains_raw_evidence_and_scope(stroke):
    from pathlib import Path
    from agentfem import results
    from agentfem.benchmarks.numisheet93 import report_released_profile

    path = Path(__file__).resolve().parents[1] / "evidence/contact/numisheet93-reference-pitch-released.csv"
    result = results.SimulationResult("released strip")
    report_released_profile(result, path, length=175., width=5., stroke=stroke)
    assert result.artifacts["released-profile"] == path
    report = result.metadata["released_profile"]
    if stroke == 60.:
        assert "not_evaluated" in report and not result.quantities
    else:
        assert report["comparison"]["right_flange_in_experimental_envelope"]
        for edge in ("edge_0", "edge_5"):
            assert result.quantity(f"{edge}_flange_angle") == pytest.approx(-16.58534, abs=1.e-4)
            assert result.quantity(f"{edge}_wall_angle") == pytest.approx(98.9412, abs=.001)
            assert result.quantities[f"{edge}_wall_angle"].unit == "deg"
