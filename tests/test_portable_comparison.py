# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for cross-machine parity and its failure modes."""
import hashlib
import json
from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

comparison = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/compare_installed.py"))
compare = comparison["compare"]
difference = comparison["difference"]


def write_result(root, *, reverse=False, unit="m"):
    project = root / "sample"
    out = project / "outputs/001"
    out.mkdir(parents=True)
    (project / "case.py").write_bytes(b"same input\n")
    record = dict(status="completed", artifacts={"integration_points_hdf5": "ip"},
                  field_records=[{"name": "U", "unit": unit}], history_records=[], quantity_records=[])
    (out / "result.json").write_text(json.dumps(record))
    (out / "data.xdmf").write_text("""<Xdmf><Grid GridType="Uniform"><Time Value="0"/>
      <Geometry><DataItem>data.h5:/nodes</DataItem></Geometry>
      <Topology TopologyType="Polyline"><DataItem>data.h5:/cells</DataItem></Topology>
      <Attribute Center="Node" Name="U"><DataItem>data.h5:/u</DataItem></Attribute>
      <Attribute Center="Cell" Name="S"><DataItem>data.h5:/s</DataItem></Attribute>
      </Grid></Xdmf>""")
    step = -1 if reverse else 1
    with h5py.File(out / "data.h5", "w") as h:
        h["nodes"] = np.arange(3., dtype=float)[::step, None].copy()
        h["cells"] = [[0, 1], [1, 2]]
        h["u"] = [0., 3., 6.][::step]
        h["s"] = [2., 4.][::step]
    with h5py.File(out / "data.integration-points.h5", "w") as h:
        g = h.create_group("rules/r")
        g["coordinates"] = np.array([[[0.5]], [[1.5]]])[::step]
        g["fields/S"] = np.array([[2.], [4.]])[::step]
    return out


def test_renumbering_and_moved_integration_values(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_result(a)
    out = write_result(b, reverse=True)
    assert not any(compare(a, b)["sample"].values())
    with h5py.File(out / "data.integration-points.h5", "r+") as h:
        h["rules/r/fields/S"][:] = [[2.], [4.]]
    with pytest.raises(ValueError, match="points/r/S"):
        compare(a, b)


def test_roundoff_across_decimal_boundary_preserves_physical_locations(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    # One ulp across a rounding boundary used to swap the ends of an
    # entire column, even though their physical separation is one unit.
    x = 1.0000000000005
    for root, reverse in ((a, False), (b, True)):
        out = write_result(root, reverse=reverse)
        with h5py.File(out / "data.h5", "r+") as h:
            del h["nodes"]
            xyz = np.array([[x, 0.], [x, 1.], [x, 2.]])
            if reverse:
                xyz[0, 0] = np.nextafter(x, np.inf)
            h["nodes"] = xyz[::-1] if reverse else xyz
        with h5py.File(out / "data.integration-points.h5", "r+") as h:
            group = h["rules/r"]
            del group["coordinates"]
            sites = xyz[:2, None, :]
            group["coordinates"] = sites[::-1] if reverse else sites
    matched = compare(a, b)["sample"]
    assert 0. < matched["data.xdmf/0/points"] < 1.e-15
    assert 0. < matched["points/r/xyz"] < 1.e-15
    with h5py.File(out / "data.h5", "r+") as h:
        h["u"][:] = [0., 3., 6.]
    with pytest.raises(ValueError, match="Node/U"):
        compare(a, b)
    with h5py.File(out / "data.h5", "r+") as h:
        h["u"][:] = [6., 3., 0.]
        h["s"][:] = [2., 4.]
    with pytest.raises(ValueError, match="Cell/S"):
        compare(a, b)
    with h5py.File(out / "data.h5", "r+") as h:
        h["s"][:] = [4., 2.]
        h["cells"][0] = [0, 2]
    with pytest.raises(ValueError, match="connectivity"):
        compare(a, b)


def test_matching_rejects_false_neighbors_and_reused_nodes():
    match = comparison["location_order"]
    eps = np.finfo(float).eps
    with pytest.raises(ValueError, match="Ambiguous"):
        match(np.array([[0.], [eps]]), np.array([[eps], [0.]]))
    with pytest.raises(ValueError, match="Ambiguous"):
        match(np.array([[0.], [1.]]), np.array([[0.], [eps]]))
    with pytest.raises(ValueError, match="Different mesh"):
        match(np.array([[0.], [1. + 1.e-6]]), np.array([[0.], [1.]]))


def test_mesh_matching_is_independent_of_a_large_coordinate_offset():
    match = comparison["location_order"]
    points = np.array([[0., 0.], [0., 1.], [1., 1.]]) + 1.e9
    shuffled = points[::-1].copy()
    shuffled[1, 0] = np.nextafter(shuffled[1, 0], np.inf)
    np.testing.assert_array_equal(match(shuffled, points), [2, 1, 0])
    # A large global offset must not turn a physical shift into roundoff.
    with pytest.raises(ValueError, match="Different mesh"):
        match(points + .01, points)


@pytest.mark.parametrize("key", ["quantity/equilibrium_residuals/1",
                                 "quantity/euler_relative_error/1",
                                 "history/heat_balance_relative/1"])
def test_equal_integer_values_still_require_independent_physics_checks(key):
    assert difference({key: [0]}, {key: [0]}, key) == 0.
    with pytest.raises(ValueError, match="independent|Euler"):
        difference({key: [1]}, {key: [1]}, key)


def test_full_runs_require_identical_input_and_units(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_result(a)
    write_result(b, unit="mm")
    row = {"project": "sample", "verified": True, "scope": "partial",
           "case_sha256": hashlib.sha256(b"same input\n").hexdigest()}
    with pytest.raises(ValueError, match="No comparable"):
        compare(a, b, [row])
    row["scope"] = "full"
    with pytest.raises(ValueError, match="units"):
        compare(a, b, [row])
    with pytest.raises(ValueError, match="case.py"):
        compare(a, b, [dict(row, case_sha256="incorrect")])
    with pytest.raises(ValueError, match="path"):
        compare(a, b, [dict(row, project="../other")])


@pytest.mark.parametrize("name", ["material.py", "steel.csv", "agentfem.toml"])
def test_matched_inputs_include_materials_and_configuration(tmp_path, name):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        write_result(root)
        (root / "sample" / name).write_bytes(b"original")
    inputs = {"case.py": hashlib.sha256(b"same input\n").hexdigest(),
              name: hashlib.sha256(b"original").hexdigest()}
    row = dict(project="sample", verified=True, scope="full",
               case_sha256=inputs["case.py"], input_sha256=inputs)
    assert not any(compare(a, b, [row])["sample"].values())
    # Even identical folders must match the inventory recorded before solving.
    for root in (b, a):
        (root / "sample" / name).write_bytes(b"changed")
        with pytest.raises(ValueError, match="different project inputs"):
            compare(a, b, [row])


def test_cancellation_uses_physical_scale_but_rejects_shared_imbalance():
    key = "quantity/force_balance_residual/kg*m/s^2"
    x = {key: 1.e-5, "quantity/external_force_resultant/kg*m/s^2": 2.e7,
         "quantity/reaction_force_resultant/kg*m/s^2": -2.e7}
    assert difference(x, {**x, key: -1.e-5}, key) == 2.e-5
    x[key] = 2.
    with pytest.raises(ValueError, match="independent balance"):
        difference(x, x, key)
    with pytest.raises(ValueError, match="invalid numerical"):
        difference(x, {**x, key: np.nan}, key)


def test_balances_use_mechanical_scales_without_hiding_bad_results():
    key = "history/energy_balance_error/J"
    baseline = {key: [1.e-4], "history/external_work/J": [200.],
                "history/total_mechanical_energy/J": [200.0001]}
    assert difference(baseline, {**baseline, key: [1.e-4 + 1.e-9]}, key) < 2.e-9
    with pytest.raises(ValueError, match="exceeds"):
        difference(baseline, {**baseline, key: [1.e-4 + 1.e-5]}, key)
    # Other integrations use the same name without an explicit mechanical ledger.
    with pytest.raises(ValueError, match="exceeds"):
        difference({key: [0.]}, {key: [1.e-6]}, key)
    for name in ("relative_residuals", "equilibrium_residuals", "arc_constraint_errors"):
        key = f"quantity/{name}/None"
        with pytest.raises(ValueError, match="independent residual"):
            difference({key: [1.e-4]}, {key: [1.e-4]}, key)


def test_every_adaptive_station_is_checked(monkeypatch):
    def load_reference(_):
        return {"reference": lambda alpha: {"y": alpha / 4.}}

    monkeypatch.setattr(runpy, "run_path", load_reference)
    histories = {
        "tip_y_over_L": {"abscissa": [0., .3, 2.], "values": [0., .075, .5]},
        "newton_residual": {"abscissa": [.15, 1.], "values": [1.e-10, 1.e-9]},
        "newton_iterations": {"abscissa": [.15, 1.], "values": [4, 5]},
        "increment_size": {"abscissa": [.15, 1.], "values": [.15, .85]},
    }
    x, y = comparison["elastica_path"](histories)
    np.testing.assert_array_equal(x, [0., 2.])
    np.testing.assert_array_equal(y, [0., .5])
    histories["tip_y_over_L"]["values"][1] += .02
    with pytest.raises(AssertionError):
        comparison["elastica_path"](histories)
    histories["newton_residual"]["values"][0] = np.nan
    with pytest.raises(ValueError, match="diagnostics"):
        comparison["elastica_path"](histories)


def test_segmented_results_are_compared_and_cannot_escape_run(tmp_path):
    left, right = tmp_path / "a", tmp_path / "b"
    write_result(left)
    directory = write_result(right, reverse=True)
    index = directory / "data.xdmf"
    nested = directory / "data-data"
    nested.mkdir()
    (directory / "data.h5").rename(nested / "frame-0000.h5")
    source = index.read_text().replace("data.h5:", "data-data/frame-0000.h5:")
    index.write_text(source)
    assert not any(compare(left, right)["sample"].values())
    index.write_text(source.replace("data-data/", "../"))
    with pytest.raises(ValueError, match="local HDF5"):
        compare(left, right)


def test_periodic_cell_checks_are_independent_of_array_fields(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    q = dict(effective_stiffness=np.eye(3).tolist(), compliance=np.eye(3).tolist(),
             young_moduli=[1., 1.], poisson_ratios=[[0., 0.], [0., 0.]], solid_fraction=.2,
             equilibrium_relative_errors=[0.] * 3, periodic_relative_errors=[0.] * 3,
             hill_mandel_relative_errors=[0.] * 3, stiffness_symmetry_error=0.)
    paths = [write_result(root) / "periodic_properties.json" for root in (a, b)]

    def save(path):
        rows = [dict(name=name, value=value) for name, value in q.items()]
        path.write_text(json.dumps(dict(status="completed", quantity_records=rows)))

    for path in paths:
        save(path)
    assert not any(compare(a, b)["sample"].values())
    q["solid_fraction"] = .3
    save(paths[1])
    with pytest.raises(ValueError, match="periodic/solid_fraction"):
        compare(a, b)
    q["hill_mandel_relative_errors"][1] = 1.e-5
    for path in paths:
        save(path)
    with pytest.raises(ValueError, match="hill_mandel"):
        compare(a, b)


def test_supervised_and_numbered_result_layouts_are_equivalent(tmp_path):
    left, right = tmp_path / "a", tmp_path / "b"
    write_result(left)
    source = write_result(right)
    numbered = source.parent / "sample"
    numbered.mkdir()
    source.rename(numbered / "supervised-1")
    assert not any(compare(left, right)["sample"].values())


def test_mesh_control_checks_binary_format_dimension_and_digest(tmp_path):
    control = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/mesh_control.py"))
    path = tmp_path / "0.msh"
    path.write_bytes(b"$MeshFormat\n4.1 1 8\n")
    record = dict(sha256=control["digest"](path), dimension=2)
    check = control["checked_mesh"]
    assert check(tmp_path, 0, record, 2) == path
    with pytest.raises(ValueError, match="identity"):
        check(tmp_path, 0, record, 3)
    path.write_bytes(b"$MeshFormat\n4.1 0 8\n")
    with pytest.raises(ValueError, match="identity"):
        check(tmp_path, 0, record, 2)
    record["sha256"] = control["digest"](path)
    with pytest.raises(ValueError, match="binary"):
        check(tmp_path, 0, record, 2)


def test_different_point_counts_require_a_shared_mesh(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_result(a)
    out = write_result(b)
    with h5py.File(out / "data.h5", "r+") as archive:
        del archive["nodes"], archive["u"]
        archive["nodes"] = np.arange(4., dtype=float)[:, None]
        archive["u"] = np.arange(4., dtype=float)
    with pytest.raises(ValueError, match="different mesh sizes"):
        compare(a, b)


def test_resumed_frames_use_the_continuous_mesh_for_near_coincident_columns(tmp_path):
    restart = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/check_ssh_restart.py"))
    left, right = (write_result(tmp_path / name) for name in ("full", "restart"))
    for folder, sign in ((left, 1.), (right, -1.)):
        (folder / "data.xdmf").rename(folder / "results.xdmf")
        with h5py.File(folder / "data.h5", "r+") as h:
            del h["nodes"]
            h["nodes"] = np.asarray([[0., 0.], [sign * 1.e-17, 1.], [1., 1.]])
    reference = restart["frames"](left)
    aligned = restart["frames"](right, reference)
    assert restart["check_values"](reference[0], aligned[0]) < 1.e-15
    with h5py.File(right / "data.h5", "r+") as h:
        h["u"][0] = 2.
    with pytest.raises(AssertionError, match="Node/U"):
        restart["check_values"](reference[0], restart["frames"](right, reference)[0])
