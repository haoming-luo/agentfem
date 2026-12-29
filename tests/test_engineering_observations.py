# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest

from agentfem import provenance, results


def test_named_check_reports_the_measured_value_and_does_not_erase_failure():
    result = results.SimulationResult("reaction")
    result.add_quantity("support", [-1., 0.], unit="N")
    bad = result.check_quantity("support", expected=[1., 0.], name="wrong_sign",
                                reference="external force")
    good = result.check_quantity("support", expected=[-1., 0.], reference="equilibrium")
    assert bad.status == "failed" and good.status == "passed"
    assert not result.verification.acceptable and result.status == "completed"
    with pytest.raises(KeyError):
        result.check_quantity("missing", expected=0., reference="absent")
    result.add_quantity("symmetry", 1.)
    assert result.check_quantity("symmetry", expected=0., strict=True, absolute_tolerance=1.,
                                 reference="open bound").status == "failed"


def test_table_checks_correspondence_before_writing(tmp_path):
    result = results.SimulationResult("stations")
    target = tmp_path/"stations.csv"
    rows = np.array([[1., -5.], [2., 6.]])
    for data, labels in [(rows, "x"), (rows, "x,x"), (rows, "x,\n"), (rows*float("inf"), "x,y"),
                         (rows[:0], "x,y"), (rows.astype(complex), "x,y")]:
        with pytest.raises(ValueError):
            result.add_table("tip", target, data, columns=labels)
        assert not target.exists()
    result.add_table("tip", target, rows, columns=("time", "uy"), required=True)
    assert target.read_text().splitlines()[0] == "time,uy"
    with pytest.raises(ValueError, match="duplicate"):
        result.add_table("other", target, -rows, columns="a,b")
    np.testing.assert_array_equal(np.loadtxt(target, skiprows=1, delimiter=","), rows)


@pytest.mark.parametrize("relative_artifacts", [True, False])
@pytest.mark.parametrize("required", [True, False])
def test_table_seal_tracks_the_written_file_not_a_nested_copy(
    tmp_path, monkeypatch, relative_artifacts, required,
):
    monkeypatch.chdir(tmp_path)
    result = results.SimulationResult("stress")
    table = Path("run/gauss.csv")
    written = result.add_table("stress", table, [[7.]], columns="sxx", required=required)
    assert written == table
    stale = Path("run") / table
    stale.parent.mkdir()
    stale.write_text("sxx\n-7\n")

    manifest = result.write_manifest("run/result.json", relative_artifacts=relative_artifacts)
    assert provenance.verify_manifest(manifest).verified
    record = json.loads(manifest.read_text())
    saved = manifest.parent / record["artifacts"]["stress"]
    assert saved.read_bytes() == table.read_bytes()
    assert record["artifacts"]["stress"] == ("gauss.csv" if relative_artifacts else str(table.resolve()))
    if relative_artifacts:
        manifest = table.parent.rename("moved") / manifest.name
        assert provenance.verify_manifest(manifest).verified
    (manifest.parent / table.name).write_text("sxx\n0\n")
    assert provenance.verify_manifest(manifest).status == "modified"


def test_stress_order_true_shear_and_rotation():
    sigma = np.array([[0., -3., 0.], [-3., 0., 0.], [0., 0., 2.]])
    rotation = np.array([[0.6, -0.8, 0.], [0.8, 0.6, 0.], [0., 0., 1.]])
    q = np.array([[sigma, rotation @ sigma @ rotation.T]])
    data = results.stress_components(q, "xy", "ZZ", "Tresca")
    assert data.shape == (1, 2, 3)
    np.testing.assert_allclose(data[0], [[-3., 2., 6.], [.84, 2., 6.]])
    np.testing.assert_allclose(results.stress_components(sigma, "Rtheta", "ZZ",
                               study={"assumption": "axisymmetric"}), [-3., 2.])
    with pytest.raises(ValueError):
        results.stress_components(sigma[:2, :2], "Tresca")
    with pytest.raises(ValueError):
        results.stress_components(np.triu(sigma), "XX")
    with pytest.raises(ValueError):
        results.stress_components(np.eye(2), "ZZ")
    with pytest.raises(ValueError):
        results.stress_components(np.eye(2), "YY", study={"assumption": "axisymmetric"})


def test_spacing_and_matched_integration_point_order():
    from agentfem import mesh
    import ufl

    x = mesh.graded_axis([-2, 0, 4], [2, 2], bias=["end", "start"])
    np.testing.assert_array_equal(x, [-2., -.5, 0., 1., 4.])
    for args in [([0, 0], [1], ["end"]), ([0, 1], [0], ["start"]),
                 ([0, 1], [1], ["both"]), ([1., 2.], [2], ["start", "end"])]:
        with pytest.raises(ValueError):
            mesh.graded_axis(args[0], args[1], bias=args[2])
    with pytest.raises(ValueError, match="collapsed"):
        mesh.graded_axis([1., 2.], [2], bias=["start"], power=150.)
    domain = mesh.mapped_grid(axes=(x, [0., 1.]), cell_type="quadrilateral")
    X, Y = ufl.SpatialCoordinate(domain)
    s = ufl.as_matrix(((X, X*Y), (X*Y, Y)))
    p, v = results.sample_quadrature(s, degree=2, flat=True)
    np.testing.assert_allclose(v[:, 0, 1], p[:, 0]*p[:, 1])
    np.testing.assert_array_equal(results.stress_components(v, "XX", "YY"), p)
    xy, val = results.sample_quadrature(X, degree=2, flat=True)
    np.testing.assert_array_equal(xy[:, 0], val)
