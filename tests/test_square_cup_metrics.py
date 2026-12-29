# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent measurement and negative controls for the L5 evidence reader."""
from pathlib import Path
import runpy

import numpy as np
import pytest

cup = runpy.run_path(str(Path(__file__).resolve().parents[1]/"validation/spatial_shell/square_cup.py"))


def test_draw_in_uses_undeformed_edge_stations_and_diagonal_projection():
    x = np.array([[75,75,0], [75,0,0], [0,75,0.]])
    u = np.array([[-10.,-12.,1.], [-28.,0.,5.], [0.,-30.,6.]])
    values = cup["measure"](x,u)
    assert values == pytest.approx(dict(Dx=28., Dy=30., Dd=22/np.sqrt(2)))
    report = cup["compare"](values)
    assert report["Dx"]["inside"] and report["Dd"]["inside"]
    assert not report["Dy"]["inside"]
    assert report["Dy"]["distance_mm"] == pytest.approx(.42)
    with pytest.raises(ValueError,match="gauges"):
        cup["measure"](x[:2],u[:2])


def test_balanced_forces_alone_cannot_certify_holder_or_stroke():
    def tool(z, force):
        return dict(translation=[0.,0.,z], resultant=dict(force=[0.,0.,force]),
                    max_penetration=.03, friction_dissipation=1.)
    rows = [dict(time=0.,increment=0,initial=True)]
    for i,t in enumerate([1.,16.,41.],1):
        rows.append(dict(increment=i, time=t, tools=dict(
            punch=tool(1.-t,-500.), die=tool(0.,4650.), holder=tool(-.01*i,-4150.))))
    assert cup["balance"](rows)["quarter_balance_N"] == 0.
    rows[-1]["tools"]["holder"]["resultant"]["force"][2] += 1.
    rows[-1]["tools"]["die"]["resultant"]["force"][2] -= 1.
    with pytest.raises(ValueError,match="holder force"):
        cup["balance"](rows)
    rows[-1]["tools"]["punch"]["translation"][2] = -39.
    with pytest.raises(AssertionError):
        cup["balance"](rows)


def test_diagonal_path_separates_shape_and_stretch():
    path = Path(__file__).resolve().parents[1]/"validation/spatial_shell"
    geometry = runpy.run_path(str(path/"cup_diagnostics.py"))
    x = np.array([[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]])
    u = np.zeros_like(x)
    # Q1 interpolation along x=y gives z=s². Integrate sqrt(2+4s²).
    u[2,2] = 1.
    diag = geometry["diagonal"](x,u,[[3,2,1,0]])
    exact = (np.sqrt(6.)+np.arcsinh(np.sqrt(2.)))/2
    assert diag["path_mm"] == pytest.approx(exact,abs=1.e-11)
    assert diag["extension_mm"] == pytest.approx(diag["projection_loss_mm"])
    assert diag["draw_mm"] == pytest.approx(0.)
    u[:,0] = -.2*x[:,0]
    assert geometry["edge_intersection"](x,u) == pytest.approx(.2*np.sqrt(2.))
    diag = geometry["diagonal"](x,u,[[0,1,2,3]])
    assert diag["draw_mm"] == pytest.approx(.2/np.sqrt(2.))
    with pytest.raises(ValueError,match="connected"):
        geometry["diagonal"](x,u,[[0,1,2,3]]*2)


def test_figure_templates_refuse_clipping_and_misalignment():
    template = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "validation/spatial_shell/figure_templates.py"))
    fig = template["canvas"]("Test", "Test", "Test")
    with pytest.raises(ValueError,match="colour limits"):
        template["mesh_map"](fig, np.eye(2), [[0,1]], [1.1], label="field", limits=(0., 1.))
    with pytest.raises(ValueError):
        template["traces"](fig, [0.,1.], {"x":[1.]}, xlabel="x", ylabel="y")
    with pytest.raises(ValueError):
        template["intervals"](fig, [("x",1.,0.,.4)], "mm")


def test_template_visibility_and_isochoric_profile():
    path = Path(__file__).resolve().parents[1]/"validation/spatial_shell"
    raster = runpy.run_path(str(path/"figure_templates.py"))["_raster"]
    profile = runpy.run_path(str(path/"cup_diagnostics.py"))["diagonal_profile"]
    x = np.array([[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]])
    cells = np.arange(8).reshape(2,4)
    for order in (cells, cells[::-1]):
        field = raster(np.vstack((x,x+[0.,0.,1.])), order, order[:,0]/4, width=32, height=32)
        assert field[16,16] == 1.
    distance, e = profile(x, x*[.25,.10,0.], cells[:1])
    assert distance[0] == pytest.approx(1/np.sqrt(2))
    assert e[0] == pytest.approx(-np.log(1.25*1.10))


def test_material_comparison_rejects_edited_cases_and_unrelated_changes(tmp_path, monkeypatch):
    import hashlib
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from validation.spatial_shell.cup_materials import compare, fingerprint

    def project(law, n):
        folder = tmp_path / law
        root = folder / "outputs" / "001-checked"
        root.mkdir(parents=True, exist_ok=True)
        code = f'YIELD_MODEL = "{law}"\nn = {n}\n'.encode()
        (folder / "case.py").write_bytes(code)
        record = {"case": {"sha256": hashlib.sha256(code).hexdigest()}}
        (root / "result.json").write_text(json.dumps({"scientific_inputs": {"record": record}}))
        return root

    hill, barlat = project("Hill48", 28), project("Barlat89", 28)
    assert fingerprint(hill, "Hill48") == fingerprint(barlat, "Barlat89")
    with pytest.raises(ValueError, match="Only the yield law"):
        compare(hill, project("Barlat89", 42), tmp_path / "plots")
    (tmp_path / "Hill48" / "case.py").write_text("edited")
    with pytest.raises(ValueError, match="changed after"):
        fingerprint(hill, "Hill48")


def test_radial_comparison_keeps_signed_projection_and_ignores_z(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from validation.spatial_shell.cup_stations import station

    x = np.array([[75.,75.,0.], [0.,75.,0.], [75.,0.,0.]])
    u = np.array([[-9.,-13.,-40.], [0.,-6.,3.], [-5.,0.,-4.]])
    result = station(x, u, 15)
    radial = 75*np.sqrt(2) - np.hypot(66.,62.)
    assert result["projection_mm"]["Dd"] == pytest.approx(22/np.sqrt(2))
    assert result["radial_mm"] == pytest.approx([5., 6., radial])
    assert result["radial_minus_mean_mm"] == pytest.approx([-1.17, -.12, radial-3.24])
    assert station(x, u, 40)["radial_minus_mean_mm"][2] == pytest.approx(radial-15.36)


def test_normal_anisotropy_pair_freezes_material_and_tool_inputs(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from validation.spatial_shell import cup_stations as cs

    base = (root/"examples/numisheet93_square_cup/case.py").read_text()
    a = base.replace('YIELD_MODEL = "Hill48"', 'YIELD_MODEL = <law>')
    b = a.replace(cs.DIRECTIONAL, cs.NORMAL)
    monkeypatch.setattr(cs, "fingerprint", lambda code, law: code)
    monkeypatch.setattr(cs, "read", lambda code: dict(quarter_cells=784))
    assert cs.compare(a, b)["quarter_n"] == 28
    for changed in (b.replace(".144", ".151"), b.replace("2*1.51", "2*1.50"),
                    b.replace("n=28", "n=42"), a):
        with pytest.raises(ValueError, match="normal anisotropy"):
            cs.compare(a, changed)
    with pytest.raises(ValueError, match="directional"):
        cs.compare(a.replace(".144", ".151"), b.replace(".144", ".151"))


def test_station_archive_keeps_all_six_results_and_original_intervals(monkeypatch, tmp_path):
    import json

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from validation.spatial_shell.cup_station_plot import render
    from validation.spatial_shell.cup_stations import MEAN

    pairs = json.loads((root/"evidence/contact/cup-stations-055.json").read_text())
    assert [p["quarter_n"] for p in pairs] == [28, 42, 70]
    for pair in pairs:
        for key in ("directional", "normal"):
            run = pair[key]
            gauges = run["draw_in_mm"]
            assert set(gauges) == {"Dx", "Dy", "Dd"}
            assert run["quarter_cells"] == pair["quarter_n"]**2
            assert all(g["inside"] for g in gauges.values()) == (
                key == "normal" and pair["quarter_n"] in (42, 70))
            for k, g in gauges.items():
                lo, hi = cup["EXPERIMENT"][k]
                assert g["experiment"] == [lo, hi]
                assert g["inside"] == (lo <= g["value"] <= hi)
                assert run["stations"]["40"]["projection_mm"][k] == pytest.approx(g["value"])
            for stroke, reference in MEAN.items():
                station = run["stations"][str(stroke)]
                np.testing.assert_allclose(np.array(station["radial_mm"])-reference,
                                           station["radial_minus_mean_mm"], atol=1e-12)
    pairs[0]["directional"]["draw_in_mm"]["Dx"]["value"] = 35.
    with pytest.raises(ValueError, match="clip"):
        render(pairs, tmp_path/"bad.png")


@pytest.mark.parametrize("station", [12., 15.])
def test_editable_cup_station_controls_both_sides_of_restart(station, monkeypatch):
    case = Path(__file__).resolve().parents[1] / "examples/numisheet93_square_cup/case.py"
    stages = runpy.run_path(str(case))["loading_stages"]
    monkeypatch.setitem(stages.__globals__, "STATION_MM", station)
    before = stages(station, None)
    after = stages(None, Path("saved.json"))
    assert before + after == stages(None, None)
    assert before[-1][0] == f"draw{station:g}"
    assert sum(s[1] for s in before) == 1. + station
    assert sum(s[1] for s in after) == 40. - station
    with pytest.raises(ValueError, match="Stop at"):
        stages(station, Path("saved.json"))
    if station != 15.:
        with pytest.raises(ValueError, match="Stop at"):
            stages(15., None)
