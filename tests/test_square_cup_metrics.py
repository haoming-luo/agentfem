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
