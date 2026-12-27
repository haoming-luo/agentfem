# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural regressions use public projects and independent reference mechanics."""

from pathlib import Path
import runpy
import numpy as np
from agentfem import constitutive

ROOT = Path(__file__).resolve().parents[1]


def test_imperfect_column_reaction_and_increment_independence():
    solve = runpy.run_path(str(ROOT / "examples/geometric_elastic_column/case.py"))[
        "solve_column"
    ]
    tips = []
    for increment in (0.05, 0.025):
        _, curve, _ = solve(nx=40, ny=2, increment=increment)
        load = np.asarray(curve["load_N"])
        reaction = np.asarray(curve["support_reaction_N"])
        np.testing.assert_allclose(reaction, load, atol=1e-4, rtol=1e-6)
        tips.append(float(curve["added_tip_displacement_mm"][-1]))
    assert 11 < tips[0] < 13
    np.testing.assert_allclose(tips[0], tips[1], rtol=1e-5)


def test_large_rotation_cantilever_against_independent_elastica():
    solve = runpy.run_path(str(ROOT / "examples/geometric_elastic_cantilever/case.py"))[
        "solve_cantilever"
    ]
    reference = runpy.run_path(
        str(ROOT / "validation/geometric_elasticity/run_elastica.py")
    )["reference"]
    _, curve = solve(nx=40, alpha=4.0)
    ref = reference(4.0)
    assert ref["angle"] > 1.0
    np.testing.assert_allclose(curve["tip_y_over_L"][-1], ref["y"], rtol=1e-3)
    np.testing.assert_allclose(curve["tip_x_over_L"][-1], ref["x"], rtol=1e-3)


def test_stvk_arch_crosses_limit_point():
    solve = runpy.run_path(str(ROOT / "examples/shallow_arch_arc_length/case.py"))[
        "solve_arch"
    ]
    result, displacement, load = solve(
        nx=32,
        arc_size=0.04,
        increments=80,
        material=constitutive.saint_venant_kirchhoff(young=1000, poisson=0.0),
    )
    assert np.max(load) > 0.19
    assert np.any(np.diff(load) < 0)
    assert -displacement[-1] > 0.3
    assert np.max(result.quantity("equilibrium_residuals")) < 1e-6


def test_editable_beam_height_reaches_loaded_edge_and_reference(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from dolfinx.mesh import entities_to_geometry
    from agentfem import mesh, project

    original = mesh.boundary
    measured = {}
    def read_edge(domain, *args, **kwargs):
        edge = original(domain, *args, **kwargs)
        if edge.name in ("free_end", "compression"):
            nodes = entities_to_geometry(domain, 1, edge.facets)
            xy = domain.geometry.x[nodes, :2]
            measured[edge.name] = (np.min(xy[:, :, 1]), np.max(xy[:, :, 1]),
                                   np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1).sum())
        return edge

    monkeypatch.setattr(mesh, "boundary", read_edge)
    monkeypatch.setattr(project, "current_run", lambda **kw: SimpleNamespace(
        artifact=lambda name: tmp_path/name, publish=lambda result: None))
    height = 1.6
    solve = runpy.run_path(str(ROOT / "examples/geometric_elastic_cantilever/case.py"))
    _, curve = solve["solve_cantilever"](nx=16, ny=2, height=height, alpha=.15, increment=.25)
    column = runpy.run_path(str(ROOT / "examples/linear_buckling_column/case.py"))
    result = column["main"](height=height)
    for edge in ("free_end", "compression"):
        np.testing.assert_allclose(measured[edge], [-.8, .8, 1.6], rtol=1e-12)
    np.testing.assert_allclose(abs(curve["support_reaction_per_thickness"][-1]),
                               .15*1e6*height**3/(12*100**2), rtol=1e-7)
    np.testing.assert_allclose(result.quantity("euler_reference_stress"),
                               np.pi**2*1000*height**2/(48*20**2))
