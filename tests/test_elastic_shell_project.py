# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public shell route: physical loads, mixed supports and independent checks."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, loads, mesh, models, operators, results, studies, units
from agentfem.step_providers import StepCapabilityError


def setup_panel(*, cell="quadrilateral", thickness=2., assumption="shell"):
    panel = mesh.mapped_grid(axes=(np.linspace(0, 100., 21), np.linspace(0, 20., 5)),
        mapping=lambda xy: np.vstack((xy, 0*xy[0])), cell_type=cell, comm=MPI.COMM_SELF)
    edges = mesh.partition_boundaries(panel, root=lambda x: np.isclose(x[0], 0.),
                                      tip=lambda x: np.isclose(x[0], 100.))
    model = models.create(study=studies.static_solid(dimension=3, assumption=assumption),
                          mesh=panel, units=units.consistent(length="mm", force="N", time="s"))
    target = model.field(fields.shell(panel))
    op = operators.linear_shell_operator(target.trial, target.test,
                                         young=200_000., poisson=0., thickness=thickness)
    return model, target, op, edges


@pytest.mark.parametrize("moment,t", [(20., 2.), (-20., 2.), (20., 4.)])
def test_pure_moment_and_saved_layers(tmp_path, moment, t):
    pytest.importorskip("pyvista")
    from agentfem import viewer

    model, target, op, edges = setup_panel(thickness=t)
    model.clamp(target, on=edges["root"])
    model.load(loads.shell_edge_moment((0., moment, 0.), on=edges["tip"]))
    assert models.step_capability(model, target=target, options={"K": op})["ready"]
    result = model.step(target=target, K=op).solve_result(
        output=tmp_path/"fields.xdmf", strict_output=True,
        field_variables=("SF", "SM", "SQ", "S_SP1", "S_SP2", "S_SP3"))
    grid = results.read_visualization_frame(tmp_path/"fields.xdmf")
    x = grid.points[:, 0]
    curvature = 12*moment/(200_000*t**3)
    assert grid.n_cells == 80 and grid.n_points == 105
    np.testing.assert_allclose(grid.points[:, 2], 0., atol=1.e-12)
    np.testing.assert_allclose(grid.point_data["U"][:, 2], -.5*curvature*x**2, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(grid.point_data["UR"][:, 1], curvature*x, atol=2.e-10, rtol=0.)
    for i, sign in enumerate((-1., 0., 1.), start=1):
        field = result.fields[f"S_SP{i}"]
        assert field.unit == "N/mm^2"
        assert field.processing["interpolation"] == "MITC4_Q1_Q1"
        assert field.processing["reference_offset"] == sign*t/2
        choice = ("cell", field.name, 0)
        assert viewer.component_label(grid, choice) == "XX"
        view = {"choice": choice, "reference_geometry": True, "displacement": "U", "scale": 1.}
        warped, colors = viewer.display_frame(None, 0, view, grid=grid)
        np.testing.assert_allclose(warped.points[:, 2], -.5*curvature*x**2, atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(colors, sign*6*moment/t**2, atol=2.e-7, rtol=0.)
    np.testing.assert_allclose(grid.points[:, 2], 0., atol=1.e-12)
    np.testing.assert_allclose(grid.cell_data["SM"][:, 0], moment, atol=1.e-7, rtol=0.)
    assert result.quantity("strain_energy") == pytest.approx(.5*moment*20*curvature*100, rel=1.e-8)


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_edge_traction_acts_on_translation(cell):
    model, target, op, edges = setup_panel(cell=cell)
    model.clamp(target.displacement, on=edges["root"], name="fixed")
    model.clamp(target.rotation, on=edges["root"], name="zero_rotation")
    model.traction((2., 0., 0.), on=edges["tip"])
    result = model.step(target=target, K=op).solve_result()
    # Uniform axial stress = edge force / thickness = 1 MPa.
    u = result.fields["U"].field
    x = u.function_space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(u.x.array.reshape(-1, 3)[:, 0], x/200_000, atol=1.e-12)
    np.testing.assert_allclose(result.fields["UR"].field.x.array, 0., atol=1.e-12)
    assert result.quantity("strain_energy") == pytest.approx(.01, rel=1.e-9)


def test_shell_clamp_only_fixes_the_exterior_rim():
    model, target, _, _ = setup_panel()
    rim = mesh.boundary(model.domain, lambda x: np.ones(x.shape[1], dtype=bool))
    support = model.clamp(target, on=rim)
    assert len(support.bcs) == 6
    assert all(len(bc.dof_indices()[0]) == 2*(20 + 4) for bc in support.bcs)
    other, pair, *_ = setup_panel()
    with pytest.raises(ValueError, match="shell mesh"):
        other.clamp(pair, on=rim)


def test_shell_operators_must_belong_to_the_target():
    model, target, op, edges = setup_panel()
    other, pair, other_op, _ = setup_panel()
    other.body_force((0., 0., 1.))
    with pytest.raises(StepCapabilityError, match="test field"):
        model.step(target=target, K=op, F=other.external_force(pair))
    with pytest.raises(StepCapabilityError, match="stiffness"):
        model.step(target=target, K=other_op)
    model.clamp(target, on=edges["root"])
    moment = loads.shell_edge_moment((0., 20., 0.), on=edges["tip"])
    force = model.external_force(target, load=moment)
    result = model.step(target=target, K=op, F=force).solve_result()
    assert result.quantity("strain_energy") == pytest.approx(3., rel=1.e-8)


def test_shell_rejects_incomplete_or_ambiguous_input():
    model, target, op, edges = setup_panel()
    with pytest.raises(ValueError, match="separately"):
        model.clamp(target, on=edges["root"], value=1.)
    with pytest.raises(ValueError, match="separately"):
        model.fix(target, on=edges["root"])
    for options, hint in (({}, "linear_shell_operator"), ({"K": op}, "edge moment")):
        info = models.step_capability(model, target=target, options=options)
        assert not info["supported"] and hint in str(info)
    model.body_force((0., 0., 1.))
    force = model.external_force(target)
    with pytest.raises(StepCapabilityError, match="not both"):
        model.step(target=target, K=op, F=force)
    model, target, op, edges = setup_panel(assumption="three_dimensional")
    model.body_force((0., 0., 1.))
    assert not models.step_capability(model, target=target, options={"K": op})["supported"]
