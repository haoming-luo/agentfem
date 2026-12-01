# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local power and output checks complement uniform continuum references."""

import numpy as np
import pytest

from agentfem import results
from test_creep_heat_reversible import coupled
from test_creep_heat_reversible_reference import EXPANSION, YOUNG


@pytest.mark.parametrize("cell_type", ["hexahedron", "tetrahedron"])
def test_reversible_power_uses_quadrature_local_temperature_and_stress(cell_type):
    step = coupled(8, nx=2, cell_type=cell_type,
                   temperature_value=lambda x: 400.+10.*x[0])
    initial_temperature = step.state.evaluate_scalar(step.temperature.value).copy()
    initial_strain = step.state.evaluate_strain(step._strain_evaluator)
    mechanical = initial_strain-EXPANSION*(initial_temperature-400.)[:,None,None]*np.eye(3)
    shear = YOUNG/(2.*1.3)
    lame = YOUNG*.3/(1.3*.4)
    old_stress = (2.*shear*mechanical +
                  lame*np.trace(mechanical, axis1=1, axis2=2)[:,None,None]*np.eye(3))
    dt = .02
    step.solve(until=dt)
    temperature = step.state.evaluate_scalar(step.temperature.value)
    expected = -EXPANSION*temperature*np.trace(
        step.state.stress.values-old_stress, axis1=1, axis2=2)/dt
    actual = step._heat_coupling.reversible_source.values
    assert np.ptp(expected) > 1.  # A uniform/global mean would not pass this fixture.
    np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-6)
    assert step._heat_coupling.history[-1]["heat_balance_relative"] < 1.e-8
    assert step._heat_coupling.history[-1]["free_thermal_residual_relative"] < 1.e-8


def test_standard_output_has_separate_signed_heat_fields(tmp_path):
    pytest.importorskip("pyvista")
    step = coupled(8, restrained=True, sign=-1.)
    path = tmp_path / "results.xdmf"
    result = step.solve_result(output=path, strict_output=True)
    grid = results.read_visualization_frame(path)
    assert "CREEP_HEAT_POWER_CELL" in grid.cell_data
    assert "REVERSIBLE_HEAT_POWER_CELL" in grid.cell_data
    assert np.all(grid.cell_data["CREEP_HEAT_POWER_CELL"] >= 0.)
    assert np.all(grid.cell_data["REVERSIBLE_HEAT_POWER_CELL"] < 0.)
    assert result.fields["REVERSIBLE_HEAT_POWER_CELL"].unit == "W/m^3"
    assert result.histories["reversible_heat_increment"].unit == "J"
    assert result.histories["reversible_heat_increment"].abscissa_unit == "s"
