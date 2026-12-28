# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public example publishes co-located state and independently readable output."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np

from agentfem import project, results


def test_public_creep_heat_example(monkeypatch, tmp_path):
    published = []
    run = SimpleNamespace(artifact=lambda name: tmp_path / name, publish=published.append)
    monkeypatch.setattr(project, "current_run", lambda: run)
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               "examples/creep_heat_feedback/case.py"))
    result = module["main"]()
    assert published == [result]
    reference = result.metadata["numerical_reference"]
    np.testing.assert_allclose(reference["temperature_kelvin"], 404.83211976983273,
                               rtol=0., atol=1.e-10)
    np.testing.assert_allclose(module["adiabatic_rise"](400., 0., 4.5), 4.5)
    assert reference["temperature_rise_relative_error"] < reference["limit"]
    temperatures = result.histories["center.TEMP"]
    stresses = result.histories["center.S"]
    heat = result.histories["generated_heat_increment"]
    storage = result.histories["thermal_storage_increment"]
    np.testing.assert_array_equal(temperatures.abscissa, stresses.abscissa)
    np.testing.assert_array_equal(temperatures.abscissa, heat.abscissa)
    np.testing.assert_allclose(heat.values, storage.values, rtol=1.e-8, atol=0.)
    assert temperatures.unit == "K" and heat.unit == storage.unit == "J"
    frame = results.read_visualization_frame(tmp_path / "results.xdmf")
    assert frame.n_cells == 1
    temperature_name = results.field_variable("TEMP").name
    assert {"U", temperature_name} <= set(frame.point_data)
    assert {"S_CELL", "CE_CELL", "CREEP_HEAT_POWER_CELL"} <= set(frame.cell_data)
    warped = frame.warp_by_vector("U")
    np.testing.assert_array_equal(warped.cell_data["CREEP_HEAT_POWER_CELL"],
                                  frame.cell_data["CREEP_HEAT_POWER_CELL"])
    np.testing.assert_allclose(warped.points, frame.points+frame.point_data["U"])


def test_public_reversible_heat_example(monkeypatch, tmp_path):
    published = []
    run = SimpleNamespace(artifact=lambda name: tmp_path / name, publish=published.append)
    monkeypatch.setattr(project, "current_run", lambda: run)
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               "examples/reversible_creep_heat/case.py"))
    result = module["main"]()
    assert published == [result]
    reference = result.metadata["numerical_reference"]
    assert max(reference["relative_errors"].values()) < reference["relative_error_limit"]
    irreversible = result.histories["generated_heat_increment"]
    reversible = result.histories["reversible_heat_increment"]
    storage = result.histories["thermal_storage_increment"]
    np.testing.assert_array_equal(irreversible.abscissa, reversible.abscissa)
    np.testing.assert_allclose(irreversible.values+reversible.values, storage.values,
                               rtol=1.e-8, atol=1.e-8)
    assert irreversible.unit == reversible.unit == storage.unit == "J"
    frame = results.read_visualization_frame(tmp_path / "results.xdmf")
    warped = frame.warp_by_vector("U")
    for name in ("S_CELL", "CREEP_HEAT_POWER_CELL", "REVERSIBLE_HEAT_POWER_CELL"):
        np.testing.assert_array_equal(warped.cell_data[name], frame.cell_data[name])
    np.testing.assert_allclose(warped.points, frame.points+frame.point_data["U"])
