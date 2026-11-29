# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The user-facing example retains co-located histories and usable fields."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import project, results


def test_example_publishes_verified_same_point_life_and_fields(monkeypatch, tmp_path):
    published = []
    run = SimpleNamespace(artifact=lambda name: tmp_path / name, publish=published.append)
    monkeypatch.setattr(project, "current_run", lambda: run)
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               "examples/thermal_creep_life/case.py"))
    result = module["main"]()
    assert published == [result]
    evidence = result.metadata["life_verification"]
    assert set(evidence["points"]) == {"point_0", "point_15"}
    for name, record in evidence["points"].items():
        assert max(record["relative_errors"].values()) < .05
        stress = result.histories[f"{name}.S"]
        temperature = result.histories[f"{name}.TEMP"]
        strain = result.histories[f"{name}.CE"]
        np.testing.assert_array_equal(stress.abscissa, temperature.abscissa)
        np.testing.assert_array_equal(stress.abscissa, strain.abscissa)
        assert len(stress.abscissa) == 128
        assert stress.abscissa_unit == "s"
        assert temperature.unit == "K"
    assert result.metadata["field_output"]["frame_times"] == [2.]
    pytest.importorskip("pyvista")
    grid = results.read_visualization_frame(tmp_path / "results.xdmf")
    assert grid.n_cells == 16
    assert {"U", results.field_variable("TEMP").name} <= set(grid.point_data)
    assert {"S_CELL", "CE_CELL"} <= set(grid.cell_data)
    warped = grid.warp_by_vector("U")
    np.testing.assert_array_equal(warped.cell_data["S_CELL"], grid.cell_data["S_CELL"])
