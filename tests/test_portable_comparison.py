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
