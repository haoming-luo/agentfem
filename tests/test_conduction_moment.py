# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A passing CEA point check need not imply a correct first moment."""
import json

import numpy as np
import pytest

from validation.cast3m.conduction.case import solid
from validation.cast3m.diagnostics.ther3.moment import audit, balance
from validation.portability.thermal_reference import probe


def test_first_moment_separates_volume_jumps_and_the_convection_skin(tmp_path):
    points = solid(False)[0]
    records = []
    for name, t, row in probe(points, "full"):
        np.savetxt(tmp_path / f"{name}.csv", np.column_stack((points, t)),
                   header="x,y,z,T_C", delimiter=",")
        records.append(dict(name=name + "_power", unit="W", value=row["power_W"]))
    manifest = tmp_path / "result.json"
    manifest.write_text(json.dumps(dict(quantity_records=records)), encoding="utf-8")
    rows = audit(tmp_path)
    np.testing.assert_allclose(
        [rows["flux"]["jump_K"], rows["source"]["jump_K"],
         rows["SURF_convection"]["volume_top_C"], rows["SURF_convection"]["skin_C"]],
        [.002977634634, .000658502639, 99.999835895181, 100.249950683119],
        rtol=0., atol=1.e-9)
    np.testing.assert_allclose(rows["source"]["reaction_W"], -17.25, atol=1.e-9, rtol=0.)
    records[0]["value"] *= -1
    manifest.write_text(json.dumps(dict(quantity_records=records)), encoding="utf-8")
    with pytest.raises(AssertionError, match="base reaction"):
        audit(tmp_path)


def test_correct_power_and_f4_cannot_hide_a_wrong_temperature_elsewhere():
    points = solid(False)[0]
    _, t, row = next(item for item in probe(points, "full") if item[0] == "source")
    assert abs(t[20]/10.36 - 1) < .012
    balance("source", t, row["power_W"])
    t[23] += .001  # Perturb C4, leaving F4, base reaction and source unchanged.
    with pytest.raises(AssertionError, match="first moment"):
        balance("source", t, row["power_W"])
