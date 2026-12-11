# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The project, not the name of a benchmark, determines the solve."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1] / "examples/numisheet93_draw_bend"


def test_model_identity_follows_physics_not_install_path(tmp_path):
    model = run_path(str(PROJECT / "case.py"))["build_model"](PROJECT)
    table = tmp_path / "other-steel.csv"
    table.write_bytes(model.material.hardening_table.read_bytes())
    other = replace(model, material=replace(model.material, hardening_table=table))
    identity, strain, stress = model.inputs()
    assert other.inputs()[0] == identity
    assert replace(model, clamp=replace(model.clamp, force=150.)).inputs()[0] != identity
    assert replace(model, contact=replace(model.contact, friction=0.1)).inputs()[0] != identity
    np.savetxt(table, np.c_[strain, stress*1.1], delimiter=",", comments="",
               header="plastic_strain,yield_stress_MPa")
    key, _, updated = other.inputs()
    assert key != identity
    np.testing.assert_allclose(updated, stress*1.1)


def test_declared_tools_have_zero_preload_at_flat_blank():
    import ufl
    model = run_path(str(PROJECT / "case.py"))["build_model"](PROJECT)
    x, z = map(ufl.as_ufl, (55., 0.))
    for tool in (model.die, model.holder):
        assert float(tool.gap(x, z, 0.)) == pytest.approx(model.contact.clearance)
    with pytest.raises(ValueError, match="divide"):
        replace(model, draw=replace(model.draw, increment=.33)).inputs()
