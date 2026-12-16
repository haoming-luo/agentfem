# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Named material data and increment-indexed path continuation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import amplitudes, constitutive, materials, procedures, solvers


def test_named_table_preserves_units_order_and_material_history(tmp_path):
    path = tmp_path / "steel.csv"
    path.write_text('\ufeffnote, stress_MPa ,ep\r\n"a,b",170,0\r\n\r\nc,200,.2\r\n')
    strain, stress = materials.read_table(path, "ep", "stress_MPa")
    assert strain == (0., .2) and stress == (170., 200.)
    assert constitutive.TabulatedIsotropicHardening(strain, stress).value(.1) == pytest.approx(185.)
    with pytest.raises(ValueError, match="stress_Pa"):
        materials.read_table(path, "stress_Pa")
    with pytest.raises(ValueError, match="distinct"):
        materials.read_table(path, "ep", "ep")
    path.write_text("temperature,seconds\n300,0\n200,1\n300,2\n")
    assert materials.read_table(path, "temperature") == ((300., 200., 300.),)


@pytest.mark.parametrize("text, message", [
    ("ep, ep\n0,1", "unique"),
    ("ep,y\n0", "expected 2"),
    ("ep,y\n0,1,2", "expected 2"),
    ("ep,y\n", "no material data"),
    ("ep,y\n0,nan", ":2: y"),
    ("ep,y\n0,1\n.1,inf", ":3: y"),
    ("ep,y\n0,", ":2: y"),
    ('ep,y\n0,"1', "invalid material CSV"),
])
def test_reject_bad_material_input(tmp_path, text, message):
    path = tmp_path / "curve.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        materials.read_table(path, "ep", "y")


def test_hill_table_matches_legacy_reader():
    path = Path(__file__).resolve().parents[1] / "examples/numisheet93_draw_bend/steel.csv"
    columns = materials.read_table(path, "plastic_strain", "yield_stress_MPa")
    np.testing.assert_array_equal(columns, np.loadtxt(path, delimiter=",", skiprows=1).T)


def test_uniform_continuation_binds_terminal_stage_without_advancing():
    target = SimpleNamespace(accepted_time=7.)
    stage = SimpleNamespace(name="compress")
    bindings, solved = [], []

    def bind(**options):
        bindings.append(options)
        def solve(*, accepted):
            for i in range(options["incrementation"].increments):
                target.accepted_time += 1
                accepted(target, (i+1)/options["duration"])
        return SimpleNamespace(solve=solve)

    model = SimpleNamespace(step=bind)
    path = amplitudes.UniformPath(start=7., extent=2., increment=.5)
    plan = procedures.NonlinearStaticPlan(model, target, solvers.NonlinearSolverOptions(),
                                         amplitude=amplitudes.constant(1.))

    def record(state, fraction):
        solved.append(path.travel(state.accepted_time))

    plan.advance_uniform(stage, path, until=1.5, accepted=record)
    for stop in (.5, 1.5, 1.6, 3.):
        with pytest.raises(ValueError):
            plan.advance_uniform(stage, path, until=stop, accepted=record)
    assert len(bindings) == 1
    plan.advance_uniform(stage, path, accepted=record)
    plan.advance_uniform(stage, path, accepted=record)
    assert solved == [.5, 1., 1.5, 2.]
    assert [b["duration"] for b in bindings] == [3, 1, 4]
    assert target.accepted_time == path.end
    varying = procedures.NonlinearStaticPlan(model, target, solvers.NonlinearSolverOptions(),
                                            amplitude=amplitudes.ramp(0., 1.))
    with pytest.raises(ValueError, match="constant"):
        varying.advance_uniform(stage, path)
