# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Changing a direct backend does not change a checkpoint's physical identity."""

from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.mark.parametrize("before,after", [(None, "mumps"), ("mumps", None)])
def test_coupled_creep_checkpoint_accepts_backend_policy_change(tmp_path, before, after):
    from petsc4py import PETSc

    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("Explicit MUMPS policy requires that backend")
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "tools/profile_thermal_creep.py"))["make_step"]
    paused = make_step(2, 8, factor_solver=before)
    paused.solve(until=1.)
    checkpoint = paused.save_checkpoint(tmp_path / "accepted.npz")
    resumed = make_step(2, 8, factor_solver=after)
    resumed.load_checkpoint(checkpoint)
    assert resumed.accepted_time == 1.
    assert resumed.solver_options.linear_solver.factor_solver_type == after
    resumed.solve()
    whole = make_step(2, 8, factor_solver=after)
    whole.solve()

    for actual, expected in (
        (resumed.solution.x.array, whole.solution.x.array),
        (resumed.temperature.value.x.array, whole.temperature.value.x.array),
        (resumed.state.creep_strain.values, whole.state.creep_strain.values),
        (resumed.state.equivalent_creep_strain.values, whole.state.equivalent_creep_strain.values),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(resumed.state.stress.values, whole.state.stress.values,
                               rtol=1.e-10, atol=1.e-5)
    assert resumed.accepted_time == whole.accepted_time == 2.
    assert len(resumed.accepted_increments) == len(whole.accepted_increments) == 8
    assert len(resumed._heat_coupling.history) == len(whole._heat_coupling.history) == 8
    for actual, expected in zip(resumed._heat_coupling.history, whole._heat_coupling.history, strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, (float, int)):
                assert actual[key] == pytest.approx(value, rel=1.e-8, abs=1.e-8), key
            else:
                assert actual[key] == value
