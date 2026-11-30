# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole-path correctness screen for the isolated scalar-root experiment.

Not a runtime option. Keep the current public update's validation by evaluating
it first; this deliberately redundant screen must not be used for timing.
"""

import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

from agentfem.constitutive._creep_plasticity import CreepPlasticityMaterial


def main():
    if hasattr(CreepPlasticityMaterial, "_update_coaxial"):
        raise RuntimeError("Historical prototype: run against the pre-optimization installed candidate (35ca9ef4); current comparisons retain _update_tensor in tests.")
    root = Path(__file__).resolve().parents[1]
    make = runpy.run_path(str(root / "tests/test_creep_prescribed_trial.py"))["make_step"]
    candidate = runpy.run_path(str(root / "tools/probe_coaxial_creep.py"))["scalar_update"]
    baseline = make("joint")
    baseline.solve()
    original = CreepPlasticityMaterial.update
    checked_points = 0

    def checked(self, strain, **kwargs):
        nonlocal checked_points
        expected = original(self, strain, **kwargs)
        actual = candidate(self, strain, **kwargs)
        np.testing.assert_allclose(actual.stress, expected.stress, rtol=1.e-9, atol=2.e-8)
        np.testing.assert_allclose(actual.algorithmic_tangent, expected.algorithmic_tangent,
                                   rtol=1.e-8, atol=1.e-6)
        checked_points += 1
        return actual

    with patch.object(CreepPlasticityMaterial, "update", checked):
        trial = make("joint")
        trial.solve()
    np.testing.assert_allclose(trial.solution.x.array, baseline.solution.x.array, rtol=1.e-10, atol=1.e-12)
    for name, values in baseline.state.snapshot().items():
        np.testing.assert_allclose(trial.state.snapshot()[name], values, rtol=1.e-9, atol=1.e-12,
                                   err_msg=name)
    np.testing.assert_allclose(trial.state.stress.values, baseline.state.stress.values, rtol=1.e-9, atol=2.e-8)
    np.testing.assert_allclose(trial.state.tangent.values, baseline.state.tangent.values, rtol=1.e-8, atol=1.e-6)
    assert len(trial.energy_history) == len(baseline.energy_history)
    for actual, expected in zip(trial.energy_history, baseline.energy_history, strict=True):
        for key, value in expected.as_dict().items():
            if isinstance(value, (float, int)):
                np.testing.assert_allclose(actual.as_dict()[key], value, rtol=1.e-9, atol=1.e-10,
                                           err_msg=key)
            else:
                assert actual.as_dict()[key] == value
    print(json.dumps({"fixture": "one Hex8, load/hold/reverse/hold, eight increments",
                      "checked_points": checked_points,
                      "accepted_time": trial.accepted_time,
                      "accepted_increments": len(trial.accepted_increments),
                      "status": "passed", "timing_claim": False}))


if __name__ == "__main__":
    main()
