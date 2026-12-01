# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the fixed SI thermal-creep fixture, including roundoff at zero stress."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(baseline, candidate, *, strict_state=False):
    left = json.loads(baseline.read_text())
    right = json.loads(candidate.read_text())
    assert left["cells"] == right["cells"] and left["increments"] == right["increments"]
    assert left["cells"] > 0 and left["increments"] > 0
    report = {"baseline": left["kernel_sha256"], "candidate": right["kernel_sha256"],
              "fields": {}, "histories": {}}
    # This fixture is fixed in profile_thermal_creep.make_step: E=2e11 Pa,
    # nu=.3, initial axial strain=.0005. Constitutive cancellation in normal
    # stresses operates at an elastic stiffness/strain scale, not at the
    # near-zero residual component itself. 32 elementary roundoff units is
    # an a-priori operation bound, independently of the observed difference.
    eps = np.finfo(float).eps
    stiffness_scale = 2.e11/(1.-2.*.3)
    stress_roundoff = 32.*eps*stiffness_scale*.0005
    tangent_roundoff = 32.*eps*stiffness_scale
    gates = {"u": (1.e-9, 1.e-12), "temperature": (0., 1.e-8),
             "stress": (1.e-9, stress_roundoff), "tangent": (1.e-8, tangent_roundoff),
             "creep": (1.e-9, 1.e-12), "ceeq": (1.e-9, 1.e-12)}
    with np.load(baseline.with_suffix(".npz")) as a, np.load(candidate.with_suffix(".npz")) as b:
        assert set(a.files) == set(b.files)
        for field, (rtol, atol) in gates.items():
            maximum, normalized = 0., 0.
            keys = [key for key in a.files if key.startswith(field+"_")]
            assert len(keys) == left["increments"]
            for key in keys:
                left_values, right_values = a[key], b[key]
                assert left_values.shape == right_values.shape, key
                assert left_values.size and right_values.size, key
                assert np.isfinite(left_values).all() and np.isfinite(right_values).all(), key
                np.testing.assert_allclose(right_values, left_values, rtol=rtol, atol=atol, err_msg=key)
                if strict_state and field in ("u", "temperature", "creep", "ceeq"):
                    # Additional gates must never replace the absolute thermal
                    # bound: at 400 K a relative gate alone would relax it.
                    np.testing.assert_allclose(right_values, left_values, rtol=1.e-10,
                                               atol=1.e-12, err_msg=key)
                delta = float(np.max(abs(right_values-left_values), initial=0.))
                scale = float(np.max(abs(left_values), initial=0.))
                maximum = max(maximum, delta)
                normalized = max(normalized, delta/max(scale, np.finfo(float).tiny))
            # In addition to componentwise roundoff allowance, retain a very
            # strict tensor-scale identity check; do not admit physical drift.
            if field in ("stress", "tangent"):
                assert normalized < 1.e-12, (field, normalized)
            report["fields"][field] = {"maximum_absolute_difference": maximum,
                "maximum_frame_normalized_difference": normalized,
                "relative_tolerance": rtol, "absolute_tolerance": atol}
    for label in ("heat_history", "energy_history"):
        assert len(left[label]) == len(right[label]) == left["increments"], label
        differences = {}
        for a, b in zip(left[label], right[label], strict=True):
            assert a.keys() == b.keys()
            for name, value in a.items():
                if isinstance(value, (float, int)):
                    assert np.isfinite(value) and np.isfinite(b[name]), label+"."+name
                    np.testing.assert_allclose(b[name], value, rtol=1.e-8, atol=1.e-8,
                                               err_msg=label+"."+name)
                    differences[name] = max(differences.get(name, 0.), abs(b[name]-value))
                else:
                    assert b[name] == value
        report["histories"][label] = differences
    assert len(left["accepted_increments"]) == len(right["accepted_increments"]) == left["increments"]
    for a, b in zip(left["accepted_increments"], right["accepted_increments"], strict=True):
        assert a["converged"] and b["converged"]
        for key in ("start_time", "end_time", "converged", "increment", "attempt", "iterations"):
            assert a[key] == b[key], key
        assert a["residual_norm"] < 1.e-6 and b["residual_norm"] < 1.e-6
    if strict_state:
        report["strict_state"] = {"passed": True, "relative_tolerance": 1.e-10,
                                  "absolute_tolerance": 1.e-12}
    report["passed"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-state", action="store_true",
                        help="Apply additional state gates without relaxing the original bounds.")
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, strict_state=args.strict_state)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))
