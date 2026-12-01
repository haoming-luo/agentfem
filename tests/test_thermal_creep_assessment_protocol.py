# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reject invalid comparison identities before applying numerical gates."""
from copy import deepcopy

import pytest

from tools.assess_thermal_creep_sphere import validate_runs


def records():
    fine = {"duration_hour": 1.e10, "quadrature_degree": 4,
            "radial_cells": 16, "angular_cells": 16,
            "creep_strain_error_tolerance": 1.e-5,
            "history": {"time_hour": [1., 1.e10],
                        "elastic_energy_N_mm": [2., 3.],
                        "creep_dissipation_N_mm": [1., 4.]}}
    result = {name: deepcopy(fine) for name in ("coarse", "fine", "tight", "angular", "confirmation")}
    result["coarse"]["radial_cells"] = 12
    result["tight"]["creep_strain_error_tolerance"] = 5.e-6
    result["angular"]["angular_cells"] = 24
    return result


def test_independent_completed_refinements_are_admitted():
    validate_runs(records())


def test_missing_tolerance_is_not_assumed_from_current_defaults():
    rows = records()
    del rows["fine"]["creep_strain_error_tolerance"]
    with pytest.raises(ValueError, match="missing protocol fields"):
        validate_runs(rows)


@pytest.mark.parametrize("name", ["coarse", "tight", "angular"])
def test_reusing_fine_run_is_not_refinement(name):
    rows = records()
    rows[name] = deepcopy(rows["fine"])
    with pytest.raises(ValueError, match="strictly"):
        validate_runs(rows)


@pytest.mark.parametrize("key,value", [
    ("duration_hour", 1000.), ("quadrature_degree", 2),
    ("angular_cells", 8), ("creep_strain_error_tolerance", float("nan")),
])
def test_unrelated_or_invalid_protocol_change_is_rejected(key, value):
    rows = records()
    rows["coarse"][key] = value
    with pytest.raises(ValueError):
        validate_runs(rows)


@pytest.mark.parametrize("key,values", [
    ("time_hour", [1., 2.]), ("time_hour", [1.e10, 1.]),
    ("elastic_energy_N_mm", [1.]),
    ("creep_dissipation_N_mm", [1., float("nan")]),
])
def test_incomplete_or_corrupt_histories_are_rejected(key, values):
    rows = records()
    rows["fine"]["history"][key] = values
    with pytest.raises(ValueError):
        validate_runs(rows)
