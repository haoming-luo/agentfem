import json
import numpy as np
import pytest
from agentfem.time._nodal_inertia import diagnose_nodal_increment


def test_additive_stiffness_not_minimum_of_separate_limits():
    rows = np.full((2, 3), 4.0)
    result = diagnose_nodal_increment(
        np.ones(2),
        stiffness_rows={"body": rows, "bond": rows},
        requested_increment=1.0,
        safety_factor=1.0,
    )
    assert result["selected_increment"] == pytest.approx(1 / np.sqrt(2))
    assert result["nodes_exceeding_supplied_bound"] == 2
    assert result["controllers"][0]["contribution_demand_ratios"] == {
        "body": 1.0,
        "bond": 1.0,
    }
    assert not result["nonlinear_path_certified"]
    json.dumps(result, allow_nan=False)


def test_damping_and_zero_modes():
    k = np.zeros((2, 2))
    c = np.array([[2.0, 0.0], [0.0, 0.0]])
    result = diagnose_nodal_increment(
        np.ones(2),
        stiffness_rows={"body": k},
        damping_rows={"viscosity": c},
        requested_increment=0.5,
        safety_factor=0.8,
    )
    assert result["selected_increment"] == pytest.approx(0.8)
    assert result["unbounded_nodes"] == 1
    assert result["requested_within_supplied_bound"]
    json.dumps(result, allow_nan=False)


def test_initial_costs_reselect_component_without_rescaling_existing_mass():
    from agentfem.time import InitialMassScaling

    # h = target/safety. Node 0 needs max(h², 1.5 h); node 1 stays physical.
    policy = InitialMassScaling(target_increment=.8, reference_modulus=1.,
                                maximum_added_mass_ratio=.5)
    report = diagnose_nodal_increment(
        [1., 2.], stiffness_rows={"k": [[4., 0.], [0., 0.]]},
        damping_rows={"c": [[0., 3.], [0., 0.]]},
        requested_increment=.4, initial_policy=policy)
    assert report["requested_within_supplied_bound"]
    costs = report["initial_mass_costs"]
    assert [c["target_increment"] for c in costs] == pytest.approx([.8, .88, 1., 1.2, 1.6])
    assert [c["added_mass_ratio"] for c in costs] == pytest.approx(
        [(m-1.)/3 for m in (1.5, 1.65, 1.875, 2.25, 4.)])
    assert all(c["nodes_scaled"] == 1 for c in costs)
    assert [c["exceeds_added_mass_budget"] for c in costs] == [False]*4 + [True]
    json.dumps(report, allow_nan=False)


def test_all_zero_is_explicitly_unbounded_not_certified():
    result = diagnose_nodal_increment(
        [1.0], stiffness_rows={"body": np.zeros((1, 3))}, requested_increment=1.0
    )
    assert result["selected_increment"] is None
    assert result["controllers"] == []
    assert not result["operator_coverage_certified"]
    json.dumps(result, allow_nan=False)


def test_damped_root_and_no_input_mutation():
    mass = np.array([2.0, 1.0])
    k = np.array([[3.0, 4.0], [9.0, 2.0]])
    c = np.ones_like(k)
    before = [a.copy() for a in (mass, k, c)]
    result = diagnose_nodal_increment(
        mass,
        stiffness_rows={"body": k},
        damping_rows={"damping": c},
        requested_increment=0.1,
        safety_factor=0.8,
    )
    for item in result["controllers"]:
        n, j = item["node_index"], item["component"]
        h = item["selected_increment"] / 0.8
        assert h * h * k[n, j] + 2 * h * c[n, j] == pytest.approx(4 * mass[n])
    for actual, expected in zip((mass, k, c), before):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_bad_top_count(bad):
    with pytest.raises(ValueError):
        diagnose_nodal_increment(
            [1.0],
            stiffness_rows={"k": np.ones((1, 3))},
            requested_increment=0.1,
            top_count=bad,
        )


def test_nonfinite_input_rejected():
    with pytest.raises(ValueError):
        diagnose_nodal_increment(
            [1.0],
            stiffness_rows={"k": np.full((1, 3), np.nan)},
            requested_increment=0.1,
        )


def test_roundoff_at_planned_boundary_is_not_scientific_failure_or_pass():
    result = diagnose_nodal_increment(
        [1.0],
        stiffness_rows={"k": np.full((1, 3), 4.0)},
        requested_increment=1.0,
        safety_factor=1.0,
    )
    assert result["classification"] == "roundoff_boundary"
    assert result["roundoff_boundary_nodes"] == 1
    assert result["nodes_above_roundoff_band"] == 0
    assert not result["nonlinear_path_certified"]


def test_strict_excess_and_roundoff_have_distinct_counts():
    result = diagnose_nodal_increment(
        [1., 1.], stiffness_rows={"body": [[np.nextafter(4., 5.), 0.], [5., 0.]]},
        requested_increment=1., safety_factor=1.)
    assert result["nodes_exceeding_supplied_bound"] == 2
    assert result["nodes_above_roundoff_band"] == 1
    assert result["roundoff_boundary_nodes"] == 1
