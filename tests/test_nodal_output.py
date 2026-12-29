# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Nodal field models carry units, component order and geometry identity."""

from dataclasses import replace
from pathlib import Path
import runpy

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, learning, mesh, results

REQ = {"load": np.array([2.0])}


@pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="Serial fixed training layout")
def test_heat_seed_on_remesh_and_new_topology():
    pytest.importorskip("gmsh")
    pytest.importorskip("petsc4py")
    path = Path(__file__).resolve().parents[1] / "examples" / "nodal_field_start.py"
    result = runpy.run_path(str(path))["run"]()
    rows = result.metadata["cases"]
    assert [row["case"] for row in rows] == ["fixed", "remesh", "perforated"]
    assert len({row["request_id"] for row in rows}) == 3
    assert len({row["seed_request_id"] for row in rows}) == 1
    for row in rows:
        assert row["source"] == "finite_element"
        for key in ("cold", "seeded"):
            run = row[key]
            results.audit_linear_solve(
                run,
                solver={"ksp_type": "cg", "max_it": 2000, "rtol": 1e-10, "atol": 1e-12},
                source=None if key == "cold" else result.metadata["model_id"],
            )
            assert run["accepted"]
            assert run["attempts"][-1]["final_residual"] <= run["threshold"]
        assert row["relative"]["final_vs_cold"] < 1e-7
        assert row["relative"]["imbalance"] < 1e-7
    assert rows[1]["relative"]["seed_vs_exact"] < 1e-7
    assert rows[2]["direct_eligibility"] == "outside_topology"
    assert rows[2]["relative"]["seed_vs_cold"] > 1e-3
    assert 0.89 < rows[2]["area_m2"] < 0.91


def setup(*, width=1.0, vector=True, comm=MPI.COMM_SELF):
    domain = mesh.rectangle(
        (0.0, 0.0), (width, 1.0), (4, 3), cell_type="triangle", comm=comm
    )
    field = fields.displacement(domain) if vector else fields.temperature(domain)
    if vector:
        field.value.interpolate(lambda x: np.stack([2 * x[0], 3 * x[1]]))
        return field, learning.nodal_output(
            field, name="u", unit="m", coordinate_unit="m", components=("x", "y")
        )
    field.value.interpolate(lambda x: 2 + x[1])
    return field, learning.nodal_output(field, name="T", unit="K", coordinate_unit="m")


def bind(encoding, callback):
    problem = learning.FieldSignature(
        layout="plate",
        inputs=(learning.FieldEncoding("load", "input", "Pa", shape=()),),
        outputs=(encoding,),
    )
    restored = learning.FieldSignature.from_summary(problem.summary())
    return problem.bind(callback, revision="local:1", signature=restored)


@pytest.mark.parametrize("vector", [True, False])
def test_serial_snapshot_prediction_and_independent_transfer(vector):
    source, bridge = setup(vector=vector)
    original = source.value.x.array.copy()
    sample = bridge.sample()
    assert sample.shape == (2 if vector else 1, 20)
    source.value.x.array[:] = -5.0
    code = bridge.encoding
    model = bind(code, lambda q: {code.name: sample[None] * q["load"][:, None, None]})
    result = bridge.predict(model, REQ, domain=lambda q: q["load"][0] < 4)
    assert result.function_space is source.space
    np.testing.assert_allclose(result.x.array, original * 2)
    np.testing.assert_array_equal(source.value.x.array, -5.0)
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (3, 7), cell_type="triangle", comm=MPI.COMM_SELF
    )
    target = (fields.displacement if vector else fields.temperature)(domain)
    plan = fields.nodal_transfer(result, target=target)
    assert plan.summary()["source_layout"] == code.metadata["nodal_layout"]
    dest = learning.nodal_output(
        target,
        name=code.name,
        unit=code.unit,
        coordinate_unit="m",
        components=code.components,
    )
    assert plan.summary()["target_layout"] == dest.encoding.metadata["nodal_layout"]
    out = plan.apply()
    xy = target.space.tabulate_dof_coordinates()
    goal = (
        np.column_stack([4 * xy[:, 0], 6 * xy[:, 1]]).ravel()
        if vector
        else 4 + 2 * xy[:, 1]
    )
    np.testing.assert_allclose(out.x.array, goal, atol=1e-12)


@pytest.mark.parametrize(
    "kind", ["order", "unit", "wrong_geometry", "position", "role", "changed"]
)
def test_refuse_bad_contract_before_call(kind):
    source, bridge = setup()
    e = bridge.encoding
    if kind == "order":
        e = replace(e, components=("y", "x"))
    if kind == "unit":
        e = replace(e, unit="mm")
    if kind == "wrong_geometry":
        e = setup(width=1.01)[1].encoding
    if kind == "position":
        e = replace(e, metadata={**e.metadata, "location": "cell"})
    if kind == "role":
        e = replace(e, representation="point_samples")
    model = bind(e, lambda _: pytest.fail("Incompatible model was called"))
    if kind == "changed":
        source.space.mesh.geometry.x[0, 1] += 0.1
    with pytest.raises(ValueError, match="layout"):
        bridge.predict(model, REQ, domain=lambda q: True)


def test_no_live_inference_from_replay_or_ood():
    source, bridge = setup()
    model = bind(
        bridge.encoding, lambda q: pytest.fail("Out-of-range model was called")
    )
    with pytest.raises(learning.OutOfDomainError):
        bridge.predict(model, REQ, domain=lambda _: False)
    with pytest.raises(TypeError, match="boolean"):
        bridge.predict(model, REQ, domain=lambda _: 1)
    requests = {"load": np.array([2.0, 3.0])}
    with pytest.raises(ValueError, match="one case"):
        bridge.predict(model, requests, domain=lambda _: True)
    valid = bind(
        bridge.encoding,
        lambda q: {"u": np.ones((len(q["load"]), *bridge.encoding.shape))},
    )
    table = valid.submit(requests)
    replay = valid.signature.bind_submission(
        table, expected_fingerprint=table.fingerprint
    )
    with pytest.raises(ValueError, match="Submitted"):
        bridge.predict(replay, REQ, domain=lambda _: True)


def test_no_silent_loss_of_imaginary_or_nonfinite_values():
    source, bridge = setup()
    original = source.value.x.array.copy()
    for value in (1j, np.nan):
        model = bind(bridge.encoding, lambda q, v=value: {"u": np.full((1, 2, 20), v)})
        with pytest.raises(ValueError):
            bridge.predict(model, REQ, domain=lambda _: True)
        np.testing.assert_array_equal(source.value.x.array, original)
    source.value.x.array[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bridge.sample()


def test_unlabelled_vector_and_stale_layout_rejected():
    source, bridge = setup()
    with pytest.raises(ValueError, match="component"):
        learning.nodal_output(source, name="u", unit="m", coordinate_unit="m")
    bridge.encoding.metadata["coordinate_unit"] = "inch"
    with pytest.raises(ValueError, match="changed"):
        bridge.sample()


def test_distributed_layout_not_claimed():
    if MPI.COMM_WORLD.size == 1:
        pytest.skip("requires more than one rank")
    with pytest.raises(NotImplementedError, match="partition contract"):
        setup(comm=MPI.COMM_WORLD)
