from __future__ import annotations

import json

import numpy as np
import pytest

from agentfem import campaigns, datasets, results, verification


def _spawn_evaluate(values):
    return {"response": values["x"] ** 2}


def _spawn_evaluate_with_failure(values):
    if values["x"] == 2.0:
        raise RuntimeError("planted spawned failure")
    return {"response": values["x"]}


def _space():
    return campaigns.ParameterSpace.create(
        campaigns.RealParameter("young", 100.0, 300.0, unit="GPa"),
        campaigns.IntegerParameter("layers", 1, 4),
        campaigns.ChoiceParameter("support", ("fixed", "pinned")),
        name="design",
    )


def test_sampling_is_reproducible_valid_and_case_ids_are_stable():
    space = _space()
    first = campaigns.latin_hypercube(space, 8, seed=42)
    second = campaigns.latin_hypercube(space, 8, seed=42)

    assert first.samples == second.samples
    assert all(space.validate(sample) == sample for sample in first.samples)
    assert campaigns.case_id("beam", first.samples[0]) == campaigns.case_id(
        "beam", second.samples[0]
    )


def test_campaign_input_manifest_matches_execution_and_detects_drift(tmp_path):
    mesh = tmp_path / "mesh.txt"
    mesh.write_text("first")
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))
    campaign = campaigns.create(
        name="preflight",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=_spawn_evaluate,
        scientific_inputs={"mesh": mesh},
    )
    before = campaign.input_manifest()
    assert before["complete"]
    assert list(tmp_path.iterdir()) == [mesh]
    report = campaign.run(campaigns.random(space, 1))
    assert report.scientific_inputs["fingerprint"] == before["fingerprint"]
    mesh.write_text("second")
    assert campaign.input_manifest()["fingerprint"] != before["fingerprint"]


def test_plan_shards_are_disjoint_and_complete():
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))
    campaign = campaigns.create(
        name="shards",
        parameter_space=space,
        outputs=(datasets.Quantity("y"),),
        evaluate=lambda values: {"y": values["x"]},
    )
    plan = campaign.plan(campaigns.random(space, 9, seed=7))
    shards = [
        campaign.plan(campaigns.explicit(space, [case.parameters]))
        for case in plan.cases
    ]

    assert len({shard.cases[0].case_id for shard in shards}) == len(plan.cases)
    shard0 = plan.shard(0, 2)
    shard1 = plan.shard(1, 2)
    assert {case.case_id for case in shard0.cases}.isdisjoint(
        {case.case_id for case in shard1.cases}
    )
    assert len(shard0.cases) + len(shard1.cases) == len(plan.cases)


def test_campaign_records_failures_and_resumes_completed_cases(tmp_path):
    from unittest.mock import patch

    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))

    def evaluate(values):
        if np.isclose(values["x"], 0.5):
            raise RuntimeError("planted failure")
        return campaigns.CaseOutcome(
            outputs={"response": values["x"] ** 2},
            provenance={"solver": "unit_reference"},
        )

    campaign = campaigns.create(
        name="resume",
        parameter_space=space,
        outputs=(datasets.Quantity("response", unit="m"),),
        evaluate=evaluate,
    )
    sampling = campaigns.explicit(
        space,
        ({"x": 0.0}, {"x": 0.5}, {"x": 1.0}),
    )
    # Observe execution outside the evaluator: its captured values are scientific inputs.
    with patch.object(campaign, "_run_case", wraps=campaign._run_case) as calls:
        first = campaign.run(sampling, output_directory=tmp_path)
        second = campaign.run(sampling, output_directory=tmp_path)

    assert first.completed == 2
    assert first.failed == 1
    assert second.completed == 2
    assert second.failed == 1
    assert calls.call_count == 4
    assert sum(record.reused for record in second.records) == 2
    assert second.dataset is not None
    assert len(second.dataset.samples) == 2
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["failed"] == 1

    with pytest.raises(RuntimeError, match="failed case"):
        second.require_dataset()
    accepted = second.require_dataset(allow_partial=True)
    assert len(accepted.samples) == 2
    decision = accepted.metadata["partial_campaign_acceptance"]
    assert decision["accepted"] is True
    assert decision["failed_case_count"] == 1
    assert len(decision["failed_case_ids"]) == 1


def test_campaign_audit_hashes_artifacts_and_corruption_invalidates_resume(tmp_path):
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))
    artifact = tmp_path / "field-data.bin"
    calls = {"count": 0}

    def evaluate(values):
        calls["count"] += 1
        artifact.write_bytes(f"case-{calls['count']}".encode("utf-8"))
        return campaigns.CaseOutcome(
            outputs={"response": values["x"]},
            artifacts={"field_data": str(artifact)},
        )

    campaign = campaigns.create(
        name="artifact_audit",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=evaluate,
    )
    sampling = campaigns.explicit(space, ({"x": 0.25},))
    first = campaign.run(sampling, output_directory=tmp_path / "campaign")

    assert first.audit()["acceptable"] is True
    assert (tmp_path / "campaign" / "audit.json").is_file()

    artifact.write_bytes(b"tampered")
    assert first.audit()["acceptable"] is False
    second = campaign.run(sampling, output_directory=tmp_path / "campaign")

    assert calls["count"] == 2
    assert second.records[0].reused is False
    assert second.audit()["acceptable"] is True


def test_interrupted_sample_publication_preserves_last_record(tmp_path, monkeypatch):
    from pathlib import Path
    from agentfem.campaigns.core import _write_json

    path = tmp_path / "cases" / "sample.json"
    _write_json(path, {"response": 3.})
    original = path.read_bytes()
    other = path.with_suffix(".json.tmp")
    other.write_text("unrelated")

    def interrupt(self, dest):
        assert dest == path and self != other
        raise OSError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            _write_json(path, {"response": 4.})
    assert path.read_bytes() == original and other.read_text() == "unrelated"
    assert set(path.parent.iterdir()) == {other, path}


def test_unverified_artifact_does_not_reuse_or_invalidate_other_samples(tmp_path, monkeypatch):
    import socket

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("Unexpected connection"))
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0, 1))

    def evaluate(values):
        artifacts = {} if values["x"] == 0 else {"data": "https://example.invalid/field.h5"}
        return campaigns.CaseOutcome(outputs={"response": values["x"]}, artifacts=artifacts)

    study = campaigns.create(name="remote_data", parameter_space=space,
                             outputs=(datasets.Quantity("response"),), evaluate=evaluate)
    plan = campaigns.explicit(space, ({"x": 0.}, {"x": 1.}))
    first = study.run(plan, output_directory=tmp_path)
    audit = first.audit()
    assert first.completed == 2 and audit["complete"] and not audit["acceptable"]
    assert audit["issues"] == ("unverified_artifacts",)
    assert audit["unverified_artifacts"] == ((first.records[1].case.case_id, "data"),)
    assert not audit["corrupt_artifacts"]
    again = study.run(plan, output_directory=tmp_path)
    assert [r.reused for r in again.records] == [True, False]


def test_campaign_captures_model_ir_from_built_case():
    class Case:
        def __init__(self, parameters):
            self.parameters = parameters

        def to_ir(self, metadata=None):
            return {"kind": "test_model", "metadata": metadata}

    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))
    campaign = campaigns.create(
        name="provenance",
        parameter_space=space,
        outputs=(datasets.Quantity("y"),),
        build=Case,
        evaluate=lambda case: {"y": case.parameters["x"]},
    )
    report = campaign.run(campaigns.explicit(space, ({"x": 0.25},)))

    provenance = report.dataset.samples[0].provenance
    assert provenance["model_ir"]["kind"] == "test_model"
    assert provenance["scientific_inputs"]["complete"] is True
    assert provenance["scientific_input_fingerprint"].startswith("sha256:")


def test_campaign_extracts_declared_result_history_and_shared_axis(tmp_path):
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("scale", 1.0, 2.0))

    def evaluate(values):
        result = results.SimulationResult("history_case")
        result.add_history(
            "response_history",
            (0.0, 0.5, 1.0),
            np.asarray((0.0, 0.5, 1.0)) * values["scale"],
            unit="MPa",
            abscissa_name="load_coordinate",
            abscissa_unit=None,
        )
        return result

    campaign = campaigns.create(
        name="history_dataset",
        parameter_space=space,
        outputs=(
            datasets.Quantity(
                "response_history",
                shape=(3,),
                unit="MPa",
                kind="history",
            ),
        ),
        evaluate=evaluate,
    )
    sampling = campaigns.explicit(space, ({"scale": 1.0}, {"scale": 2.0}))
    report = campaign.run(sampling, output_directory=tmp_path)

    assert report.valid
    np.testing.assert_allclose(
        report.dataset.y_matrix(),
        ((0.0, 0.5, 1.0), (0.0, 1.0, 2.0)),
    )
    axis = report.dataset.metadata["history_axes"]["response_history"]
    assert axis["axis"] == {
        "name": "load_coordinate",
        "unit": None,
        "values": [0.0, 0.5, 1.0],
    }
    assert axis["axis_fingerprint"].startswith("sha256:")
    assert report.audit()["acceptable"] is True


def test_campaign_rejects_history_cases_with_different_axes():
    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("endpoint", 1.0, 2.0)
    )

    def evaluate(values):
        result = results.SimulationResult("incompatible_history_case")
        result.add_history(
            "response_history",
            (0.0, 0.5, values["endpoint"]),
            (0.0, 0.5, 1.0),
        )
        return result

    campaign = campaigns.create(
        name="incompatible_history_axes",
        parameter_space=space,
        outputs=(
            datasets.Quantity(
                "response_history",
                shape=(3,),
                kind="history",
            ),
        ),
        evaluate=evaluate,
    )

    with pytest.raises(ValueError, match="different coordinates"):
        campaign.run(
            campaigns.explicit(
                space,
                ({"endpoint": 1.0}, {"endpoint": 2.0}),
            )
        )


def test_campaign_hashes_declared_scientific_assets(tmp_path):
    mesh = tmp_path / "mesh.inp"
    mesh.write_text("*NODE\n1, 0, 0, 0\n", encoding="utf-8")
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("load", 0.0, 1.0))
    campaign = campaigns.create(
        name="declared_inputs",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=lambda values: {"response": values["load"]},
        scientific_inputs={
            "mesh": mesh,
            "material": {"model": "linear_elastic", "E": 1.0},
            "observer": {"kind": "point", "coordinates": (0.0, 0.0)},
        },
    )
    report = campaign.run(
        campaigns.explicit(space, ({"load": 0.5},)),
    )

    assert report.scientific_inputs["complete"] is True
    assert report.scientific_inputs["record"]["declared"]["mesh"]["status"] == "hashed"
    sample = report.dataset.samples[0]
    assert sample.provenance["scientific_inputs"]["complete"] is True
    assert (
        report.dataset.metadata["scientific_input_fingerprint"]
        == report.scientific_inputs["fingerprint"]
    )


def test_resume_checks_declared_contents_and_scalar_record(tmp_path):
    mesh = tmp_path / "mesh.inp"
    mesh.write_text("1")
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0, 1))

    def evaluate(values):
        return {"response": float(mesh.read_text()) * values["x"]}

    campaign = campaigns.create(name="input_change", parameter_space=space,
                                outputs=(datasets.Quantity("response"),),
                                evaluate=evaluate, scientific_inputs={"mesh": mesh})
    sampling = campaigns.explicit(space, ({"x": 0.5},))

    def run():
        return campaign.run(sampling, output_directory=tmp_path).records[0]

    assert not run().reused
    assert run().reused
    mesh.write_text("2")
    changed = run()
    assert not changed.reused and changed.outcome.outputs["response"] == 1.0
    path, = (tmp_path / "cases").glob("*.json")
    data = json.loads(path.read_text())
    data["outcome"]["outputs"]["response"] = 42
    path.write_text(json.dumps(data))
    repaired = run()
    assert not repaired.reused and repaired.outcome.outputs["response"] == 1.0


def test_campaign_does_not_hide_a_nonroot_mpi_failure():
    class FakeComm:
        rank = 0

        def barrier(self):
            return None

        def bcast(self, value, root=0):
            assert root == 0
            return value

        def allgather(self, local):
            return (
                local,
                {
                    "rank": 1,
                    "successful": False,
                    "error_type": "RuntimeError",
                    "error_message": "nonroot failure",
                },
            )

    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 1.0))
    campaign = campaigns.create(
        name="mpi_failure",
        parameter_space=space,
        outputs=(datasets.Quantity("y"),),
        evaluate=lambda values: {"y": values["x"]},
    )
    report = campaign.run(
        campaigns.explicit(space, ({"x": 0.25},)),
        comm=FakeComm(),
    )

    assert report.failed == 1
    assert report.dataset is None
    assert report.records[0].error_type == "agentfem.campaigns.MPIRankFailure"
    assert "rank 1" in report.records[0].error_message


def test_json_specification_drives_sampling_execution_and_dataset(tmp_path):
    spec_path = tmp_path / "campaign.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "configured",
                "parameters": [
                    {
                        "kind": "real",
                        "name": "x",
                        "lower": 1.0,
                        "upper": 3.0,
                        "unit": "m",
                    },
                    {
                        "kind": "choice",
                        "name": "mode",
                        "choices": ["a", "b"],
                    },
                ],
                "sampling": {
                    "method": "explicit",
                    "samples": [
                        {"x": 1.0, "mode": "a"},
                        {"x": 3.0, "mode": "b"},
                    ],
                },
                "outputs": [{"name": "y", "unit": "m"}],
                "execution": {"resume": True},
            }
        ),
        encoding="utf-8",
    )
    specification = campaigns.load_specification(spec_path)
    campaign = specification.create_campaign(
        evaluate=lambda values: {"y": values["x"] * 2.0}
    )

    report = campaign.run(
        specification.sampling,
        output_directory=tmp_path / "run",
    )

    assert report.completed == 2
    assert specification.parameter_space.names == ("x", "mode")
    np.testing.assert_allclose(report.dataset.y_matrix(), [[2.0], [6.0]])


def test_campaign_accepts_simulation_result_without_serializing_live_fields(tmp_path):
    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("load", 1.0, 2.0, unit="N")
    )

    def evaluate(values):
        result = results.SimulationResult(
            "beam",
            metadata={"backend": "test"},
        )
        result.add_quantity("tip_displacement", values["load"] * 0.1, unit="m")
        result.add_field("displacement", artifact="beam.xdmf")
        result.add_artifact("fields", "beam.xdmf")
        return result

    campaign = campaigns.create(
        name="result_bridge",
        parameter_space=space,
        outputs=(datasets.Quantity("tip_displacement", unit="m"),),
        evaluate=evaluate,
    )
    report = campaign.run(
        campaigns.explicit(space, ({"load": 1.5},)),
        output_directory=tmp_path,
    )

    sample = report.dataset.samples[0]
    assert sample.outputs["tip_displacement"] == pytest.approx(0.15)
    assert sample.artifacts == {"fields": "beam.xdmf"}
    assert sample.provenance["simulation_result"]["fields"] == ("displacement",)


def test_learning_dataset_can_require_verified_simulation_evidence():
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("load", 1.0, 2.0))

    def evaluate(values):
        result = results.SimulationResult("beam")
        result.add_quantity("response", values["load"])
        if values["load"] < 1.5:
            claim = verification.VerificationClaim.compare(
                name="reference",
                observable="response",
                actual=values["load"],
                expected=values["load"],
                reference="analytical",
            )
            result.add_verification(verification.report(claim))
        return result

    campaign = campaigns.create(
        name="trust_gate",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=evaluate,
    )
    report = campaign.run(campaigns.explicit(space, ({"load": 1.25}, {"load": 1.75})))

    with pytest.raises(RuntimeError, match="below required trust level"):
        report.require_dataset(minimum_trust_level="verified")
    assert report.require_dataset(minimum_trust_level="computed") is report.dataset


def test_campaign_quality_preset_requires_assessment_and_records_the_decision():
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("load", 1.0, 2.0))

    def evaluated(values):
        result = results.SimulationResult(
            "beam",
            metadata={"solve": {"converged": True}},
        )
        result.add_quantity("response", values["load"])
        result.verify(
            "engineering",
            required_quantities=("response",),
        )
        return result

    accepted_campaign = campaigns.create(
        name="quality_gate",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=evaluated,
    )
    accepted_report = accepted_campaign.run(
        campaigns.explicit(space, ({"load": 1.25}, {"load": 1.75}))
    )
    dataset = accepted_report.require_dataset(quality="engineering")

    assert dataset.metadata["quality_acceptance"] == {
        "accepted": True,
        "policy": "engineering",
        "minimum_trust_level": "converged",
        "sample_count": 2,
    }
    with pytest.raises(RuntimeError, match="quality policy 'release'"):
        accepted_report.require_dataset(quality="release")

    unassessed_campaign = campaigns.create(
        name="unassessed",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=lambda values: {"response": values["load"]},
    )
    unassessed = unassessed_campaign.run(campaigns.explicit(space, ({"load": 1.5},)))
    with pytest.raises(RuntimeError, match="did not pass quality policy"):
        unassessed.require_dataset(quality="exploratory")


@pytest.mark.parametrize("pending,visible,quota,platform,expected", [
    (30, 10, 3.0, "linux", 3), (6, 10, 1.5, "linux", 1),
    (6, 10, 0.25, "linux", 1), (2, 10, 3.0, "linux", 2),
    (6, 2, None, "linux", 2), (4, None, None, "darwin", 1),
    (256, 128, None, "win32", 61),
])
def test_campaign_automatic_workers(pending, visible, quota, platform, expected, monkeypatch):
    from agentfem import _execution_environment, _resource_budget
    from agentfem.campaigns import execution

    monkeypatch.setattr(_execution_environment, "visible_cpus", lambda: visible)
    monkeypatch.setattr(_resource_budget, "cpu_quota", lambda: quota)
    monkeypatch.setattr(execution.sys, "platform", platform)
    assert execution._automatic_workers(pending) == (
        expected, {"visible_cpus": visible, "cpu_quota": quota})


def test_local_process_campaign_is_spawned_ordered_and_resumable(tmp_path, monkeypatch):
    from agentfem import _resource_budget
    monkeypatch.setattr(_resource_budget, "cpu_quota", lambda: 1.0)
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 3.0))
    campaign = campaigns.create(
        name="spawned",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=_spawn_evaluate,
        execution=campaigns.local_processes(workers=2),
    )
    sampling = campaigns.explicit(
        space,
        tuple({"x": float(value)} for value in range(4)),
    )

    first = campaign.run(sampling, output_directory=tmp_path)
    second = campaign.run(sampling, output_directory=tmp_path)

    assert first.completed == 4
    assert first.execution["provider"] == "local_processes"
    assert first.execution["start_method"] == "spawn"
    assert first.execution["effective_workers"] == 2
    assert len({record.execution["process_id"] for record in first.records}) >= 1
    assert all(record.execution["mode"] == "local_process" for record in first.records)
    assert [record.case.index for record in first.records] == [0, 1, 2, 3]
    assert all(record.reused for record in second.records)
    assert second.execution["effective_workers"] == 0


def test_autosize_only_new_work(tmp_path, monkeypatch):
    from agentfem import _execution_environment, _resource_budget

    monkeypatch.setattr(_execution_environment, "visible_cpus", lambda: 10)
    monkeypatch.setattr(_resource_budget, "cpu_quota", lambda: 2.5)
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 3.0))
    campaign = campaigns.create(
        name="resize", parameter_space=space, outputs=(datasets.Quantity("response"),),
        evaluate=_spawn_evaluate, execution=campaigns.local_processes())
    for count, expected, reused in [(3, 2, 0), (4, 1, 3), (4, 0, 4)]:
        plan = campaigns.explicit(space, tuple({"x": float(i)} for i in range(count)))
        report = campaign.run(plan, output_directory=tmp_path)
        assert report.execution["effective_workers"] == expected
        assert sum(r.reused for r in report.records) == reused
        assert [r.outcome.outputs["response"] for r in report.records] == [i**2 for i in range(count)]


def test_local_process_campaign_preserves_case_failure():
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 3.0))
    campaign = campaigns.create(
        name="spawned_failure",
        parameter_space=space,
        outputs=(datasets.Quantity("response"),),
        evaluate=_spawn_evaluate_with_failure,
        execution=campaigns.local_processes(workers=2),
    )
    report = campaign.run(
        campaigns.explicit(
            space,
            tuple({"x": float(value)} for value in range(4)),
        )
    )

    assert report.completed == 3
    assert report.failed == 1
    failed = tuple(record for record in report.records if not record.successful)
    assert failed[0].error_message == "planted spawned failure"


@pytest.mark.parametrize("spawn", [False, True])
def test_interrupt_before_third_sample_resumes_only_missing_work(tmp_path, monkeypatch, spawn):
    from agentfem.campaigns import execution

    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0., 3.))
    campaign = campaigns.create(
        name="interrupted", parameter_space=space, outputs=(datasets.Quantity("response"),),
        evaluate=_spawn_evaluate, execution=campaigns.local_processes(workers=2) if spawn else None,
    )
    sampling = campaigns.explicit(space, tuple({"x": float(x)} for x in range(4)))
    # Interrupt the coordinator before dispatch, never a numerical worker.
    owner, method = ((execution.ProcessPoolExecutor, "submit") if spawn else (type(campaign), "_run_case"))
    original = getattr(owner, method)

    def interrupt(self, *args):
        case = args[-1] if spawn else args[0]
        if case.index == 2:
            raise KeyboardInterrupt
        return original(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, interrupt)
        with pytest.raises(KeyboardInterrupt):
            campaign.run(sampling, output_directory=tmp_path)
    assert not (tmp_path / "report.json").exists()
    resumed = campaign.run(sampling, output_directory=tmp_path)
    assert [item.reused for item in resumed.records] == [True, True, False, False]
    assert [item.outcome.outputs["response"] for item in resumed.records] == [0., 1., 4., 9.]


def test_campaign_coordinator_write_failure_reaches_all_ranks(tmp_path, monkeypatch):
    from agentfem.campaigns import core

    comm = pytest.importorskip("mpi4py.MPI").COMM_WORLD
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0., 3.))
    campaign = campaigns.create(name="no_space", parameter_space=space,
                                outputs=(datasets.Quantity("response"),), evaluate=_spawn_evaluate)
    sampling = campaigns.explicit(space, ({"x": 1.}, {"x": 2.}))
    original = core._write_json

    def write(path, value):
        if path.parent.name == "cases":
            assert comm.rank == 0
            raise OSError("disk full")
        original(path, value)

    monkeypatch.setattr(core, "_write_json", write)
    with pytest.raises(RuntimeError, match="disk full") as caught:
        campaign.run(sampling, output_directory=tmp_path, comm=comm)
    assert len(set(comm.allgather(str(caught.value)))) == 1
    assert not (tmp_path / "report.json").exists()
