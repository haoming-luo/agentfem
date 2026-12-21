# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Transfer protocol tests. No FE backend or network required."""
from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import pytest

from agentfem import _handoff as transport, _handoff_files as files
from agentfem.project import ProjectConfig, RunContext, _write_json
from agentfem.provenance import seal_manifest, verify_manifest


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "中文 project"
    root.mkdir()
    (root / "agentfem.toml").write_text('[project]\nname="steel"\n[run]\noutput_directory="结果"\n', encoding="utf-8")
    (root / "case.py").write_text("raise AssertionError('do not execute on inspection')")
    (root / "材料表.csv").write_text("42")
    (root / ".env").write_text("not transferable")
    (root / "结果").mkdir()
    (root / "结果/latest.json").write_text('{"run_id":"newer"}')
    return root


def publish(workspace, run_id, arguments):
    run = RunContext.create(ProjectConfig.load(workspace), run_id=run_id).prepare()
    (run.output_directory / "field.h5").write_bytes(b"test")
    (run.output_directory / "field.xdmf").write_text(
        '<Xdmf><DataItem Format="HDF">field.h5:/U</DataItem></Xdmf>')
    record = {"metadata": {"run": run.summary()}, "status": "completed",
              "schema": "agentfem.simulation-result",
              "artifacts": {"field": "field.h5", "index": "field.xdmf"}}
    record["provenance_seal"] = seal_manifest(record, base=run.output_directory,
                                               producer_version="test")
    _write_json(run.manifest_path, record)
    run.write_execution("completed", structured_result=True)
    return 0


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, "_launch", publish)
    return tmp_path / "目标 B"


@pytest.mark.parametrize("name", ["../outside", "a/../b", "/absolute", "C:/tmp/file",
                                  "back\\slash", ".env", "结果/latest.json", "id_rsa",
                                  "NUL.txt", "aux", "a./b", "b//c", "absent.csv"])
def test_bad_input_never_reaches_target(source, target, name):
    with pytest.raises(ValueError):
        transport.submit(source, target, "test", assets=[name])
    assert not target.exists()


def test_links_and_cross_platform_collisions(source, target):
    (source / "table").write_bytes(b"x")
    with pytest.raises(ValueError):
        files.inputs(source, ["table", "TABLE"])
    try:
        (source / "alias").symlink_to(source / "table")
    except OSError:
        pytest.skip("No symlink support")
    with pytest.raises(ValueError, match="LINK"):
        files.inputs(source, ["alias"])


def test_concurrent_claim_replay_and_conflict(source, target, monkeypatch):
    launches = []

    def launch(*args):
        launches.append(args[1])
        return publish(*args)

    monkeypatch.setattr(transport, "_launch", launch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(lambda _: transport.submit(
            source, target, "one", assets=["材料表.csv"]), range(4)))
    assert receipts.count(receipts[0]) == 4
    assert launches == [receipts[0]["run_id"]]
    workspace = target / "one/project/steel"
    assert not (workspace / ".env").exists()
    assert (workspace / "材料表.csv").read_text() == "42"
    (source / "材料表.csv").write_text("43")
    with pytest.raises(ValueError, match="CONFLICT"):
        transport.submit(source, target, "one", assets=["材料表.csv"])
    assert len(launches) == 1


def test_copy_interruption_offline_return_and_retry(source, target, monkeypatch):
    receipt = transport.submit(source, target, "one")
    directory = source / "结果"
    with monkeypatch.context() as patch:
        def interrupt(src, dest, names):
            files.copy_files(src, dest, ["result.json"])
            raise OSError("lost connection")

        patch.setattr(transport, "copy_files", interrupt)
        with pytest.raises(OSError, match="lost connection"):
            transport.fetch(target, receipt, directory)
        assert list(directory.iterdir()) == [directory / "latest.json"]
    returned = transport.fetch(target, receipt, directory)
    assert transport.fetch(target, receipt, directory) == returned
    target.rename(target.with_name("offline"))
    assert verify_manifest(returned / "result.json").verified
    assert json.loads((directory / "latest.json").read_text()) == {"run_id": "newer"}


@pytest.mark.parametrize("filename", ["field.h5", "result.json", "execution.json"])
def test_changed_source_or_existing_destination_is_not_replaced(source, target, filename):
    receipt = transport.submit(source, target, "one")
    returned = transport.fetch(target, receipt, source / "结果")
    (returned / filename).write_bytes(b"broken")
    with pytest.raises(ValueError):
        transport.fetch(target, receipt, source / "结果")
    assert (returned / filename).read_bytes() == b"broken"
    original = transport._run(target / "one", receipt)
    (original / filename).write_bytes(b"changed")
    with pytest.raises(ValueError):
        transport.fetch(target, receipt, source / "new")
    assert not (source / "new").exists()


def test_changed_input_during_staging(source, target, monkeypatch):
    def changed(src, dest, names):
        files.copy_files(src, dest, names)
        (dest / "case.py").write_text("changed")

    monkeypatch.setattr(transport, "copy_files", changed)
    with pytest.raises(ValueError, match="CHANGED"):
        transport.submit(source, target, "one")
    assert not list(target.iterdir())


@pytest.mark.parametrize("damage", [False, True])
def test_interrupted_payload_reuses_only_matching_files(source, target, monkeypatch, damage):
    receipt = transport.submit(source, target, "transfer")
    directory = source / "结果"
    attempted = []

    def copy(src, dst, names):
        attempted.append(set(names))
        if len(attempted) == 1:
            files.copy_files(src, dst, ["field.h5"])
            raise OSError("network down")
        files.copy_files(src, dst, names)

    monkeypatch.setattr(transport, "copy_files", copy)
    with pytest.raises(OSError, match="network down"):
        transport.fetch(target, receipt, directory)
    saved, = directory.glob(".transfer-*/*")
    assert saved.read_bytes() == b"test"
    assert not (directory / receipt["run_id"]).exists()
    if damage:
        saved.write_bytes(b"xxxx")  # a length check alone is insufficient
    else:
        with monkeypatch.context() as no_space:
            no_space.setattr(files.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
            with pytest.raises(ValueError, match="SPACE"):
                transport.fetch(target, receipt, directory)
        assert saved.is_file()
    returned = transport.fetch(target, receipt, directory)
    assert ("field.h5" in attempted[1]) == damage
    assert (returned / "field.h5").read_bytes() == b"test"
    assert verify_manifest(returned / "result.json").verified
    assert not list(directory.glob(".transfer-*"))


def test_lost_exit_and_failed_job_never_auto_retry(source, target, monkeypatch):
    calls = []
    monkeypatch.setattr(transport, "_launch", lambda *args: calls.append(args) or 7)
    receipt = transport.submit(source, target, "one")
    with pytest.raises(RuntimeError, match="FAILED"):
        transport.fetch(target, receipt, source / "new")
    (target / "one/exit.json").unlink()
    assert transport.submit(source, target, "one") == receipt
    with pytest.raises(RuntimeError, match="UNKNOWN"):
        transport.fetch(target, receipt, source / "new")
    assert len(calls) == 1


def test_insufficient_input_or_result_space(source, target, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(files.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        with pytest.raises(ValueError, match="SPACE"):
            transport.submit(source, target, "one")
    receipt = transport.submit(source, target, "one")
    monkeypatch.setattr(files.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="SPACE"):
        transport.fetch(target, receipt, source / "new")
    assert not list((source / "new").iterdir())


def test_budget_before_any_launch_and_verified_only_reuse(source, target, monkeypatch):
    calls = []

    def launch(*args):
        calls.append(args[2])
        return publish(*args)

    monkeypatch.setattr(transport, "_launch", launch)
    requests = {k: ["--level", k] for k in "abc"}
    report = transport.preview(source, target, requests)
    assert report["new_runs"] == 3 and report["verified"] == []
    assert report["input_bytes_to_stage"] == 3 * files.inputs(source)["input_bytes"]
    assert report["peak_memory_bytes"] is report["solve_seconds"] is None
    with pytest.raises(ValueError, match="BUDGET"):
        transport.submit_batch(source, target, requests, max_new_runs=2)
    assert not calls and not target.exists()
    receipt = transport.submit(source, target, "b", arguments=requests["b"])
    report = transport.preview(source, target, requests)
    assert report["pending"] == ["a", "c"] and report["verified"] == ["b"]
    assert report["verified_result_bytes"] > 0
    batch = transport.submit_batch(source, target, requests, max_new_runs=2)
    assert batch["b"] == receipt
    assert transport.submit_batch(source, target, requests, max_new_runs=0) == batch
    assert calls == [requests[k] for k in "bac"]
    with pytest.raises(ValueError, match="CONFLICT"):
        transport.submit_batch(source, target, {"d": [], "b": []}, max_new_runs=2)
    (transport._run(target / "b", receipt) / "field.h5").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SEAL"):
        transport.submit_batch(source, target, {"d": [], **requests}, max_new_runs=1)
    assert not (target / "d").exists()


def test_batch_stops_on_failure(source, target, monkeypatch):
    monkeypatch.setattr(transport, "_launch", lambda *_: 9)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="FAILED"):
            transport.submit_batch(source, target, {"a": [], "b": []}, max_new_runs=2)
        assert not (target / "b").exists()


def test_runtime_identity_and_project_requirements(source, target):
    from agentfem.provenance import runtime_manifest, content_fingerprint

    lock = runtime_manifest()
    lock["identity"]["python"] = "incompatible"
    lock["fingerprint"] = content_fingerprint(lock["identity"])
    with pytest.raises(RuntimeError):
        transport.submit(source, target, "stale", expected_runtime=lock)
    assert not target.exists()
    receipt = transport.submit(source, target, "locked", expected_runtime=runtime_manifest())
    # The synthetic result has no actual runtime record, so cannot meet a lock.
    with pytest.raises(ValueError, match="RUNTIME"):
        transport.fetch(target, receipt, source / "returns")
    with pytest.raises(ValueError, match="CONFLICT"):
        transport.submit(source, target, "locked")
    (source / "agentfem.toml").write_text('[project]\nrequires_agentfem=">=9999"')
    with pytest.raises(ValueError, match="PROJECT"):
        transport.submit(source, target, "invalid")
    assert not (target / "invalid").exists()


def test_one_action_binds_return_to_project_and_never_follows_latest(source, target):
    report = transport.run(source, target, "one")
    assert report == transport.run(source, target, "one", max_new_runs=0)
    assert report["record"] == str(source / "结果" / report["run_id"] / "result.json")
    assert report["missing_files"] == []
    assert json.loads((source / "结果/latest.json").read_text())["run_id"] == "newer"


def test_edited_source_cannot_receive_old_run_implicitly(source, target, monkeypatch):
    def edit(*args):
        (source / "材料表.csv").write_text("43")
        return publish(*args)

    monkeypatch.setattr(transport, "_launch", edit)
    with pytest.raises(ValueError, match="CHANGED"):
        transport.run(source, target, "one", assets=["材料表.csv"])
    assert (target / "one/exit.json").exists()
    assert not list((source / "结果").glob("*/result.json"))
