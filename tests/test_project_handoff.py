# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Transfer protocol tests. No FE backend or network required."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from agentfem import _handoff as transport, _handoff_files as files
from agentfem import _handoff_worker as worker
from agentfem._handoff_ssh import Target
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


def publish(workspace, run_id, arguments, *, status="completed", register_payload=True):
    run = RunContext.create(ProjectConfig.load(workspace), run_id=run_id).prepare()
    (run.output_directory / "field.h5").write_bytes(b"test")
    (run.output_directory / "field.xdmf").write_text(
        '<Xdmf><DataItem Format="HDF">field.h5:/U</DataItem></Xdmf>')
    record = {"metadata": {"run": run.summary(), "visualization": {"primary_artifact": "index"}},
              "status": status,
              "quantity_records": [{"name": "load", "value": 25., "unit": "N"},
                                   {"name": "shift", "value": 0.05, "unit": "mm"}],
              "schema": "agentfem.simulation-result",
              "artifacts": {"field": "field.h5", "index": "field.xdmf"}}
    if not register_payload:
        del record["artifacts"]["field"]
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


def test_thread_request_is_explicit_and_bound(source, remote, monkeypatch):
    from dataclasses import replace
    import os

    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert "threads" not in remote.submit(source, "default")
    selected = replace(remote, threads=1)
    receipt = selected.submit(source, "explicit")
    assert receipt["threads"] == 1 and os.environ["OMP_NUM_THREADS"] == "3"
    assert remote.submit(source, "explicit", max_new_runs=0) == receipt
    with pytest.raises(ValueError, match="CONFLICT"):
        replace(selected, threads=2).submit(source, "explicit")
    with pytest.raises(ValueError, match="BUDGET"):
        replace(selected, threads=False)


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
    assert report["request"] == "one" and report["resources"]["wall_seconds"] >= 0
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


@pytest.fixture
def endpoint(target, monkeypatch):
    """Exchange real request records without any external SSH credentials."""
    def call(self, op, request, **params):
        return worker._dispatch({"root": target, "op": op, "request": request, **params})

    def transfer(self, direction, folder, remote, names):
        location = target.joinpath(*Path(remote).parts[2:])
        if direction == "put":
            files.copy_files(folder, location, names)
        else:
            files.copy_files(location, folder, names)

    monkeypatch.setattr(Target, "_call", call)
    monkeypatch.setattr(Target, "_transfer", transfer)
    monkeypatch.setattr(worker, "_environment", lambda: None)
    return Target("workstation", "/opt/af/bin/python", "/jobs")


@pytest.fixture
def remote(endpoint, monkeypatch):
    monkeypatch.setattr(worker, "_start", transport._execute)
    return endpoint


def test_failed_supervisor_start_is_terminal_and_reconnectable(source, endpoint, monkeypatch):
    starts = []

    def refuse(*args, **kwargs):
        starts.append(kwargs["cwd"])
        raise OSError("process limit")

    monkeypatch.setattr(worker.subprocess, "Popen", refuse)
    receipt = endpoint.submit(source, "one")
    state = endpoint.status("one")
    assert state["status"] == "failed" and state["child_exit"] is None
    assert "process limit" in state["launch_error"]
    assert endpoint.inspect(receipt) == state == endpoint.cancel(receipt)
    with pytest.raises(RuntimeError, match="FAILED.*process limit"):
        endpoint.fetch(receipt, source / "returns")
    assert endpoint.submit(source, "one") == receipt and len(starts) == 1


def test_misdirected_target_replies_do_not_change_job_identity(source, remote, monkeypatch):
    first = remote.submit(source, "first")
    other = remote.status(remote.submit(source, "other"))
    monkeypatch.setattr(Target, "_call", lambda *args, **kw: other)
    for operation in (lambda: remote.status("first"), lambda: remote.status(first),
                      lambda: remote.cancel(first), lambda: remote.inspect(first)):
        with pytest.raises(ValueError, match="CONFLICT"):
            operation()

    other["receipt"].update(request="first", run_id="nested/folder")
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.status("first")


@pytest.mark.parametrize("status", ["partial", "unpublished"])
def test_clean_exit_is_not_a_finished_solve(source, remote, target, monkeypatch, status):
    def stop(*args):
        return 0 if status == "unpublished" else publish(*args, status=status)

    monkeypatch.setattr(transport, "_launch", stop)
    receipt = remote.submit(source, "first")
    assert remote.status(receipt)["status"] == status
    path = target / "first/exit.json"
    legacy = transport._read(path)
    legacy.pop("publication")
    _write_json(path, legacy)
    report = remote.preview(source, {"first": []})
    assert report[status] == ["first"] and not report["verified"]
    with pytest.raises(RuntimeError, match=status.upper()):
        remote.run_batch(source, {"next": [], "first": []}, max_new_runs=1)
    with pytest.raises(RuntimeError, match=status.upper()):
        remote.run(source, "first", max_new_runs=0)
    with pytest.raises(RuntimeError, match=status.upper()):
        transport.submit_batch(source, target, {"next": [], "first": []}, max_new_runs=1)
    assert not (target / "next").exists()
    if status == "partial":
        assert remote.inspect(receipt)["summary"]["status"] == "partial"
        location = remote.fetch(receipt, source / "returns")
        assert transport._read(location / "result.json")["status"] == "partial"
        assert transport.fetch(target, receipt, location.parent) == location
    else:
        with pytest.raises(RuntimeError, match="UNPUBLISHED"):
            remote.fetch(receipt, source / "returns")


def test_inspect_at_target_checks_all_files_without_fetching(source, remote, target, monkeypatch):
    receipt = remote.submit(source, "first")
    monkeypatch.setattr(Target, "_transfer", lambda *a: pytest.fail("Unexpected SFTP"))
    state = remote.inspect(receipt, names="load")
    assert state["receipt"] == receipt and state["verified_result_bytes"] > 0
    assert state["summary"]["key_quantities"] == [{"name": "load", "value": 25., "unit": "N"}]
    assert state["summary"]["quantity_count"] == 2
    assert not (source / "结果" / receipt["run_id"]).exists()
    with pytest.raises(ValueError, match="AFM-RECORD-QUANTITY"):
        remote.inspect(receipt, names=["missing"])
    run = transport._run(target / "first", receipt)
    (run / "field.h5").write_bytes(b"edit")
    with pytest.raises(ValueError, match="AFM-HANDOFF-SEAL"):
        remote.inspect(receipt)


def test_target_probe_uses_the_verified_manifest_without_a_download(source, remote, target, monkeypatch):
    from agentfem.results import inspection

    receipt = remote.submit(source, "probe")
    run = transport._run(target / "probe", receipt)
    monkeypatch.setattr(Target, "_transfer", lambda *a: pytest.fail("Unexpected SFTP"))

    def read(path, **options):
        assert path == run / "result.json"
        assert options == {"field": "U", "node": 3, "cell": None, "frame": -1}
        return {"source": str(run / "field.xdmf"), "association": "point", "index": 3,
                "frame": 9, "value": [7., 8.], "unit": "mm"}

    monkeypatch.setattr(inspection, "probe_visualization", read)
    answer = remote.inspect(receipt, field="U", node=3)
    assert answer["probe"]["value"] == [7., 8.]
    assert not (source / "结果" / receipt["run_id"]).exists()
    for kwargs in (dict(field="U"), dict(node=1), dict(frame=0), dict(field="U", node=2, cell=1),
                   dict(field="U", node=-1), dict(field="U", cell=True), dict(field="U", node=3, frame=1.5)):
        with pytest.raises(ValueError, match="HANDOFF-PROBE"):
            remote.inspect(receipt, **kwargs)
    monkeypatch.setattr(inspection, "probe_visualization", lambda *a, **k: {})
    with pytest.raises(ValueError, match="HANDOFF-PROBE"):
        remote.inspect(receipt, field="U", node=3)
    (run / "field.h5").write_bytes(b"changed after solve")
    with pytest.raises(ValueError, match="HANDOFF-SEAL"):
        remote.inspect(receipt, field="U", node=3)


def test_unsealed_companion_blocks_preview_probe_and_fetch(source, remote, monkeypatch):
    monkeypatch.setattr(transport, "_launch", lambda *args: publish(*args, register_payload=False))
    receipt = remote.submit(source, "incomplete")
    monkeypatch.setattr(Target, "_transfer", lambda *a: pytest.fail("Unexpected SFTP"))
    with pytest.raises(ValueError, match="unregistered result companion"):
        remote.preview(source, {"incomplete": []})
    with pytest.raises(ValueError, match="unregistered result companion"):
        remote.inspect(receipt, field="U", cell=0)
    with pytest.raises(ValueError, match="unregistered result companion"):
        remote.fetch(receipt, source / "结果")


def test_target_diagnoses_only_this_failure_without_log_download(source, remote, target, monkeypatch):
    def fail(workspace, run_id, arguments):
        run = RunContext.create(ProjectConfig.load(workspace), run_id=run_id).prepare()
        run.write_execution("failed", error={"stage": "case_execution", "type": "ValueError",
                                            "message": "x" * 900, "traceback": "omitted"})
        return 1

    monkeypatch.setattr(transport, "_launch", fail)
    receipt = remote.submit(source, "fail")
    state = remote.inspect(receipt)
    assert "summary" not in state and "failure" not in remote.status(receipt)
    assert state["failure"]["error"] == {"message": "x" * 512, "type": "ValueError",
                                         "stage": "case_execution"}
    path = transport._run(target / "fail", receipt) / "execution.json"
    _write_json(path, {**transport._read(path), "run_id": "other"})
    with pytest.raises(ValueError, match="IDENTITY"):
        remote.inspect(receipt)
    path.unlink()
    assert remote.inspect(receipt) == remote.status(receipt)


@pytest.mark.parametrize("via_ssh", [False, True])
def test_project_edit_during_return_never_publishes_old_fields(
        source, remote, target, monkeypatch, via_ssh):
    def edit():
        (source / "材料表.csv").write_text("different", encoding="utf-8")

    original = transport.copy_files
    sftp = Target._transfer

    def during_copy(origin, stage, names):
        original(origin, stage, names)
        if "result.json" in names:
            edit()

    def during_sftp(self, direction, folder, destination, names):
        sftp(self, direction, folder, destination, names)
        if direction == "get":
            edit()

    with monkeypatch.context() as change:
        change.setattr(transport, "copy_files", during_copy)
        change.setattr(Target, "_transfer", during_sftp)
        with pytest.raises(ValueError, match="AFM-HANDOFF-CHANGED"):
            if via_ssh:
                remote.run(source, "job", assets=["材料表.csv"])
            else:
                transport.run(source, target, "job", assets=["材料表.csv"])
    assert not list((source / "结果").glob("*/result.json"))
    receipt = remote.status("job")["receipt"]
    folder = remote.fetch(receipt, source / "review")
    assert folder.name == receipt["run_id"]


def test_remote_budget_and_lost_reply(source, remote, target, monkeypatch):
    requests = {"first": [], "second": ["--load", "2"]}
    assert remote.preview(source, requests)["pending"] == list(requests)
    with pytest.raises(ValueError, match="BUDGET"):
        remote.run_batch(source, requests, max_new_runs=1)
    assert not target.exists()
    receipt = remote.submit(source, "first")
    assert remote.submit(source, "first", max_new_runs=0) == receipt
    assert remote.status(receipt)["status"] == "completed"
    assert remote.preview(source, requests)["verified"] == ["first"]
    responses = remote.run_batch(source, requests, max_new_runs=1)
    assert responses["first"]["run_id"] == receipt["run_id"]
    assert responses["first"]["resources"] == remote.status(receipt)["resources"]
    assert responses["first"]["request"] == "first"
    calls = []
    original = Target._call

    def count(self, op, *args, **kwargs):
        calls.append(op)
        return original(self, op, *args, **kwargs)

    monkeypatch.setattr(Target, "_call", count)
    assert remote.run_batch(source, requests, max_new_runs=0) == responses
    assert calls == ["batch"]
    assert len(list(target.glob("*/exit.json"))) == 2
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.submit(source, "first", arguments=["changed"])


def test_recover_receipt_with_only_original_id_after_source_changed(source, remote, target):
    assert remote.status("previous") == {"request": "previous", "status": "not_found"}
    assert not target.exists()
    receipt = remote.submit(source, "previous")
    (source / "case.py").write_text("raise AssertionError('different project revision')")
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.submit(source, "previous", max_new_runs=0)
    status = remote.status("previous")
    assert status["receipt"] == receipt and status["status"] == "completed"
    returned = remote.fetch(status["receipt"], source.parent / "review")
    assert returned.name == receipt["run_id"] and verify_manifest(returned / "result.json").verified
    assert not list((source / "结果").glob("*/result.json"))
    assert remote.status("wrong")["status"] == "not_found"
    with pytest.raises(ValueError, match="REQUEST"):
        remote.status("../previous")
    config = target / "previous" / "inputs.json"
    _write_json(config, {**transport._read(config), "arguments": ["changed"]})
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.status("previous")


def test_remote_ambiguous_does_not_redispatch(source, remote, target, monkeypatch):
    starts = []
    monkeypatch.setattr(worker, "_start", lambda *a: starts.append(a))
    receipt = remote.submit(source, "one")
    assert remote.status(receipt)["status"] == "unconfirmed"
    with pytest.raises(TimeoutError, match="UNKNOWN"):
        remote.fetch(receipt, source / "returns")
    assert remote.submit(source, "one") == receipt
    with pytest.raises(RuntimeError, match="UNKNOWN"):
        remote.run_batch(source, {"other": [], "one": []}, max_new_runs=1)
    assert len(starts) == 1 and not (target / "other").exists()
    transport._execute(*starts[0])
    assert remote.fetch(receipt, source / "returns").name == receipt["run_id"]


def test_remote_upload_interrupted_before_claim(source, remote, target, monkeypatch):
    def stop(*args):
        raise ConnectionError("SFTP interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(Target, "_transfer", stop)
        with pytest.raises(ConnectionError):
            remote.submit(source, "first")
    assert not list(target.iterdir())
    assert remote.submit(source, "first", assets=["材料表.csv"])["request"] == "first"
    assert (target / "first/project/steel/材料表.csv").read_text() == "42"


@pytest.mark.parametrize("alias", ["-oProxyCommand=bad", "a\nb", "a:b", "a b", "host;"])
def test_only_configured_ssh_aliases(alias):
    with pytest.raises(ValueError, match="HOST"):
        Target(alias, "/bin/python", "/jobs")


def test_control_messages_are_data_not_shell_commands(tmp_path, monkeypatch):
    sent = []

    def send(command, **options):
        sent.append((command, options))
        return SimpleNamespace(returncode=0, stdout=b'{"ok": true}', stderr=b"")

    monkeypatch.setattr(transport.subprocess, "run", send)
    remote = Target("compute", "/opt/one env/bin/python", "/work/my jobs")
    remote._call("preview", "a", plan={"arguments": ["test; echo x", "$(id)"]})
    command, options = sent[0]
    assert "BatchMode=yes" in " ".join(command) and "StrictHostKeyChecking=yes" in " ".join(command)
    assert "$(id)" not in str(command) and not options.get("shell")
    assert json.loads(options["input"])["plan"]["arguments"][1] == "$(id)"
    with pytest.raises(ValueError, match="PATH"):
        remote._transfer("put", tmp_path, "/jobs", ["file\ninvalid"])
    assert len(sent) == 1


def test_remote_extensions_are_versioned_without_import(source, target, remote, monkeypatch):
    from agentfem import extensions

    (source / "agentfem.toml").write_text(
        '[project]\nname="steel"\n[extensions]\nrequired=["alloy"]\n')
    entry = extensions.ExtensionDescriptor("alloy", "unused:entry", "virtual-alloy", "1.0")
    monkeypatch.setattr(extensions, "discover_extensions", lambda: (entry, entry))
    with pytest.raises(ValueError, match="PROVIDER"):
        remote.submit(source, "ambiguous")
    monkeypatch.setattr(extensions, "discover_extensions", lambda: (entry,))
    transfer = Target._transfer

    def change(*args):
        transfer(*args)
        updated = extensions.ExtensionDescriptor("alloy", "unused:entry", "virtual-alloy", "2.0")
        monkeypatch.setattr(extensions, "discover_extensions", lambda: (updated,))

    with monkeypatch.context() as patch:
        patch.setattr(Target, "_transfer", change)
        with pytest.raises(ValueError, match="PROVIDER"):
            remote.submit(source, "changed")
    assert not (target / "changed").exists()
    receipt = remote.submit(source, "missing")
    assert receipt["providers"] == {"alloy": ["virtual-alloy", "2.0"]}
    # Synthetic publish lacks proof that it actually loaded this provider.
    with pytest.raises(ValueError, match="PROVIDER"):
        remote.fetch(receipt, source / "results")


@pytest.mark.parametrize("kind", ["shell", "transient"])
def test_only_bound_checkpoint_payloads_return_and_validate(source, remote, target, monkeypatch, kind):
    from agentfem.provenance import _file_digest
    generation = "abcdef1234567890"
    filename = "hold.checkpoint.json" if kind == "transient" else "hold.json"

    def launch(workspace, run_id, arguments):
        publish(workspace, run_id, arguments)
        root = RunContext.create(ProjectConfig.load(workspace), run_id=run_id).output_directory
        restart = root / "restart"
        restart.mkdir()

        def member(name):
            path = restart / f"hold.{generation}.{name}.npz"
            path.write_bytes(name.encode())
            return {"path": path.name, "size": len(name), "sha256": _file_digest(path)}

        if kind == "shell":
            record = {"schema": "flat-plastic-shell.spatial.v1",
                      "bundle": {"record": member("portable"), "generation": generation},
                      "section": member("section"),
                      "spatial_contact": {"pairs": {"tool": {"file": member("surface0")}}}}
        else:
            record = {"schema": "agentfem.transient-checkpoint.v7", "generation": generation,
                      "rank_count": 1, "shards": [member("rank-00000")],
                      "portable": True, "portable_state": member("portable"),
                      "auxiliary_by_rank": [{"arrays": member("rank-00000.auxiliary")}]}
        member("unrelated")
        _write_json(restart / filename, record)
        result = transport._read(root / "result.json")
        result["artifacts"]["restart"] = "restart/" + filename
        result["provenance_seal"] = seal_manifest(result, base=root, producer_version="test")
        _write_json(root / "result.json", result)
        return 0

    monkeypatch.setattr(transport, "_launch", launch)
    receipt = remote.submit(source, "test")
    isolated = source / "one-station"
    with pytest.raises(ValueError, match="CHECKPOINT"):
        remote.fetch_checkpoint(receipt, isolated, artifact="field")
    assert not isolated.exists()
    selected = remote.fetch_checkpoint(receipt, isolated, artifact="restart")
    assert selected.name == filename
    assert len(list(isolated.rglob("*.npz"))) == 3
    assert not list(isolated.rglob("*.h5")) and not list(isolated.rglob("result.json"))
    assert replace(remote, max_download_bytes=0).fetch_checkpoint(
        receipt, isolated, artifact="restart") == selected
    selected.write_text("{}")
    with pytest.raises(ValueError, match="corrupt restart"):
        remote.fetch_checkpoint(receipt, isolated, artifact="restart")
    run = remote.fetch(receipt, source / "results")
    payloads = list((run / "restart").glob("*.npz"))
    assert len(payloads) == 3 and not any("unrelated" in p.name for p in payloads)
    manifest = run / "result.json"
    staged = transport.stage_checkpoint(manifest, source, artifact="restart")
    assert transport.stage_checkpoint(manifest, source, artifact="restart") == staged
    assert staged["bytes"] == sum(p.stat().st_size for p in [*payloads, run / "restart" / filename])
    assert len(staged["assets"]) == 4 and staged["path"] in staged["assets"]
    assert (source / staged["path"]).read_bytes() == (run / "restart" / filename).read_bytes()
    receipt2 = remote.submit(source, "continue", arguments=["--resume", staged["path"]],
                             assets=staged["assets"])
    plan = transport._read(target / receipt2["request"] / "inputs.json")
    assert set(plan["files"]) == {"agentfem.toml", "case.py", *staged["assets"]}
    (source / staged["path"]).write_text("{}")
    with pytest.raises(ValueError, match="corrupt restart"):
        transport.stage_checkpoint(manifest, source, artifact="restart")
    member = next(p for p in payloads if "surface" in p.name or "auxiliary" in p.name)
    member.write_bytes(b"z" * member.stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        transport.stage_checkpoint(manifest, source, artifact="restart")
    with pytest.raises(ValueError, match="checksum"):
        remote.fetch(receipt, source / "results")
    root = transport._run(target / "test", receipt)
    (root / "restart" / member.name).unlink()
    with pytest.raises(ValueError, match="Missing checkpoint"):
        remote.fetch(receipt, source / "another")
    assert not (source / "another").exists()


def test_remote_copy_inputs_once_but_solve_each_case(source, target, remote, monkeypatch):
    put = []
    transfer = Target._transfer

    def track(self, direction, folder, path, names):
        if direction == "put":
            put.append(sorted(names))
        return transfer(self, direction, folder, path, names)

    monkeypatch.setattr(Target, "_transfer", track)
    rows = {"a": [], "b": ["--load", "42"], "c": ["--load", "99"]}
    extra = ["材料表.csv"]
    plan = remote.preview(source, rows, assets=extra)
    assert plan["input_bytes_to_stage"] == 3 * plan["input_bytes_to_upload"]
    results = remote.run_batch(source, rows, assets=extra, max_new_runs=3)
    assert len({r["run_id"] for r in results.values()}) == 3
    assert put == [["agentfem.toml", "case.py", "材料表.csv"]]
    assert remote.preview(source, {**rows, "d": []}, assets=extra)["input_bytes_to_upload"] == 0
    a = target / "a/project/steel/材料表.csv"
    a.write_bytes(b"unexpected")
    assert (target / "b/project/steel/材料表.csv").read_bytes() == b"42"
    with pytest.raises(ValueError, match="CHANGED"):
        remote.run_batch(source, {**rows, "d": []}, assets=extra, max_new_runs=1)
    assert not (target / "d").exists()


def test_upload_allowance_is_for_missing_bytes_not_existing_jobs(source, target, remote):
    rows = {"a": [], "b": ["--load", "2"]}
    size = remote.preview(source, rows)["input_bytes_to_upload"]
    limited = replace(remote, max_upload_bytes=size - 1)
    assert limited.preview(source, rows)["over_upload_limit"]
    with pytest.raises(ValueError, match="BUDGET"):
        limited.submit(source, "a")
    with pytest.raises(ValueError, match="BUDGET"):
        limited.run_batch(source, rows, max_new_runs=2)
    assert not target.exists()
    receipt = replace(remote, max_upload_bytes=size).submit(source, "a")
    cached = replace(remote, max_upload_bytes=0)
    assert cached.submit(source, "a", max_new_runs=0) == receipt
    assert not cached.preview(source, rows)["over_upload_limit"]
    assert cached.run_batch(source, rows, max_new_runs=1)["a"]["run_id"] == receipt["run_id"]


def test_known_return_space_is_checked_for_the_entire_batch(source, target, remote, monkeypatch):
    rows = {"a": [], "b": ["--load", "2"], "c": ["--load", "3"]}
    for key in ("a", "b"):
        remote.submit(source, key, arguments=rows[key])
    plan = remote.preview(source, rows)
    monkeypatch.setattr(transport, "free_space", lambda root: plan["verified_result_bytes"] - 1)
    monkeypatch.setattr(Target, "_transfer", lambda *a: pytest.fail("unexpected transfer"))
    with pytest.raises(ValueError, match="SPACE"):
        remote.run_batch(source, rows, max_new_runs=1)
    assert not (target / "c").exists()


def test_replay_verifies_local_without_downloading_again(source, target, remote, monkeypatch):
    receipt = remote.submit(source, "one")
    root = remote.fetch(receipt, source / "returns")
    monkeypatch.setattr(Target, "_transfer", lambda *a: pytest.fail("transferred twice"))
    monkeypatch.setattr(transport, "_verified", lambda *a, **kw: pytest.fail("reread remote fields"))
    assert remote.fetch(receipt, root.parent) == root
    (root / "field.h5").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SEAL"):
        remote.fetch(receipt, root.parent)


def test_download_budget_recovers_before_starting_jobs(source, target, remote, monkeypatch):
    requests = {"next": ["2"], "first": []}
    receipt = remote.submit(source, "first")
    limit = replace(remote, max_download_bytes=0)
    plan = limit.preview(source, requests)
    size = plan["verified_result_bytes"]
    assert size > 0 and plan["unreturned_bytes"] == {"first": size}
    assert plan["verified_local"] == []
    with monkeypatch.context() as check:
        check.setattr(Target, "_transfer", lambda *a: pytest.fail("unexpected transfer"))
        with pytest.raises(ValueError, match="BUDGET"):
            limit.run_batch(source, requests, max_new_runs=1)
    assert not (target / "next").exists()
    returned = replace(remote, max_download_bytes=size).fetch(receipt, source / "结果")
    assert limit.preview(source, requests)["verified_local"] == ["first"]
    assert limit.preview(source, requests)["unreturned_bytes"] == {}
    assert limit.run(source, "first", max_new_runs=0)["run_id"] == receipt["run_id"]
    (returned / "field.h5").write_bytes(b"xxxx")
    with pytest.raises(ValueError, match="SEAL"):
        remote.run_batch(source, requests, max_new_runs=1)
    assert not (target / "next").exists()


@pytest.mark.parametrize("intact", [True, False])
def test_preview_counts_only_verified_transfer_savings(source, remote, monkeypatch, intact):
    receipt = remote.submit(source, "one")
    destination = source / "结果"
    transfer = Target._transfer

    def interrupt(self, direction, folder, remote, names):
        transfer(self, direction, folder, remote, ["field.h5"])
        raise ConnectionError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(Target, "_transfer", interrupt)
        with pytest.raises(ConnectionError):
            remote.fetch(receipt, destination)
    saved, = destination.glob(".transfer-*/*")
    count = saved.stat().st_size
    if not intact:
        saved.write_bytes(b"!" * count)
    unchanged = saved.read_bytes()
    target = replace(remote, max_download_bytes=0)
    plan = target.preview(source, {"one": []})
    assert saved.read_bytes() == unchanged
    assert plan["recoverable_bytes"] == {"one": count if intact else 0}
    needed = plan["unreturned_bytes"]["one"] - (count if intact else 0)
    assert plan["download_bytes"] == {"one": needed}
    assert plan["over_download_limit"] == ["one"]
    actual = []

    def track(self, direction, folder, remote, names):
        transfer(self, direction, folder, remote, names)
        actual.extend((folder / n).stat().st_size for n in names)

    monkeypatch.setattr(Target, "_transfer", track)
    replace(target, max_download_bytes=needed).fetch(receipt, destination)
    assert sum(actual) == needed
    assert target.preview(source, {"one": []})["download_bytes"] == {}


@pytest.mark.parametrize("valid", [True, False])
def test_resume_checks_prefix_and_debits_only_missing_bytes(source, remote, monkeypatch, valid):
    receipt = remote.submit(source, "one")
    destination = source / "结果"

    def interrupt(self, direction, folder, remote, names):
        (folder / "field.h5").write_bytes(b"te" if valid else b"XX")
        raise ConnectionError("cut")

    with monkeypatch.context() as patch:
        patch.setattr(Target, "_transfer", interrupt)
        with pytest.raises(ConnectionError):
            remote.fetch(receipt, destination)
    report = remote.preview(source, {"one": []})
    used = 2 if valid else 0
    assert report["recoverable_bytes"] == {"one": used}
    required = report["verified_result_bytes"] - used
    with pytest.raises(ValueError, match="BUDGET"):
        replace(remote, max_download_bytes=required - 1).fetch(receipt, destination)
    transfer = Target._transfer

    def check(self, direction, folder, remote, names):
        assert "field.h5" in names
        saved = folder / "field.h5"
        assert saved.exists() == valid
        if valid:
            assert saved.read_bytes() == b"te"
        transfer(self, direction, folder, remote, names)

    monkeypatch.setattr(Target, "_transfer", check)
    result = replace(remote, max_download_bytes=required).fetch(receipt, destination)
    assert verify_manifest(result / "result.json").verified


def test_prefix_queries_never_read_unpublished_files(source, remote):
    receipt = remote.submit(source, "one")
    for name, count in (("result.json", 1), ("../secret", 1), ("field.h5", 4), ("field.h5", -1)):
        with pytest.raises(ValueError, match="offset"):
            remote._call("fetch", "one", receipt=receipt, offsets={name: count})


def test_target_requirements_reuse_project_contract(source, target, remote, monkeypatch):
    report = SimpleNamespace(solver_ready=True, check_requirements=lambda names: [
        {"name": name, "status": "available" if name == "petsc" else "unknown"} for name in names])
    monkeypatch.setattr(worker, "_probe", lambda: (report, "runtime"))
    check = remote.check(source, requires=["petsc"])
    assert check["preflight"] == "passed" and check["model_support"] == "unknown"
    assert remote.check(source, requires=["missing"])["preflight"] == "blocked"
    (source / "agentfem.toml").write_text('[project]\nrequires_agentfem=">=9999"')
    refused = remote.check(source)
    assert refused["preflight"] == "blocked" and "AFM-PROJECT-VERSION" in refused["project_errors"][0]
    assert not target.exists()


@pytest.mark.parametrize("value", [True, -1, float("inf"), float("nan")])
def test_invalid_remote_controls_do_not_submit(source, target, remote, value):
    with pytest.raises(ValueError, match="BUDGET"):
        replace(remote, max_download_bytes=value)
    with pytest.raises(ValueError, match="BUDGET"):
        replace(remote, max_upload_bytes=value)
    for option in ("max_new_runs", "timeout", "wait"):
        with pytest.raises(ValueError, match="BUDGET"):
            remote.run(source, "one", **{option: value})
    assert not target.exists()


@pytest.mark.parametrize("status", ["failed", "cancelled", "timed_out"])
def test_remote_terminal_state_blocks_retries(source, target, remote, monkeypatch, status):
    def stop(job, receipt, plan):
        transport._execute(job, receipt, plan, runner=lambda *a: {
            "exit_code": 124 if status == "timed_out" else 15, "process_status": status})

    monkeypatch.setattr(worker, "_start", stop)
    receipt = remote.submit(source, "a", timeout=10)
    assert receipt["timeout_seconds"] == 10
    state = remote.status(receipt)
    assert state["status"] == status
    assert state["resources"]["wall_seconds"] >= 0
    assert remote.cancel(receipt) == state
    assert remote.preview(source, {"a": []})[status] == ["a"]
    with pytest.raises(RuntimeError, match="HANDOFF"):
        remote.fetch(receipt, source / "returns")
    with pytest.raises(RuntimeError, match="HANDOFF"):
        remote.run_batch(source, {"b": [], "a": []}, max_new_runs=1)
    assert not (target / "b").exists() and not (source / "returns").exists()


def test_changed_worktree_blocks_claim(source, target, remote, monkeypatch):
    real = Target._transfer

    def unexpected(*args):
        real(*args)
        stage, = target.glob(".upload-*")
        (stage / "project/steel/unexpected.py").write_text("unregistered")

    monkeypatch.setattr(Target, "_transfer", unexpected)
    with pytest.raises(ValueError, match="CHANGED"):
        remote.submit(source, "bad")
    assert not list(target.iterdir())


def test_wsl_reconnect_and_resume_verified_prefix(source, target, remote, monkeypatch):
    from agentfem._handoff_wsl import WSLTarget

    server = WSLTarget("Ubuntu-24.04", "/opt/af/bin/python", "/jobs")
    monkeypatch.setattr(WSLTarget, "_directory",
                        lambda self, path: files.local(target, path.removeprefix("/jobs/")))
    receipt = server.submit(source, "first", assets=["材料表.csv"])
    assert (target / "first/project/steel/材料表.csv").read_text() == "42"
    client = replace(server, max_upload_bytes=0)
    assert client.status("first")["receipt"] == receipt
    outputs = source / "结果"
    transfer = WSLTarget._transfer

    def interrupt(self, direction, folder, path, names):
        assert direction == "get" and "field.h5" in names
        (folder / "field.h5").write_bytes(b"te")
        raise InterruptedError("client closed")

    with monkeypatch.context() as partial:
        partial.setattr(WSLTarget, "_transfer", interrupt)
        with pytest.raises(InterruptedError):
            client.fetch(receipt, outputs)
    assert not (outputs / receipt["run_id"]).exists()
    plan = client.preview(source, {"first": []}, assets=["材料表.csv"])
    assert plan["new_runs"] == 0 and plan["recoverable_bytes"]["first"] == 2
    offsets = []

    def resume(self, direction, folder, path, names):
        offsets.append((folder / "field.h5").stat().st_size)
        transfer(self, direction, folder, path, names)

    monkeypatch.setattr(WSLTarget, "_transfer", resume)
    limited = replace(client, max_download_bytes=plan["download_bytes"]["first"])
    saved = limited.fetch(receipt, outputs)
    assert (saved / "field.h5").read_bytes() == b"test"
    assert limited.fetch(receipt, outputs) == saved and offsets == [2]
    assert json.loads((outputs / "latest.json").read_text()) == {"run_id": "newer"}


def test_wsl_requires_explicit_linux_workspace(tmp_path):
    from agentfem._handoff_wsl import WSLTarget

    for root in ("/mnt/c/Windows", "/jobs/../data", "/tmp/data:stream", "/jobs/aux"):
        with pytest.raises(ValueError):
            WSLTarget("Ubuntu", "/env/python", root)
    target = WSLTarget("Ubuntu-24.04", "/opt/one env/bin/python", "/home/work space")
    for remote in ("/home/work space2/output", "/home/work space/../x"):
        with pytest.raises(ValueError):
            target._directory(remote)
    if sys.platform != "win32":
        with pytest.raises(ValueError, match="WSL2-HOST"):
            target.status("lost")


@pytest.mark.parametrize("producer", ["/tmp/compute A", r"C:\work\compute A", r"\\server\jobs\compute A"])
def test_foreign_absolute_links_follow_the_selected_local_run(monkeypatch, producer):
    from pathlib import PurePosixPath, PureWindowsPath
    from agentfem import project

    source = PurePosixPath(producer) if producer.startswith("/") else PureWindowsPath(producer)
    original = source / "outputs" / "case-1"
    for receiver in (PurePosixPath("/review"), PureWindowsPath("D:/review")):
        # Use the receiver's path semantics even on a different CI host.
        monkeypatch.setattr(project, "Path", type(receiver))
        latest = {"schema": "agentfem.latest-run", "directory_name": "case-1"}
        execution = {"schema": project.RUN_SCHEMA, "output_directory": str(original)}
        for key, filename in (("execution_record", "execution.json"), ("result_manifest", "result.json")):
            latest[key] = execution[key] = str(original / filename)
            local = receiver / "case-1" / filename
            assert project._record_target(receiver / "latest.json", latest, key) == local
            assert project._record_target(receiver / "case-1/execution.json", execution, key) == local


def test_keyboard_interrupt_reuses_confirmed_bytes_on_retry(source, remote, monkeypatch):
    receipt = remote.submit(source, "one")
    destination = source / "结果"

    def interrupt(self, direction, folder, remote, names):
        (folder / "field.h5").write_bytes(b"te")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Target, "_transfer", interrupt)
        with pytest.raises(KeyboardInterrupt):
            remote.fetch(receipt, destination)
    assert not (destination / receipt["run_id"]).exists()
    plan = remote.preview(source, {"one": []})
    assert plan["recoverable_bytes"] == {"one": 2}
    assert plan["new_runs"] == 0
    assert remote.fetch(receipt, destination).name == receipt["run_id"]


def test_interrupted_upload_discards_only_unclaimed_staging(source, target, remote, monkeypatch):
    existing = remote.submit(source, "first")
    with monkeypatch.context() as patch:
        def stop(*args):
            raise KeyboardInterrupt

        patch.setattr(Target, "_transfer", stop)
        with pytest.raises(KeyboardInterrupt):
            remote.submit(source, "second")
    assert list(target.iterdir()) == [target / "first"]
    assert remote.status("first")["receipt"] == existing


def test_changed_timeout_rejected_before_batch_side_effects(source, target, remote):
    first = remote.submit(source, "old", timeout=30)
    assert remote.submit(source, "old", max_new_runs=0) == first
    assert remote.submit(source, "old", timeout=30) == first
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.submit(source, "old", timeout=60)
    with pytest.raises(ValueError, match="CONFLICT"):
        remote.run_batch(source, {"new": [], "old": []}, max_new_runs=1, timeout=60)
    assert not (target / "new").exists()
    assert not (source / "结果" / first["run_id"]).exists()


@pytest.fixture
def remote_cli(tmp_path, monkeypatch, capsys, remote):
    from agentfem.cli import main

    path = tmp_path / "targets.toml"
    path.write_text('[lab]\nssh = "workstation"\npython = "/opt/af/bin/python"\nroot = "/jobs"\n')
    monkeypatch.setenv("AGENTFEM_TARGETS", str(path))

    def run(action, *args, code=0):
        result = main(["remote", action, "lab", "--json", *args])
        data = json.loads(capsys.readouterr().out)
        assert result == code, data
        return data
    return run


def test_remote_cli_recovery(source, target, remote_cli, monkeypatch, tmp_path):
    run = remote_cli
    monkeypatch.chdir(source.parent)
    options = ("plate", "--project", source.name, "--asset", "材料表.csv")
    arguments = ("--", "--json", "--timeout", "not a number", "two words")
    assert run("status", "plate", code=1)["status"] == "not_found"
    assert run("cancel", "plate", code=1)["status"] == "not_found"
    assert not (target / "plate").exists()
    first = run("run", *options, "--detach", *arguments)
    assert first["next"] == ["agentfem", "remote", "fetch", "lab", "plate", "--project", str(source)]
    elsewhere = tmp_path / "new terminal"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert not (source / "结果" / first["run_id"]).exists()
    plan = json.loads((target / "plate/inputs.json").read_text())
    assert plan["arguments"] == list(arguments[1:])
    assert "材料表.csv" in plan["files"]
    assert run("status", "plate")["run_id"] == first["run_id"]
    # Cancellation after success reports the real outcome, not a false cancellation.
    assert run("cancel", "plate", code=1)["status"] == "completed"
    result = run("fetch", *first["next"][4:])
    assert Path(result["record"]).parent == source / "结果" / first["run_id"]
    monkeypatch.chdir(source.parent)
    assert run("run", *options, *arguments)["record"] == result["record"]
    (source / "材料表.csv").write_text("changed")
    assert run("run", *options, *arguments, code=1)["error"]["code"] == "AFM-HANDOFF-CONFLICT"
    (source / "agentfem.toml").write_text('[project]\nname="other"\n')
    assert run("fetch", "plate", "--project", str(source), code=1)["error"]["code"] == "AFM-HANDOFF-CONFLICT"
    assert json.loads((source / "结果/latest.json").read_text())["run_id"] == "newer"


def test_remote_cli_followup_display(monkeypatch):
    import shlex
    from agentfem import _remote_cli

    command = ["agentfem", "remote", "fetch", "lab", "plate", "--project", "中文 O'Brien $steel"]
    monkeypatch.setattr(_remote_cli, "os", SimpleNamespace(name="posix"))
    assert shlex.split(_remote_cli._display(command)) == command
    monkeypatch.setattr(_remote_cli, "os", SimpleNamespace(name="nt"))
    assert _remote_cli._display(command).endswith("--project '中文 O''Brien $steel'")


def test_remote_cli_followup_after_interruption(source, remote_cli, monkeypatch):
    remote_cli("run", "check-id", "--project", str(source), "--detach")
    with monkeypatch.context() as interrupted:
        def lost(*args, **kwargs):
            raise KeyboardInterrupt

        interrupted.setattr(Target, "_call", lost)
        wait = remote_cli("fetch", "check-id", "--project", str(source), code=1)
    assert wait["status"] == "unconfirmed"
    assert wait["next"] == ["agentfem", "remote", "status", "lab", "check-id", "--project", str(source)]
    status = remote_cli("status", *wait["next"][4:])
    assert status["next"] == ["agentfem", "remote", "fetch", "lab", "check-id", "--project", str(source)]
    assert not (source / "结果" / status["run_id"]).exists()
    assert remote_cli("fetch", *status["next"][4:])["run_id"] == status["run_id"]


def test_remote_cli_disconnected(remote_cli, monkeypatch):
    def lost(*a, **kw):
        raise ConnectionError("AFM-SSH-CHANNEL: disconnected")

    monkeypatch.setattr(Target, "_call", lost)
    state = remote_cli("status", "work", code=1)
    assert state["status"] == "unconfirmed"
    assert state["next"] == ["agentfem", "remote", "status", "lab", "work"]
    assert state["error"]["code"] == "AFM-SSH-CHANNEL"


def test_remote_discovery_is_offline(monkeypatch, capsys):
    from agentfem.cli import main

    monkeypatch.setattr(Target, "_call", lambda *a, **kw: pytest.fail("unexpected connection"))
    assert main(["capabilities", "workflow", "--json"]) == 0
    commands = json.loads(capsys.readouterr().out)["remote_commands"]
    assert set(commands) == {"check", "run", "status", "fetch", "cancel"}
    assert commands["fetch"] == "agentfem remote fetch TARGET ID --json"


def test_remote_cli_target_policy(tmp_path, monkeypatch, remote_cli):
    from agentfem._remote_cli import _target
    from agentfem._handoff_wsl import WSLTarget

    path = tmp_path / "targets.toml"
    valid = '[lab]\nwsl="Ubuntu"\npython="/usr/bin/python"\nroot="/jobs"\n'
    path.write_text(valid, encoding="utf-8-sig")
    assert isinstance(_target("lab"), WSLTarget)
    for malformed in (b"[lab", b"\xff\xfe"):
        path.write_bytes(malformed)
        assert remote_cli("status", "work", code=1)["error"]["code"] == "AFM-REMOTE-CONFIG"
    for extra in ('ssh="lab"', 'password="bad"', 'threads=false'):
        path.write_text(valid + extra)
        assert remote_cli("status", "work", code=1)["status"] == "failed"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTFEM_TARGETS", "targets.toml")
    assert remote_cli("status", "work", code=1)["error"]["code"] == "AFM-REMOTE-CONFIG"


def test_missing_ssh_is_a_local_setup_error(monkeypatch, source):
    from agentfem import _handoff_ssh

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(_handoff_ssh.subprocess, "run", missing)
    server = Target("lab", "/env/bin/python", "/jobs")
    with pytest.raises(ValueError, match="AFM-SSH-CLIENT: OpenSSH client"):
        server.status("test")
    with pytest.raises(ValueError, match="AFM-SSH-CLIENT: OpenSSH sftp"):
        server._transfer("put", source, "/jobs/test", ["case.py"])
