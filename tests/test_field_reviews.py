"""No external network, model package, HPC credentials or FE solve required."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from agentfem import _handoff, learning, project, results, verification
from agentfem._handoff_ssh import Target


def _rod(revision="bar-v1"):
    spec = learning.FieldSignature(
        layout="bar:end",
        inputs=[learning.FieldEncoding("force", "input", "N", shape=())],
        outputs=[learning.FieldEncoding("tip", "output", "m", shape=(1,))],
    )
    return spec.bind(
        lambda q: {"tip": q["force"][:, None] * 0.03}, revision=revision, signature=spec
    )


def decision(force=1000, *, revision="bar-v1"):
    model = _rod(revision)
    spec = model.signature
    q = {"force": np.array([force])}
    result = learning.route_fields(
        q,
        model=model,
        domain=lambda q: False,
        check=lambda *_: pytest.fail(),
        policy_id="material-1",
    )
    assert result.request_id == spec.request_id(q)
    return result


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "agentfem.toml").write_text('[project]\nname="rod"\n')
    (source / "case.py").write_text(
        "raise AssertionError('unexpected project execution')"
    )
    (source / "data.txt").write_text("1")
    (source / "private.json").write_text("never copy")
    launches = []

    def solve(workspace, run_id, args):
        launches.append(run_id)
        if "fail" in args:
            return 1
        run = project.RunContext.create(
            project.ProjectConfig.load(workspace), run_id=run_id
        ).prepare()
        result = results.SimulationResult("reference")
        result.add_quantity("tip", 0.01, unit="m")
        result.metadata["field_request_id"] = decision(
            5 if "wrong" in args else 1000
        ).request_id
        if "unchecked" not in args:
            claim = verification.VerificationClaim.compare(
                name="displacement",
                observable="tip",
                actual=0.01,
                expected=0.01,
                reference="closed form",
                relative_tolerance=1e-6,
            )
            result.add_verification(verification.report(claim))
        run.publish(result)
        return 0

    monkeypatch.setattr(_handoff, "_launch", solve)
    book = learning.FieldReviews.create(tmp_path / "book.sqlite", calls=1)
    job = book.plan(decision(), source, arguments=["1000"], assets=["data.txt"])
    return book, job, tmp_path / "target", launches


def test_offline_restart_no_resolve_and_no_implicit_acceptance(setup, tmp_path):
    book, job, target, launches = setup
    assert book.remaining == 1 and not target.exists()
    with pytest.raises(PermissionError):
        book.submit(job, target=target)
    with pytest.raises(TypeError):
        book.submit(job, target=target, authorize=1)
    assert not launches and book.remaining == 1
    receipt = book.submit(job, target=target, authorize=True)
    assert not (target / job.job_id / "project" / "rod" / "private.json").exists()
    assert book.remaining == 0 and len(launches) == 1
    book = learning.FieldReviews(tmp_path / "book.sqlite", calls=1)
    assert book.submit(job, target=target) == receipt
    with pytest.raises(RuntimeError, match="PENDING"):
        book.inspect(job)
    folder = book.fetch(job, target=target)
    assert folder == book.fetch(job, target=target)
    assert not (folder.parent / "latest.json").exists()
    target.rename(tmp_path / "offline")
    assert book.inspect(job)["status"] == "unchecked"
    assert book.inspect(job, check=lambda *_: False)["status"] == "inconclusive"
    answer = book.inspect(
        job, check=lambda record, _: record["quantity_records"][0]["unit"] == "m"
    )
    assert answer["accepted"] and answer["run_id"] == receipt["run_id"]
    assert "private" not in json.dumps(answer)
    assert len(launches) == 1
    (folder / "result.json").write_text("{}")
    with pytest.raises(ValueError):
        book.inspect(job)


def test_changing_model_policy_target_or_allowance(setup, tmp_path):
    book, job, target, launches = setup
    assert decision(revision="v2").request_id == job.request_id
    book.submit(job, target=target, authorize=True)
    with pytest.raises(ValueError, match="allowance"):
        learning.FieldReviews(tmp_path / "book.sqlite", calls=10)
    with pytest.raises(ValueError, match="another target"):
        book.submit(job, target=tmp_path / "changed", authorize=True)
    with pytest.raises(PermissionError, match="exhausted"):
        book.submit(replace(job, policy_id="rev2"), target=target, authorize=True)
    other = replace(job, model_id=decision(revision="v2").model_id)
    with pytest.raises(KeyError):
        book.fetch(other, target=target)
    with pytest.raises(ValueError, match="CHANGED"):
        book.submit(replace(job, arguments=("1001",)), target=target, authorize=True)
    (job.source / "data.txt").write_text("2")
    with pytest.raises(ValueError, match="CHANGED"):
        book.fetch(job, target=target)
    assert len(launches) == 1


def test_lost_reply_after_commit(setup, monkeypatch):
    book, job, target, launches = setup
    submit = _handoff._submit

    def drop(*args, **kwargs):
        submit(*args, **kwargs)
        raise ConnectionError()

    with monkeypatch.context() as m:
        m.setattr(_handoff, "_submit", drop)
        with pytest.raises(ConnectionError):
            book.submit(job, target=target, authorize=True)
    assert book.submit(job, target=target)["run_id"] == launches[0]
    assert len(launches) == 1 and book.remaining == 0


def test_changed_input_during_fetch_never_promotes_result(setup, monkeypatch):
    book, job, target, _ = setup
    receipt = book.submit(job, target=target, authorize=True)
    receive = _handoff._receive

    def edit(*args, **kwargs):
        (job.source / "data.txt").write_text("not the submitted input")
        return receive(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_handoff, "_receive", edit)
        with pytest.raises(ValueError, match="CHANGED"):
            book.fetch(job, target=target)
    assert not (job.source / "outputs" / receipt["run_id"]).exists()
    (job.source / "data.txt").write_text("1")
    book.fetch(job, target=target)
    assert book.inspect(job)["run_id"] == receipt["run_id"]


def test_prelaunch_interruption_never_retries_implicitly(setup, monkeypatch):
    book, job, target, launches = setup
    with monkeypatch.context() as m:

        def stop(*args):
            raise KeyboardInterrupt

        m.setattr(_handoff, "_submit", stop)
        with pytest.raises(KeyboardInterrupt):
            book.submit(job, target=target, authorize=True)
    with pytest.raises(RuntimeError, match="AFM-REVIEW-UNKNOWN"):
        book.submit(job, target=target, authorize=True)
    assert book.remaining == 0 and not launches


def test_offline_restore_no_project_model_network_or_backend(setup, tmp_path):
    book, job, target, launches = setup
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)
    target.rename(tmp_path / "disconnected")
    record = job.summary()
    path = tmp_path / "book.sqlite"
    before = path.stat().st_mtime_ns
    code = """
import json, sys
sys.modules.update(dict.fromkeys(["mpi4py", "dolfinx", "torch", "ufl",
                                  "petsc4py", "agentfem_learning", "neuralop"]))
def block(event, args):
    if event in ("socket.connect", "subprocess.Popen"):
        raise AssertionError(event)
sys.addaudithook(block)
from agentfem import learning
job = learning.FieldReviews.restore(json.loads(sys.argv[1]), "source",
                                   arguments=["1000"], assets=["data.txt"])
book = learning.FieldReviews("book.sqlite", calls=1)
print(json.dumps(book.inspect(job)))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, json.dumps(record)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    answer = json.loads(result.stdout)
    assert answer["run_id"] == launches[0] and answer["status"] == "unchecked"
    assert path.stat().st_mtime_ns == before
    for altered in ({"schema": "v2"}, {"model_id": "other"}, {"extra": "value"}):
        with pytest.raises(ValueError, match="CHANGED"):
            book.restore(
                {**record, **altered},
                job.source,
                arguments=job.arguments,
                assets=job.assets,
            )
    with pytest.raises(ValueError, match="CHANGED"):
        book.restore(record, job.source, arguments=job.arguments)


def test_failed_solve_and_lost_target(setup):
    book, job, target, launches = setup
    failed = book.plan(decision(), job.source, arguments=["fail"])
    receipt = book.submit(failed, target=target, authorize=True)
    with pytest.raises(RuntimeError, match="HANDOFF-FAILED"):
        book.fetch(failed, target=target)
    target.rename(target.with_name("offline"))
    assert book.submit(failed, target=target, authorize=True) == receipt
    assert not target.exists() and len(launches) == 1 and book.remaining == 0


@pytest.mark.parametrize("option", ["wrong", "unchecked"])
def test_integrity_is_not_scientific_acceptance(setup, option):
    book, job, target, _ = setup
    job = book.plan(decision(), job.source, arguments=[option])
    book.submit(job, target=target, authorize=True)
    if option == "wrong":
        with pytest.raises(ValueError, match="REVIEW-REQUEST"):
            book.fetch(job, target=target)
    else:
        book.fetch(job, target=target)
        assert (
            book.inspect(job, check=lambda *_: pytest.fail())["status"] == "unverified"
        )


def test_distinct_concurrent_reviews_share_allowance(setup, tmp_path):
    _, job, target, launches = setup

    def launch(i):
        book = learning.FieldReviews(tmp_path / "book.sqlite", calls=1)
        try:
            return book.submit(
                replace(job, policy_id=f"revision-{i}"), target=target, authorize=True
            )
        except PermissionError:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = list(pool.map(launch, range(10)))
    assert len(launches) == sum(r is not None for r in responses) == 1


def test_simulated_remote_lost_response_no_second_launch(setup, monkeypatch):
    book, job, _, launches = setup
    target = Target("configured", "/usr/bin/python", "/work")
    receipt = {
        "request": job.job_id,
        "digest": job.digest,
        "project": job.project,
        "run_id": "remote",
    }

    def launch(*args, **kwargs):
        launches.append(1)
        raise ConnectionError("lost")

    monkeypatch.setattr(Target, "_submit", launch)
    monkeypatch.setattr(Target, "status", lambda self, key: {"receipt": receipt})
    with pytest.raises(ConnectionError):
        book.submit(job, target=target, authorize=True)
    assert book.submit(job, target=target) == receipt
    assert len(launches) == 1 and book.remaining == 0


def test_recover_checks_original_thread_allowance(setup, monkeypatch):
    book, job, _, _ = setup
    target = Target("configured", "/usr/bin/python", "/work", threads=1)
    record = {
        "request": job.job_id,
        "digest": job.digest,
        "project": job.project,
        "run_id": "remote",
        "threads": 4,
    }

    def lose_response(*args):
        raise ConnectionError("dropped")

    monkeypatch.setattr(Target, "_submit", lose_response)
    monkeypatch.setattr(Target, "status", lambda *_: {"receipt": record})
    with pytest.raises(ConnectionError):
        book.submit(job, target=target, authorize=True)
    with pytest.raises(ValueError, match="threads"):
        book.submit(job, target=target)
    assert book.remaining == 0


def test_no_allowance_reset_after_loss_or_empty_file(tmp_path):
    path = tmp_path / "controller ?.sqlite"
    with pytest.raises(FileNotFoundError):
        learning.FieldReviews(path, calls=1)
    assert not path.exists()
    with pytest.raises(ValueError):
        learning.FieldReviews.create(path, calls=True)
    assert not path.exists()
    path.touch()
    with pytest.raises(ValueError, match="AFM-REVIEW-LEDGER"):
        learning.FieldReviews(path, calls=1)
    with pytest.raises(FileExistsError):
        learning.FieldReviews.create(path, calls=1)
    assert path.read_bytes() == b""


def test_exclusive_creation_without_replacing_spent_budget(setup, tmp_path):
    book, job, target, launches = setup
    path = tmp_path / "book.sqlite"
    book.submit(job, target=target, authorize=True)
    with pytest.raises(FileExistsError):
        learning.FieldReviews.create(path, calls=10)
    assert book.remaining == 0 and len(launches) == 1
    file_id = book.ledger_id
    opened = learning.FieldReviews(path, calls=1, expected_ledger=file_id)
    assert opened.remaining == 0
    path.rename(tmp_path / "old.sqlite")
    with pytest.raises(FileNotFoundError):
        learning.FieldReviews(path, calls=1, expected_ledger=file_id)
    new = learning.FieldReviews.create(path, calls=1)
    assert new.ledger_id != file_id
    with pytest.raises(ValueError, match="identity"):
        learning.FieldReviews(path, calls=1, expected_ledger=file_id)
    with pytest.raises(ValueError, match="identity"):
        book.submit(replace(job, policy_id="other"), target=target, authorize=True)
    assert new.remaining == 1 and len(launches) == 1


@pytest.mark.parametrize(
    "change",
    [
        "DELETE FROM reviews",
        "UPDATE budget SET used=0",
        "UPDATE budget SET calls=3",
        "UPDATE reviews SET receipt=NULL",
        "UPDATE reviews SET publication='{}'",
        "UPDATE reviews SET job='bad'",
        "UPDATE reviews SET target='changed'",
        "PRAGMA user_version=9",
        "DROP TABLE reviews",
    ],
)
def test_ledger_tampering_never_authorizes_more_solves(setup, tmp_path, change):
    from contextlib import closing

    book, job, target, launches = setup
    path = tmp_path / "book.sqlite"
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(change)
    for op in [
        lambda: learning.FieldReviews(path, calls=1),
        lambda: book.submit(job, target=target, authorize=True),
        lambda: book.inspect(job, check=lambda *_: True),
        lambda: book.remaining,
    ]:
        with pytest.raises(ValueError, match="AFM-REVIEW-LEDGER"):
            op()
    assert len(launches) == 1


def test_zeroed_spent_file_stays_empty(setup, tmp_path):
    book, job, target, launches = setup
    book.submit(job, target=target, authorize=True)
    path = tmp_path / "book.sqlite"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="AFM-REVIEW-LEDGER"):
        learning.FieldReviews(path, calls=1)
    with pytest.raises(ValueError, match="AFM-REVIEW-LEDGER"):
        book.submit(job, target=target, authorize=True)
    assert len(launches) == 1 and path.stat().st_size == 0


def test_legacy_ledger_reopens_for_offline_history_only(setup, tmp_path):
    from contextlib import closing

    book, job, target, launches = setup
    receipt = book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)
    legacy = tmp_path / "archive.sqlite"
    with closing(sqlite3.connect(legacy)) as db, db:
        db.execute("CREATE TABLE budget (id INTEGER PRIMARY KEY,calls INTEGER)")
        db.execute(
            "CREATE TABLE reviews (job TEXT PRIMARY KEY,target TEXT NOT NULL,receipt TEXT,publication TEXT)"
        )
        db.execute("INSERT INTO budget VALUES (1,2)")
        db.execute("ATTACH DATABASE ? AS current", (str(tmp_path / "book.sqlite"),))
        db.execute(
            "INSERT INTO reviews SELECT job,target,receipt,publication FROM current.reviews"
        )
    before = legacy.read_bytes()
    archived = learning.FieldReviews(legacy, calls=2)
    assert archived.ledger_id is None
    assert archived.inspect(job)["run_id"] == receipt["run_id"]
    with pytest.raises(ValueError, match="identity"):
        learning.FieldReviews(legacy, calls=2, expected_ledger=book.ledger_id)
    with pytest.raises(PermissionError, match="legacy"):
        archived.submit(replace(job, policy_id="v2"), target=target, authorize=True)
    with pytest.raises(PermissionError, match="legacy"):
        archived.fetch(job, target=target)
    assert len(launches) == 1 and before == legacy.read_bytes()


def test_first_creator_only(tmp_path):
    path = tmp_path / "audit.sqlite"

    def create(i):
        try:
            return learning.FieldReviews.create(path, calls=i).ledger_id
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        uids = list(pool.map(create, range(1, 13)))
    (winner,) = [id_ for id_ in uids if id_ is not None]
    n = uids.index(winner) + 1
    assert learning.FieldReviews(path, calls=n, expected_ledger=winner).remaining == n


def test_charges_are_readable_without_contact_or_execution(
    setup, tmp_path, monkeypatch
):
    book, job, target, launches = setup
    assert book.summary()["jobs"] == {}
    book.submit(job, target=target, authorize=True)
    before = book.summary()
    assert before["jobs"] == {job.job_id: "receipt"}
    before["jobs"].clear()
    book.fetch(job, target=target)
    target.rename(tmp_path / "unavailable")
    job.source.rename(tmp_path / "project-offline")
    path = tmp_path / "book.sqlite"
    last = path.stat().st_mtime_ns
    monkeypatch.setattr(_handoff, "_submit", lambda *_: pytest.fail("restarted"))
    status = learning.FieldReviews(
        path, calls=1, expected_ledger=book.ledger_id
    ).summary()
    assert status == {
        "schema": "agentfem.review-allowance.v1",
        "ledger_id": book.ledger_id,
        "inspection_only": False,
        "limit": 1,
        "reserved": 1,
        "remaining": 0,
        "jobs": {job.job_id: "published"},
    }
    assert path.stat().st_mtime_ns == last
    assert len(launches) == 1 and str(tmp_path) not in json.dumps(status)


def test_missing_receipt_during_launch_is_not_retried(setup, tmp_path, monkeypatch):
    from threading import Event

    book, job, target, launches = setup
    submit = _handoff._submit
    pending = Event()
    release = Event()

    def delayed(*args, **kwargs):
        pending.set()
        assert release.wait(5)
        return submit(*args, **kwargs)

    monkeypatch.setattr(_handoff, "_submit", delayed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(book.submit, job, target=target, authorize=True)
        try:
            assert pending.wait(5)
            retry = learning.FieldReviews(
                tmp_path / "book.sqlite", calls=1, expected_ledger=book.ledger_id
            )
            assert retry.summary()["jobs"] == {job.job_id: "reserved"}
            with pytest.raises(RuntimeError, match="UNKNOWN"):
                retry.submit(job, target=target, authorize=True)
            assert retry.remaining == 0
        finally:
            release.set()
        receipt = running.result(timeout=10)
    assert book.submit(job, target=target) == receipt and len(launches) == 1


def test_late_return_requires_same_policy_model_request_and_unattempted_defer(setup):
    book, job, target, launches = setup
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)
    count = []

    def ok(*_):
        count.append(1)
        return True

    for row in (
        decision(2000),
        decision(revision="v2"),
        replace(decision(), policy_id="changed"),
        replace(
            decision(),
            status="deferred",
            reference_calls=1,
            reference_id="ref",
            reason="reference_inconclusive",
        ),
    ):
        with pytest.raises(ValueError, match="STALE"):
            book.inspect(job, check=ok, decision=row)
    assert not count
    for original in (decision(), decision().summary()):
        assert book.inspect(job, check=ok, decision=original)["accepted"]
    assert count == [1, 1] and len(launches) == 1


def test_project_changed_by_independent_check_does_not_pass(setup):
    book, job, target, _ = setup
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)

    def edit(*_):
        (job.source / "data.txt").write_text("2")
        return True

    with pytest.raises(ValueError, match="CHANGED"):
        book.inspect(job, check=edit)


def test_ledger_changed_during_check_does_not_pass(setup, tmp_path):
    book, job, target, _ = setup
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)

    def edit(*_):
        path = tmp_path / "book.sqlite"
        path.rename(tmp_path / "archive.sqlite")
        learning.FieldReviews.create(path, calls=1)
        return True

    with pytest.raises(ValueError, match="identity"):
        book.inspect(job, check=edit)


def test_review_on_current_release_must_survive_scientific_check(setup, tmp_path):
    book, job, target, launches = setup

    def samples(ids):
        q = {"force": np.asarray(ids, dtype=float)}
        return ids, q, {"tip": q["force"][:, None] * 0.03}

    model = _rod()
    parts = dict(
        training=("1",),
        validation=("2", "8"),
        calibration=("3", "4", "5", "6"),
        test=("7", "9"),
    )
    options = dict(
        models={"rod": model},
        training_ids=parts["training"],
        validation=samples(parts["validation"]),
        calibration_ids=parts["calibration"],
        test_ids=parts["test"],
        coverage=0.8,
        limits={"tip": {"worst_l2": 0.01}},
        objective=("tip", "worst_l2"),
        load_calibration=samples,
        partition_inputs={name: samples(ids)[1] for name, ids in parts.items()},
    )
    plan = learning.evaluate_fields(**options)
    report = learning.evaluate_fields(
        **options, load_test=samples, expected_plan=plan["plan_id"]
    )
    journal = learning.ModelReleases.create(
        tmp_path / "models.sqlite", project="rod", policy_id="v1"
    )
    live = journal.activate_fields(report, expected_evaluation=report["evaluation_id"])
    row = live.route(
        {"force": np.array([1000])},
        model=model,
        domain=lambda _: False,
        check=lambda *_: False,
    )
    job = book.plan(row, job.source, arguments=job.arguments, assets=job.assets)
    book.submit(job, target=target, authorize=True)
    book.fetch(job, target=target)

    def withdraw(*_):
        live.withdraw(model.model_id, reason="withdrawn during check")
        return True

    def ok(*_):
        return True

    assert book.inspect(job, decision=row, release=live, check=ok)["accepted"]
    with pytest.raises(ValueError, match="REVIEW-STALE"):
        book.inspect(job, decision=row, release=journal, check=ok)
    with pytest.raises(ValueError, match="deferred decision"):
        book.inspect(job, release=live, check=ok)
    with pytest.raises(TypeError, match="ModelReleases"):
        book.inspect(job, decision=row, release=live.summary(), check=ok)
    with pytest.raises(ValueError, match="MODEL-STALE"):
        book.inspect(job, decision=row.summary(), release=live, check=withdraw)
    with pytest.raises(ValueError, match="MODEL-STALE"):
        book.inspect(job, decision=row, release=live, check=lambda *_: pytest.fail())
    assert book.inspect(job, decision=row, check=ok)["accepted"]  # historical
    assert book.remaining == 0 and len(launches) == 1
