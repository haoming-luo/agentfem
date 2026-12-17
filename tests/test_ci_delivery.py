# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the serial coverage gate and the protected workflow boundaries."""

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from ci_validation_scope import classify_changes
from tools import ci_serial


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"


def jobs(file):
    source = (WORKFLOWS / file).read_text().split("\njobs:\n", 1)[1]
    return dict(re.findall(r"(?ms)^  ([\w-]+):\n(.*?)(?=^  [\w-]+:\n|\Z)", source))


def test_only_one_tag_entry_and_both_native_hosts_still_exercised():
    tags = [p.name for p in WORKFLOWS.glob("*.yml")
            if re.search(r"(?m)^    tags:", p.read_text().split("\njobs:", 1)[0])]
    assert tags == ["publish-pypi.yml"]
    publish = jobs(tags[0])
    mac, native = publish["foundation-verify"], publish["native-linux"]
    assert sum("runs-on: macos-" in job for job in publish.values()) == 1
    assert "platform: linux" in native and "platform-wheel.yml" in native
    assert "source_artifact: python-package-distributions" in native
    for job in (mac, native):
        assert "needs.build.outputs.source_sha256" in job
    for job in (mac, jobs("platform-wheel.yml")["installed-wheel"]):
        assert "AGENTFEM_GMP_PREFIX" in job and "agentfem._q1_native" in job
        assert "test_q1_convex_recovery.py" in job
        assert "--smoke --mpi-ranks 2" in job
    audit = publish["foundation-audit"]
    assert "needs.build.outputs.wheel_sha256" in audit
    assert "cmp dist/*.tar.gz" in audit and "jq -r .wheel_sha256" in audit
    assert "platform-promotion-snapshot" in audit
    assert "fresh-agent-release-trial" in jobs("platform-wheel.yml")["installed-wheel"]


def test_wsl_waits_only_for_the_linux_wheel():
    manual = jobs("platform-acceptance.yml")
    for platform in ("linux", "macos"):
        assert f"platform: {platform}" in manual[platform]
        assert "needs: candidate-source" in manual[platform]
        assert "platform-wheel.yml" in manual[platform]
    assert "needs: linux\n" in manual["wsl2"]
    assert "tested-platform-candidate-linux" in manual["wsl2"]
    assert "needs: [linux, macos, wsl2]" in manual["evidence-audit"]


def test_full_regression_branches_from_one_build_and_preserves_protected_check():
    test = jobs("test.yml")
    for job in ("serial-regression", "macos-foundation-platform", "portable-distribution"):
        assert "needs: release-candidate" in test[job]
    assert "tools.ci_serial plan" in test["serial-regression"]
    assert "tools.ci_serial schedule" in test["release-candidate"]
    assert "group: [first, second]" in test["serial-regression"]
    assert "tools.ci_serial ${{ matrix.group }}" in test["serial-regression"]
    assert "test-serial-${{ matrix.group }}" in test["serial-regression"]
    assert "with: *schedule-input" in test["linux-solver"]
    audit = test["foundation-audit"]
    assert audit.index("--require-complete") < audit.index("actions/cache/save")
    assert "github.event_name != 'pull_request'" in audit
    assert "tools.ci_serial solver" in test["linux-solver"]
    assert "needs.change-scope.outputs.level == 'core'" in test["linux-solver"]
    assert 'if [[ "$VALIDATION_LEVEL" == core ]]' in test["linux-solver"]
    assert "needs: [change-scope, linux-solver, foundation-audit]" in test["fenicsx"]
    assert "always()" in test["fenicsx"]
    assert "needs.linux-solver.result" in test["fenicsx"]
    assert "needs.foundation-audit.result" in test["fenicsx"]
    assert "continue-on-error" not in test["fenicsx"]
    assert classify_changes(["tools/retry_release_runner.py"]).tests == ("tests/test_ci_delivery.py",)
    for owner in ("tools/ci_serial.py", "tools/ci_serial_seconds.json", ".github/workflows/platform-wheel.yml",
                  ".github/workflows/test.yml"):
        assert classify_changes([owner]).level == "release"


def test_real_groups_discover_nested_files_and_reject_bad_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tests = tmp_path / "tests"
    (tests / "new").mkdir(parents=True)
    (tests / "new/test_nested.py").write_text("def test_nested(): pass\n")
    (tests / "test_abc.py").write_text("def test_first(): pass\n")
    (tests / "test_next.py").write_text("import pytest\ndef test_skip(): pytest.skip('mpi')\n")
    dist = tmp_path / "dist"
    dist.mkdir()
    for ext in ("whl", "tar.gz"):
        (dist / f"agentfem-fixture.{ext}").write_bytes(b"fixture")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "commit", "--allow-empty", "--no-gpg-sign", "-qm", "fixture"],
                   cwd=tmp_path, check=True)

    def run(group):
        return subprocess.run([sys.executable, str(ROOT / "tools/ci_serial.py"), group, "records"],
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)

    for group in ("schedule", "plan", *ci_serial.GROUPS, "audit"):
        result = run(group)
        assert result.returncode == 0, result.stdout + result.stderr
    records = tmp_path / "records"
    owner = json.loads((records / "schedule.json").read_text())["assignment"]["tests/test_next.py"]
    path = records / f"{owner}.json"
    record = json.loads(path.read_text())
    assert record["nodes"] == record["skipped"] == ["tests/test_next.py::test_skip"]
    expected = record["candidate"]
    for nodes in ([], record["nodes"] * 2, ["new"], record["nodes"] + ["tests/test_abc.py::test_first"]):
        path.write_text(json.dumps(dict(record, nodes=nodes)))
        with pytest.raises(ValueError):
            ci_serial.audit(records, expected)
    path.write_text(json.dumps(record))
    for field in ("revision", "wheel_sha256", "source_sha256"):
        with pytest.raises(ValueError, match="candidate"):
            ci_serial.audit(records, {**expected, field: "wrong"})
    path.write_text(json.dumps(dict(record, collection_skips=["unexpected.py"])))
    with pytest.raises(ValueError, match="Skipped modules"):
        ci_serial.audit(records, expected)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        ci_serial.audit(records, expected)
    (tests / "test_next.py").write_text("def test_broken(): assert False\n")
    assert run(owner).returncode == 1
    assert not path.exists()


def test_capacity_recovery_excludes_cancellations_test_failures_and_moved_tags(monkeypatch):
    from tools import retry_release_runner as helper

    sha = "b" * 40
    run = dict(head_sha=sha, event="push", head_branch="v0.5.4", status="completed",
               conclusion="failure", path=".github/workflows/publish-pypi.yml", run_attempt=1)
    mac = dict(name=helper.MAC, id=12, labels=["macos-15"], conclusion="cancelled",
               head_sha=sha, run_attempt=1, runner_name="", steps=[], runner_id=0)
    jobs = dict(total_count=1, jobs=[mac])
    assert helper.eligible_job(run, jobs, sha) == 12
    for changes in (dict(run_attempt=3), dict(conclusion="cancelled"), dict(head_sha="other"),
                    dict(event="pull_request"), dict(path="unexpected"), dict(status="queued")):
        assert helper.eligible_job({**run, **changes}, jobs, sha) is None
    for changes in (dict(steps=[{}]), dict(runner_id=1), dict(conclusion="failure"),
                    dict(runner_name="host"), dict(name="Publish verified distributions to PyPI")):
        assert helper.eligible_job(run, dict(total_count=1, jobs=[{**mac, **changes}]), sha) is None
    other = dict(total_count=2, jobs=[mac, dict(conclusion="failure")])
    assert helper.eligible_job(run, other, sha) is None

    data = {"actions/runs/1": run, "actions/runs/1/jobs?per_page=100": jobs,
            "check-runs/12/annotations": [{"annotation_level": "failure", "message": helper.CAPACITY}],
            "commits/v0.5.4": {"sha": sha}}
    calls = []
    monkeypatch.setattr(helper, "api", data.__getitem__)
    monkeypatch.setattr(helper.subprocess, "run", lambda command, **kwargs: calls.append(command))
    helper.retry(1, sha, apply=False)
    assert not calls
    helper.retry(1, sha, apply=True)
    assert len(calls) == 1 and calls[0][-2:] == ["--job", "12"]
    data["commits/v0.5.4"]["sha"] = "changed"
    with pytest.raises(SystemExit, match="tag changed"):
        helper.retry(1, sha, apply=True)
    data["check-runs/12/annotations"][0]["message"] = "Manually cancelled"
    with pytest.raises(SystemExit, match="capacity"):
        helper.retry(1, sha, apply=True)
    assert len(calls) == 1


def test_whole_file_schedule_uses_costs_and_reserves_solver_time():
    # Two groups run only pytest. The third also handles native/MPI work.
    times = {f"t{i}": 100 for i in range(36)}
    groups = ci_serial.distribute(times)
    assert groups == ci_serial.distribute(dict(reversed(list(times.items()))))
    assert groups.keys() == times.keys()
    loads = {group: sum(times[p] for p in times if groups[p] == group)
             for group in ci_serial.GROUPS}
    assert loads["solver"] < loads["first"]
    loads["solver"] += ci_serial.SOLVER_SECONDS
    assert max(loads.values()) - min(loads.values()) <= 100
    assert set(ci_serial.distribute({"x": 200, "y": 3, "z": 1}).values()) == set(ci_serial.GROUPS)
    with pytest.raises(ValueError, match="Insufficient"):
        ci_serial.distribute({"only": 2})


def test_bad_timings_and_removed_paths_cannot_change_discovery(tmp_path):
    history = tmp_path / "timings.json"
    files = ["tests/test_one.py", "tests/test_new.py", "tests/new/test_nested.py"]
    cold = ci_serial.estimates(files, history)
    for invalid in ("{", "null", "[]", '{"tests/test_one.py": NaN}'):
        history.write_text(invalid)
        assert ci_serial.estimates(files, history) == cold
    history.write_text(json.dumps({files[0]: 23, files[1]: -1, files[2]: True,
                                   "--collect-only": 200, "tests/removed.py": 11}))
    assert ci_serial.estimates(files, history) == {**cold, files[0]: 23}


def test_schedule_must_cover_current_files_and_candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tests = tmp_path / "tests"
    tests.mkdir()
    for f in ("test_a.py", "test_b.py", "third_test.py"):
        (tests / f).touch()
    candidate = {"revision": "123"}
    files = ci_serial.test_files()
    assignment = dict(zip(files, ci_serial.GROUPS))
    (tmp_path / "schedule.json").write_text(json.dumps({
        "candidate": candidate, "assignment": assignment,
    }))
    assert ci_serial.schedule_for(tmp_path, candidate)["assignment"] == assignment
    with pytest.raises(ValueError, match="schedule"):
        ci_serial.schedule_for(tmp_path, {"revision": "456"})
    (tests / "test_new.py").touch()
    with pytest.raises(ValueError, match="schedule"):
        ci_serial.schedule_for(tmp_path, candidate)
