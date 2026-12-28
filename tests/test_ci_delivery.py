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
    assert "*release-hashes" in audit
    hashes = publish["verify"].split("&release-hashes", 1)[1].split("&release-env", 1)[0]
    for output in ("wheel_sha256", "source_sha256", "revision"):
        assert f"needs.build.outputs.{output}" in hashes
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
    assert f"group: [{', '.join(ci_serial.WORKERS)}]" in test["serial-regression"]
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
    for i in range(len(ci_serial.GROUPS) - 3):
        (tests / f"test_worker_{i}.py").write_text("def test_work(): pass\n")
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


def test_pr_capacity_retry_validates_head_and_rejects_unrelated_failures(monkeypatch):
    from tools import retry_release_runner as helper

    sha = "b" * 40
    run = dict(head_sha=sha, event="pull_request", path=".github/workflows/test.yml",
               pull_requests=[dict(number=4, head=dict(sha=sha))], status="completed",
               conclusion="failure", run_attempt=1)
    mac = dict(name=helper.PR_MAC, id=12, labels=["macos-15"], conclusion="cancelled",
               head_sha=sha, run_attempt=1, runner_name="", steps=[], runner_id=0)
    checks = [dict(name=name, conclusion="success") for name in (
        "Linux solver and MPI", *(f"Serial regression ({g})" for g in ci_serial.WORKERS),
        "Portable Linux native distribution")]
    checks += [dict(name="Verify serial coverage and both platforms", conclusion="skipped"),
               dict(name="fenicsx", conclusion="failure"), mac]
    jobs = dict(total_count=len(checks), jobs=checks)
    assert helper.eligible_job(run, jobs, sha) is None
    assert helper.eligible_job(run, jobs, sha, pr=5) is None
    assert helper.eligible_job(run, jobs, sha, pr=4) == 12
    for key, value in (("path", ".github/workflows/publish-pypi.yml"), ("event", "push"),
                       ("status", "in_progress"), ("pull_requests", []), ("run_attempt", 3)):
        assert helper.eligible_job(dict(run, **{key: value}), jobs, sha, pr=4) is None
    for worker in ci_serial.WORKERS:
        missing = [j for j in checks if j["name"] != f"Serial regression ({worker})"]
        assert helper.eligible_job(run, dict(total_count=len(missing), jobs=missing), sha, pr=4) is None
    for index, check in enumerate(checks):
        rows = list(checks)
        rows[index] = dict(check, conclusion="cancelled" if check["name"] == "fenicsx" else "failure")
        assert helper.eligible_job(run, dict(jobs, jobs=rows), sha, pr=4) is None
    pull = dict(state="open", head=dict(sha=sha, repo=dict(full_name=helper.REPO)))
    data = {"actions/runs/1": run, "actions/runs/1/jobs?per_page=100": jobs, "pulls/4": pull,
            "check-runs/12/annotations": [dict(annotation_level="failure", message=helper.CAPACITY)]}
    calls = []
    monkeypatch.setattr(helper, "api", data.__getitem__)
    monkeypatch.setattr(helper.subprocess, "run", lambda command, **kwargs: calls.append(command))
    helper.retry(1, sha, apply=False, pr=4)
    assert not calls
    helper.retry(1, sha, apply=True, pr=4)
    assert calls == [["gh", "run", "rerun", "1", "--repo", helper.REPO, "--job", "12"]]
    pull["state"] = "closed"
    with pytest.raises(SystemExit, match="pull request changed"):
        helper.retry(1, sha, apply=True, pr=4)
    pull["state"] = "open"
    pull["head"]["sha"] = "new"
    with pytest.raises(SystemExit, match="pull request changed"):
        helper.retry(1, sha, apply=True, pr=4)
    assert len(calls) == 1


@pytest.mark.parametrize("pr", [None, 4])
def test_unix_capacity_retry_requires_the_matching_linux_evidence(pr):
    from tools import retry_release_runner as helper

    sha = "a" * 40
    run = dict(head_sha=sha, status="completed", conclusion="failure", run_attempt=1)
    if pr:
        prefix = ""
        run.update(event="pull_request", path=".github/workflows/unix-conda.yml",
                   pull_requests=[dict(number=pr, head=dict(sha=sha))])
    else:
        prefix = "native-unix / "
        run.update(event="push", path=".github/workflows/publish-pypi.yml", head_branch="v0.6.3")
    linux = dict(name=prefix + "native (ubuntu-latest)", conclusion="success")
    mac = dict(name=prefix + "native (macos-15)", id=12, labels=["macos-15"],
               conclusion="cancelled", head_sha=sha, run_attempt=1, runner_id=0,
               runner_name="", steps=[])
    audit = dict(name=prefix + "parity", conclusion="skipped")
    jobs = dict(total_count=3, jobs=[linux, mac, audit])
    assert helper.eligible_job(run, jobs, sha, pr=pr) == 12
    for row, key, value in ((linux, "conclusion", "skipped"), (mac, "steps", [{}]),
                            (mac, "name", "unrelated"), (audit, "conclusion", "failure")):
        rows = [dict(r, **{key: value}) if r is row else r for r in jobs["jobs"]]
        assert helper.eligible_job(run, dict(jobs, jobs=rows), sha, pr=pr) is None


def test_whole_file_schedule_uses_costs_and_reserves_solver_time():
    # The solver group also handles native/MPI work.
    times = {f"t{i}": 100 for i in range(36)}
    groups = ci_serial.distribute(times)
    assert groups == ci_serial.distribute(dict(reversed(list(times.items()))))
    assert groups.keys() == times.keys()
    loads = {group: sum(times[p] for p in times if groups[p] == group)
             for group in ci_serial.GROUPS}
    assert loads["solver"] < loads["first"]
    loads["solver"] += ci_serial.SOLVER_SECONDS
    assert max(loads.values()) - min(loads.values()) <= 100
    minimum = {str(i): 10**i for i in range(len(ci_serial.GROUPS))}
    assert set(ci_serial.distribute(minimum).values()) == set(ci_serial.GROUPS)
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
    (tests / "third_test.py").touch()
    for worker in ci_serial.WORKERS:
        (tests / f"test_{worker}.py").touch()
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


def test_release_parallel_workers_certify_only_the_complete_candidate():
    release = jobs("publish-pypi.yml")
    build, solver = release["build"], release["verify"]
    workers, audit = release["regression"], release["foundation-audit"]
    assert "tools.ci_serial schedule /tmp/serial" in build
    assert "tools.ci_serial solver /tmp/serial" in solver
    assert f"group: [{', '.join(ci_serial.WORKERS)}, refinement]" in workers
    assert "tools.ci_serial plan /tmp/serial" in workers
    assert "tools.ci_serial ${{ matrix.group }} /tmp/serial" in workers
    assert "if: matrix.group == 'refinement'" in workers
    assert 'AGENTFEM_REQUIRE_TEST5H_REFINEMENT: "1"' in workers
    assert "-k spatial_refinement" in workers
    for worker in (solver, workers):
        assert "needs: build" in worker
        assert "continue-on-error" not in worker
        assert "--validated complete_serial" not in worker
    assert "pattern: serial-coverage-*" in audit
    assert "merge-multiple: true" in audit
    assert audit.index("tools.ci_serial audit") < audit.index("--validated complete_serial")
    assert "release-linux-inputs" in solver and "release-linux-inputs" in audit


def test_windows_release_consumes_the_immutable_source_and_checks_fresh_installs():
    caller = jobs("publish-pypi.yml")["native-windows"]
    assert "uses: ./.github/workflows/windows-conda.yml" in caller
    assert "needs.build.outputs.source_sha256" in caller
    assert "needs.build.outputs.revision" in caller
    assert "public_version" not in caller
    windows = jobs("windows-conda.yml")
    package = windows["package"]
    assert "name: python-package-distributions" in package
    assert package.index("if (!$env:EXPECTED_REVISION)") < package.index("python -m build --sdist")
    assert package.index("Get-FileHash $archive") < package.index("packaging/conda/stage.py")
    assert "git rev-parse HEAD" in package
    for name in ("package", "install", "clean"):
        assert "inputs.revision || github.sha" in windows[name]
        assert "continue-on-error" not in windows[name]
    for name in ("install", "clean"):
        assert "needs: package" in windows[name]
        assert "native-conda-channel" in windows[name]
        assert "conda-forge" in windows[name] and "tuna" in windows[name]


def test_operator_contract_reaches_installed_evidence_before_promotion():
    assert "tests/test_native_operator_contract.py" in classify_changes(
        ["src/agentfem/operators/elasticity.py"]).tests
    test = jobs("test.yml")
    assert "audit_dependencies.py --base" in test["change-scope"]
    release = jobs("publish-pypi.yml")
    for workflow, linux, mac in ((test, "linux-solver", "macos-foundation-platform"),
                                 (release, "verify", "foundation-verify")):
        for platform, job in (("linux", linux), ("macos", mac)):
            assert f"verify_stiffness.py petsc /tmp/operators-{platform}.txt" in workflow[job]
            assert f"operators-{platform}.txt" in workflow["foundation-audit"]
        audit = workflow["foundation-audit"]
        assert audit.index("verify_stiffness.py --compare") < audit.index("--validated complete_serial")
    assert "conda-evidence-conda-forge" in release["foundation-audit"]
    assert "agentfem-native-windows/stiffness.json" in release["foundation-audit"]
    assert "verify_stiffness.py" in (ROOT / "tests/windows/conda.ps1").read_text()


def test_native_pack_benchmarks_and_full_inventory_are_opt_in():
    install = jobs("windows-conda.yml")["install"]
    assert "inputs.full_inventory && !inputs.public_version && matrix.channel == 'conda-forge'" in install
    assert "inputs.reference_artifact && !inputs.public_version && matrix.channel == 'conda-forge'" in install
    assert install.index(r"Get-FileHash D:\reference.zip") < install.index("benchmark_form_pack.py doctor")
    assert "structural_acceptance.ps1" in install
    assert "D:/audit/projects/**/outputs/**" in install


def test_windows_archives_keep_all_template_payloads():
    # New output roles (audit records, model IR, checkpoints) must survive download.
    for workflow, job, root in (("windows-conda.yml", "install", "audit"),
                                ("windows-portable-acceptance.yml", "acceptance", "check")):
        paths = {line.strip() for line in jobs(workflow)[job].splitlines()}
        assert f"D:/{root}/templates/*/outputs/**" in paths
        assert f"D:/{root}/inventory.json" in paths


def test_optional_project_exchange_reuses_one_native_source_and_installed_clients():
    native = jobs("windows-conda.yml")
    acceptance = jobs("platform-acceptance.yml")
    wheel = jobs("platform-wheel.yml")["installed-wheel"]
    assert "if: inputs.handoff" in native["exchange"] and "needs: install" in native["exchange"]
    assert "platform-candidate-source" in native["package"] and "handoff-origin" in native["install"]
    assert "handoff-origin" in wheel and "check_host_exchange.py solve" in wheel
    assert "needs: [linux, macos]" in acceptance["receive"]
    for job in ("receive", "wsl2"):
        assert "receive.ps1" in acceptance[job] and "native-conda-channel" in acceptance[job]
        assert "handoff-verified-" in acceptance[job]


def test_unix_conda_authenticates_release_source_and_compares_installed_packages():
    caller = jobs("publish-pypi.yml")["native-unix"]
    assert "revision: ${{ needs.build.outputs.revision }}" in caller
    assert "source_sha256: ${{ needs.build.outputs.source_sha256 }}" in caller
    workflow = jobs("unix-conda.yml")
    build, parity = (workflow[k] for k in ("native", "parity"))
    assert build.index("shasum -a 256 -c") < build.index("packaging/conda/stage.py")
    assert "git rev-parse HEAD" in build and "python-package-distributions" in build
    assert "os: [ubuntu-latest, macos-15]" in build and "source: [" not in build
    assert build.count("name: unix-channel-${{ matrix.os }}") == 2
    assert build.index("rattler-build build") < build.index("path: ${{ runner.temp }}/candidate")
    assert "run: &verify-channel" in build and "run: *verify-channel" in build
    assert "!cancelled() && steps.manager.outcome == 'success'" in build
    assert "--version" in build and "--candidate" in build and "--numerical" in build
    for channel in ("conda-forge", "tuna"):
        assert f"SOURCE: {channel}" in build and f"/evidence/{channel}" in build
        assert "name: unix-verified-${{ matrix.os }}-" + channel in build
    assert "needs: native" in parity and "verify_stiffness.py --compare" in parity
    for job in (build, parity):
        assert "inputs.revision || github.sha" in job and "continue-on-error" not in job
