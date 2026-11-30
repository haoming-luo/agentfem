# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-usable onboarding must never infer success or repair user state."""
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "packaging/runtime/setup_environment.py"
spec = importlib.util.spec_from_file_location("environment_setup", SCRIPT)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    base = tmp_path / "Miniforge 中文 [test]"
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(setup, "manager_path", lambda requested: base / "bin/mamba")
    monkeypatch.setattr(setup, "manager_run_options", lambda manager: [] if Path(manager).name == "conda" else ["--no-rc", "--json=false"])
    inventory = {"envs": []}
    monkeypatch.setattr(setup, "probe_json", lambda cmd, **kwargs: inventory if "list" in cmd else {"base environment": str(base)})
    args = setup.parser().parse_args(["--channel", "tuna", "--state-root", str(tmp_path / "state")])
    return args, base, inventory


def test_default_only_plans_one_channel_and_jit_toolchain(environment, tmp_path):
    args, base, _ = environment
    plan = setup.make_plan(args)
    assert plan["action"] == "create_then_verify"
    assert not plan["environment_changed"] and not plan["runtime_verified"]
    command = plan["package_command"]
    assert command.count("--channel") == 1
    assert "--no-rc" in command and "--override-channels" in command
    assert {"c-compiler", "cxx-compiler", "python=3.11", "fenics-dolfinx=0.11"} <= set(command)
    assert {"scipy>=1.11", "matplotlib-base", "gmsh>=4.11", "python-gmsh>=4.11"} <= set(command)
    assert command[command.index("--prefix") + 1] == str(base / "envs/agentfem-env")
    assert not base.exists() and not (tmp_path / "state").exists()


def test_existing_named_environment_is_reused_even_outside_default_prefix(environment):
    args, base, inventory = environment
    old = base.parent / "elsewhere/agentfem-env"
    (old / "conda-meta").mkdir(parents=True)
    (old / "conda-meta/history").touch()
    inventory["envs"] = [str(old)]
    plan = setup.make_plan(args)
    assert plan["action"] == "verify_existing" and plan["package_command"] is None
    assert plan["request"]["prefix"] == str(old)


def test_ambiguous_and_incomplete_existing_environment_are_not_repaired(environment):
    args, base, inventory = environment
    inventory["envs"] = [str(base / "envs/agentfem-env"), str(base / "other/agentfem-env")]
    with pytest.raises(setup.SetupError, match="Several"):
        setup.make_plan(args)
    inventory["envs"] = []
    prefix = base / "envs/agentfem-env"
    prefix.mkdir(parents=True)
    marker = prefix / "important.txt"
    marker.write_text("keep")
    with pytest.raises(setup.SetupError, match="not a complete"):
        setup.make_plan(args)
    assert marker.read_text() == "keep"


@pytest.mark.parametrize("option,value", [("--version", "0.4.4;echo bad"), ("--environment", "../base")])
def test_request_rejects_command_or_path_expressions(environment, option, value):
    args, _, _ = environment
    setattr(args, option[2:].replace("-", "_"), value)
    with pytest.raises(setup.SetupError):
        setup.make_plan(args)


def test_conda_route_does_not_receive_mamba_only_option(environment, monkeypatch):
    args, base, _ = environment
    monkeypatch.setattr(setup, "manager_path", lambda requested: base / "bin/conda")
    args.version = "0.4.3"
    args.prefix = str(base / "envs/exact")
    plan = setup.make_plan(args)
    assert "--no-rc" not in plan["package_command"]
    assert "agentfem=0.4.3" in plan["package_command"]
    args.prefix = str(base)
    with pytest.raises(setup.SetupError, match="base environment"):
        setup.make_plan(args)


class FakeRuntime:
    def __init__(self, prefix, fail=None, version="0.4.3"):
        self.prefix, self.fail, self.version = Path(prefix), fail, version
        self.commands = []

    def __call__(self, cmd, **kwargs):
        self.commands.append(cmd)
        assert "PYTHONPATH" not in kwargs["env"]
        if self.fail and self.fail in cmd:
            kwargs["stdout"].write("simulated failure; retained for diagnosis")
            return subprocess.CompletedProcess(cmd, 1)
        data = {"status": "passed"}
        if "-c" in cmd:
            data = {"prefix": str(self.prefix), "version": self.version, "runtime_version": self.version,
                    "python_executable": str(self.prefix / 'bin/python'),
                    "imported_package": str(self.prefix / 'lib/python/site-packages/agentfem/__init__.py'),
                    "distribution_package": str(self.prefix / 'lib/python/site-packages/agentfem')}
        if "workspace" in cmd:
            data = {"protected_from_distribution_removal": True}
        if "doctor" in cmd:
            data = {"solver_ready": True, "mpi": {"compatible": True},
                    "execution": {"python_executable": str(self.prefix / 'bin/python'),
                                  "imported_package": str(self.prefix / 'lib/python/site-packages/agentfem'),
                                  "installed_distribution": str(self.prefix / 'lib/python/site-packages/agentfem'),
                                  "runtime_version": self.version}}
        if "agentfem" in cmd and cmd[cmd.index("agentfem") + 1] == "run":
            data = {"status": "completed"}
        if "verify" in cmd:
            data = {"verified": True}
        kwargs["stdout"].write(json.dumps(data))
        return subprocess.CompletedProcess(cmd, 0)


def make_run(environment, tmp_path, **fake_args):
    args, _, _ = environment
    plan = setup.make_plan(args)
    root = tmp_path / "attempt"
    root.mkdir()
    fake = FakeRuntime(plan["request"]["prefix"], **fake_args)
    return setup.SetupRun(plan, root, json_output=True, runner=fake), fake


def test_create_to_first_solve_records_each_stage_and_does_not_need_activation(environment, tmp_path, monkeypatch):
    environment[0].first_solve = True
    monkeypatch.setenv("PYTHONPATH", "/wrong/source/checkout")
    run, fake = make_run(environment, tmp_path)
    run.execute()
    report = json.loads((run.root / "status.json").read_text())
    assert report["status"] == "completed" and report["first_solve_verified"]
    assert report["environment_changed"]
    assert "--dry-run" in fake.commands[0] and "--yes" in fake.commands[1]
    assert all([arg for arg in cmd if arg not in ('--no-rc', '--json=false')][1:4] ==
               ["run", "--prefix", run.plan["request"]["prefix"]] for cmd in fake.commands[2:])
    names = [r["name"] for r in report["stages"]]
    assert names[-4:] == ["project_create", "project_check", "first_solve", "result_verify"]
    assert all(Path(r["log"]).is_file() for r in report["stages"])


@pytest.mark.parametrize("failure", ["--dry-run", "--yes", "doctor", "workspace", "init", "check", "verify"])
def test_failed_stage_stops_without_fallback_or_false_success(environment, tmp_path, failure):
    environment[0].first_solve = True
    run, fake = make_run(environment, tmp_path, fail=failure)
    with pytest.raises(setup.SetupError):
        run.execute()
    report = json.loads((run.root / "status.json").read_text())
    assert report["status"] == "failed" and not report["first_solve_verified"]
    assert failure in fake.commands[-1]
    assert report["stages"][-1]["status"] == "failed"
    assert "simulated failure" in Path(report["stages"][-1]["log"]).read_text()


def test_same_version_label_is_not_permission_to_ignore_requested_identity(environment, tmp_path):
    args, _, _ = environment
    args.version = "0.4.4"
    run, fake = make_run(environment, tmp_path, version="0.4.3")
    with pytest.raises(setup.SetupError, match="differs from the request"):
        run.execute()
    assert "doctor" not in fake.commands[-1]
    assert run.report["error_code"] == "AFM-SETUP-IDENTITY"


def test_existing_environment_has_no_package_transactions(environment, tmp_path):
    args, base, _ = environment
    prefix = base / "envs/agentfem-env"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta/history").touch()
    run, fake = make_run(environment, tmp_path)
    run.execute()
    assert all('run' in cmd and 'create' not in cmd for cmd in fake.commands)
    assert not run.report["environment_changed"]


def test_installation_stops_after_readiness_without_project_or_simulation(environment, tmp_path):
    run, fake = make_run(environment, tmp_path)
    run.execute()
    report = json.loads((run.root / "status.json").read_text())
    assert report["status"] == "completed"
    assert report["runtime_verified"] is True
    assert report["request"]["first_solve"] is False
    assert report["first_solve_verified"] is False
    assert report["next_action"] == "offer_optional_first_example"
    assert "first_project" not in report
    assert not (run.root / "first-solve").exists()
    assert [s["name"] for s in report["stages"]] == [
        "package_plan", "environment_create", "installed_identity", "doctor", "workspace"]
    agent_commands = [c[c.index("agentfem") + 1] for c in fake.commands if "agentfem" in c and 'run' in c]
    assert agent_commands == ["doctor", "workspace"]


@pytest.mark.parametrize("example", [False, True])
def test_completion_message_distinguishes_installation_from_example(environment, tmp_path, monkeypatch, capsys, example):
    args = environment[0]
    args.first_solve = example
    plan = setup.make_plan(args)
    monkeypatch.setattr(setup, "make_plan", lambda _: plan)
    monkeypatch.setattr(setup, "run_logged", FakeRuntime(plan["request"]["prefix"]))
    flags = ["--apply", "--state-root", str(tmp_path / "main-state")]
    if example:
        flags.append("--first-solve")
    assert setup.main(flags) == 0
    message = capsys.readouterr().out
    assert "installation complete" in message
    assert ("Requested example: verified" in message) is example
    assert ("Would you like to try" in message) is not example


def test_lock_releases_after_failure_without_deleting_file(tmp_path):
    path = tmp_path / "setup.lock"
    with setup.setup_lock(path):
        with pytest.raises(setup.SetupError, match="Another"):
            with setup.setup_lock(path):
                pytest.fail("Duplicate setup admitted")
    with setup.setup_lock(path):
        assert path.exists()


def test_timeout_records_failed_stage_not_running(environment, tmp_path):
    run, _ = make_run(environment, tmp_path)
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)
    run.runner = timeout
    with pytest.raises(setup.SetupError, match="time budget"):
        run.execute()
    assert run.report["stages"][-1]["status"] == "failed"
    assert run.report["error_code"] == "AFM-SETUP-TIMEOUT"


def test_real_owned_process_timeout(tmp_path):
    with (tmp_path / "process.log").open("w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            setup.run_logged([sys.executable, "-c", "import time;time.sleep(30)"],
                             stdout=log, stderr=subprocess.STDOUT, text=True, timeout=.1, check=False)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_host_cancellation_records_interruption_and_restores_signal_handlers(environment, tmp_path, sig):
    run, _ = make_run(environment, tmp_path)
    previous = signal.getsignal(sig)
    def interrupted(cmd, **kwargs):
        signal.raise_signal(sig)
    run.runner = interrupted
    with pytest.raises(KeyboardInterrupt):
        with setup.interruptible_setup():
            run.execute()
    assert signal.getsignal(sig) == previous
    report = json.loads((run.root / "status.json").read_text())
    assert report["status"] == "interrupted"
    assert report["stages"][-1]["status"] == "failed"
    assert signal.Signals(sig).name in report["message"]


def test_source_cli_help_does_not_import_numerical_stack():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "--apply" in result.stdout
    assert "import agentfem" not in SCRIPT.read_text()


@pytest.mark.parametrize("stage", ["doctor", "workspace", "project_check", "first_solve", "result_verify"])
def test_exit_zero_without_matching_evidence_is_not_acceptance(environment, tmp_path, monkeypatch, stage):
    environment[0].first_solve = True
    monkeypatch.setattr(setup.platform, "release", lambda: "microsoft-standard-WSL2")
    run, _ = make_run(environment, tmp_path)
    original = run.stage
    def inconsistent(name, *a, **kw):
        value = original(name, *a, **kw)
        return {} if name == stage else value
    run.stage = inconsistent
    with pytest.raises(setup.SetupError):
        run.execute()
    assert not run.report["first_solve_verified"]
    assert run.report["current_stage"] == stage
    assert run.report["stages"][-1]["status"] == "failed"
    assert not run.report["stages"][-1]["evidence_validated"]


def test_json_evidence_is_separate_from_stderr(environment, tmp_path):
    run, _ = make_run(environment, tmp_path)
    # Use the real child-process runner: a warning must not corrupt stdout JSON.
    run.runner = setup.run_logged
    data = run.stage("fixture", [sys.executable, "-c",
        "import sys;print('{\"verified\":true}');print('diagnostic warning',file=sys.stderr)"],
        json_result=True)
    assert data == {"verified": True}
    record = run.report["stages"][-1]
    assert "diagnostic warning" in Path(record["stderr_log"]).read_text()
    assert "diagnostic warning" not in Path(record["log"]).read_text()


@pytest.mark.parametrize("value", ["[]", "null", "not-json"])
def test_invalid_json_evidence_stops_with_structured_failure(environment, tmp_path, value):
    run, _ = make_run(environment, tmp_path)
    def invalid(cmd, **kwargs):
        kwargs["stdout"].write(value)
        return subprocess.CompletedProcess(cmd, 0)
    run.runner = invalid
    with pytest.raises(setup.SetupError) as error:
        run.stage("invalid", ["fixture"], json_result=True)
    assert error.value.code == "AFM-SETUP-EVIDENCE"
    assert run.report["stages"][-1]["status"] == "failed"


def test_failed_solve_recheck_uses_existing_environment(environment, tmp_path):
    environment[0].first_solve = True
    run, fake = make_run(environment, tmp_path, fail="verify")
    with pytest.raises(setup.SetupError):
        run.execute()
    prefix = Path(run.plan["request"]["prefix"])
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta/history").touch()
    attempt = tmp_path / "retry"
    attempt.mkdir()
    retry = setup.SetupRun(setup.make_plan(environment[0]), attempt,
                           json_output=True, runner=FakeRuntime(prefix))
    retry.execute()
    assert retry.report["status"] == "completed"
    assert retry.plan["package_command"] is None
    assert json.loads((run.root / "status.json").read_text())["status"] == "failed"


def test_error_record_storage_failure_does_not_hide_original_error(environment, tmp_path, monkeypatch):
    run, _ = make_run(environment, tmp_path, fail="doctor")
    original = run.save
    def save():
        if run.report["status"] == "failed":
            raise OSError("disk full")
        original()
    monkeypatch.setattr(run, "save", save)
    with pytest.raises(setup.SetupError, match="doctor failed"):
        run.execute()
    assert "STATE-WRITE" in run.report["recording_error"]


def test_micromamba_is_supported_without_config_environment_conflicts(environment, monkeypatch):
    args, base, _ = environment
    monkeypatch.setattr(setup, 'manager_path', lambda _: base / 'bin/micromamba')
    monkeypatch.setenv('CONDARC', '/shared/condarc')
    monkeypatch.setenv('MAMBARC', '/shared/mambarc')
    monkeypatch.setenv('MAMBA_JSON', 'true')
    monkeypatch.setenv('PYTHONUSERBASE', '/shared/python')
    monkeypatch.setenv('HTTPS_PROXY', 'http://proxy.example:8080')
    before = dict(setup.os.environ)
    plan = setup.make_plan(args)
    assert '--no-rc' in plan['package_command']
    cmd = setup.SetupRun(plan,base,json_output=True).command('agentfem','doctor','--json')
    assert cmd.index('--no-rc') < cmd.index('run')
    assert cmd.index('--json=false') < cmd.index('run')
    assert cmd[-1] == '--json'  # The child still receives its own JSON flag.
    env = setup.clean_environment(manager=plan['request']['manager'])
    assert not {'CONDARC','MAMBARC','MAMBA_JSON','PYTHONUSERBASE'} & env.keys()
    assert env['PYTHONNOUSERSITE'] == '1' and env['HTTPS_PROXY'] == before['HTTPS_PROXY']
    assert dict(setup.os.environ) == before
    run = setup.SetupRun(plan,base,json_output=True)
    assert run.report['execution_prefix'][-len(run.command()):] == run.command()
    assert 'PYTHONPATH' in run.report['execution_prefix']
    assert 'CONDARC' in run.report['execution_prefix']
    assert 'MAMBA_JSON' in run.report['execution_prefix']
    assert 'MAMBA_JSON' in run.report['ignored_environment_variables']
    assert '/shared/condarc' not in json.dumps(run.report)
    # Conda has no --no-rc conflict; retain its explicitly selected config.
    assert setup.clean_environment(manager=base/'bin/conda')['CONDARC'] == before['CONDARC']


def test_existing_micromamba_precedes_classic_conda(tmp_path, monkeypatch):
    manager = tmp_path/'micromamba'; manager.touch(); manager.chmod(0o755)
    monkeypatch.setattr(setup.shutil, 'which', lambda name: str(manager) if name=='micromamba' else None)
    assert setup.manager_path(None) == manager


def test_root_cloud_environment_is_supported_but_wsl_uses_ordinary_account(environment, monkeypatch):
    args, _, _ = environment
    monkeypatch.setattr(setup.os, 'geteuid', lambda: 0)
    monkeypatch.delenv('WSL_INTEROP', raising=False)
    monkeypatch.setattr(setup.platform, 'release', lambda: '6.8.0-cloud')
    assert setup.make_plan(args)['action'] == 'create_then_verify'
    monkeypatch.setattr(setup.platform, 'release', lambda: '6.6.0-microsoft-standard-WSL2')
    with pytest.raises(setup.SetupError) as error:
        setup.make_plan(args)
    assert error.value.code == 'AFM-SETUP-ACCOUNT'


@pytest.mark.parametrize('key', ['imported_package','distribution_package','python_executable','runtime_version'])
def test_matching_version_cannot_hide_external_package_origin(environment, tmp_path, key):
    import io
    run, fake = make_run(environment, tmp_path)
    def shadowed(cmd, **kwargs):
        if '-c' not in cmd:
            return fake(cmd, **kwargs)
        output = kwargs['stdout']
        kwargs['stdout'] = io.StringIO()
        result = fake(cmd, **kwargs)
        data = json.loads(kwargs['stdout'].getvalue())
        data[key] = 'wrong-version' if key=='runtime_version' else str(tmp_path/'shared/agentfem')
        output.write(json.dumps(data))
        return result
    run.runner = shadowed
    with pytest.raises(setup.SetupError) as error:
        run.execute()
    assert error.value.code == 'AFM-SETUP-IDENTITY'
    assert run.report['status'] == 'failed'
    assert run.report['stages'][-1]['name'] == 'installed_identity'


@pytest.mark.parametrize("error_number", [95, 30, 13])
def test_unsupported_environment_storage_stops_before_package_transaction(environment, tmp_path, monkeypatch, error_number):
    run, fake = make_run(environment, tmp_path)
    def unsupported(*args, **kwargs):
        raise OSError(error_number, "injected storage limitation")
    monkeypatch.setattr(setup.Path, "symlink_to", unsupported)
    with pytest.raises(setup.SetupError) as error:
        run.execute()
    assert error.value.code == "AFM-SETUP-FILESYSTEM"
    assert not fake.commands
    assert not run.report["environment_changed"]
    assert run.report["current_stage"] == "environment_storage"
    assert run.report["next_action"] == "choose_writable_symlink_capable_environment_storage"
    assert not list(tmp_path.glob(".agentfem-storage-*"))


def test_environment_storage_probe_preserves_requested_path_and_cleans_only_its_files(tmp_path):
    marker = tmp_path / "important.txt"; marker.write_text("keep")
    target = tmp_path / "not-created" / "envs" / "agentfem"
    result = setup.check_environment_storage(target)
    assert result == {"status": "passed", "checked_directory": str(tmp_path), "symbolic_links": True}
    assert marker.read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["important.txt"]


@pytest.mark.parametrize("field,value,code", [
    ("execution.python_executable", "/foreign/bin/python", "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution.imported_package", "/foreign/lib/agentfem", "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution.installed_distribution", "/foreign/lib/agentfem", "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution.runtime_version", "0.0.0", "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution.environment_prefix", None, "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution.environment_consistent", False, "AFM-SETUP-DOCTOR-IDENTITY"),
    ("execution", [], "AFM-SETUP-DOCTOR-IDENTITY"),
    ("process_exit_observed", False, "AFM-SETUP-DOCTOR-IDENTITY"),
    ("process_return_code", 2, "AFM-SETUP-DOCTOR-IDENTITY"),
    ("mpi.compatible", False, "AFM-SETUP-MPI"),
    ("mpi", None, "AFM-SETUP-MPI"),
])
def test_ready_from_a_foreign_or_inconsistent_doctor_is_not_installation_acceptance(
    environment, tmp_path, field, value, code,
):
    import io
    _, base, _ = environment
    prefix = base / "envs/agentfem-env"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta/history").touch()
    marker = prefix / "keep.txt"; marker.write_text("unchanged")
    run, fake = make_run(environment, tmp_path)
    def inconsistent(cmd, **kwargs):
        if "doctor" not in cmd:
            return fake(cmd, **kwargs)
        output = kwargs["stdout"]
        kwargs["stdout"] = io.StringIO()
        result = fake(cmd, **kwargs)
        data = json.loads(kwargs["stdout"].getvalue())
        parts = field.split(".")
        container = data if len(parts) == 1 else data[parts[0]]
        container[parts[-1]] = value
        output.write(json.dumps(data))
        return result
    run.runner = inconsistent
    with pytest.raises(setup.SetupError) as failure:
        run.execute()
    assert failure.value.code == code
    assert run.report["status"] == "failed" and not run.report["runtime_verified"]
    assert not run.report["environment_changed"]
    assert run.report["stages"][-1]["name"] == "doctor"
    assert marker.read_text() == "unchanged"


@pytest.mark.parametrize("version,native", [
    ("mamba 1.5.8\nconda 24.3.0\n", False),
    ("mamba 0.27.0\n", False),
    ("2.5.0\n", True),
    ("mamba 2.10.0\n", True),
])
def test_mamba_cli_dialect_follows_the_actual_version(tmp_path, monkeypatch, version, native):
    manager = tmp_path / "mamba"
    monkeypatch.setenv("MAMBA_JSON", "true")
    def probe(command, **kwargs):
        assert command == [str(manager), "--version"]
        assert "MAMBA_JSON" not in kwargs["env"]
        return subprocess.CompletedProcess(command, 0, stdout=version)
    monkeypatch.setattr(setup.subprocess, "run", probe)
    assert setup.manager_run_options(manager) == (["--no-rc", "--json=false"] if native else [])
    assert setup.os.environ["MAMBA_JSON"] == "true"


def test_unknown_manager_version_stops_without_guessing_a_native_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k:
        subprocess.CompletedProcess(a[0], 0, stdout="unrecognised wrapper output"))
    with pytest.raises(setup.SetupError) as failure:
        setup.manager_run_options(tmp_path / "mamba")
    assert failure.value.code == "AFM-SETUP-MANAGER-VERSION"


def test_legacy_mamba_plan_and_handoff_do_not_use_native_only_flags(environment, tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "manager_run_options", lambda manager: [])
    run, _ = make_run(environment, tmp_path)
    assert "--no-rc" not in run.plan["package_command"]
    run.execute()
    assert run.command("agentfem", "doctor", "--json")[-1] == "--json"
    assert not {"--no-rc", "--json=false"} & set(run.report["execution_prefix"])
    assert run.report["runtime_verified"]


def test_wsl_interop_signal_requires_the_same_workspace_protection_as_the_kernel(environment, tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "release", lambda: "6.8.0-cloud")
    monkeypatch.setenv("WSL_INTEROP", "/run/WSL/interop")
    run, _ = make_run(environment, tmp_path)
    original = run.stage
    def unprotected(name, *args, **kwargs):
        result = original(name, *args, **kwargs)
        return {"protected_from_distribution_removal": False} if name == "workspace" else result
    run.stage = unprotected
    with pytest.raises(setup.SetupError) as failure:
        run.execute()
    assert failure.value.code == "AFM-SETUP-WORKSPACE"
