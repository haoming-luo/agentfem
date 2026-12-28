from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfem import __version__, cli, materials, project, results, upgrades


@pytest.mark.parametrize('valid_report', [True, False])
def test_cli_paused_run_points_to_series_without_claiming_completion(tmp_path, capsys, valid_report):
    record = {'schema': 'agentfem.step-execution', 'status': 'paused', 'accepted_steps': 600,
              'visualization': {'primary_artifact': 'process_fields'},
              'artifacts': {'process_fields': 'fields.xdmf'}}
    text = json.dumps(record) if valid_report else '{invalid'
    (tmp_path/'agentfem.toml').write_text('[project]\nname="partial"\n')
    (tmp_path/'case.py').write_text(
        'from agentfem import project\n'
        'context = project.current_run()\n'
        f'context.artifact("report.json").write_text({text!r})\n'
        'context.write_execution("paused", structured_result=False)\n')
    assert cli.main(['run', '--project', str(tmp_path), '--name', 'partial']) == 0
    output = capsys.readouterr().out
    assert 'paused' in output
    assert 'not a completed scientific result' in output or 'no completed scientific result' in output
    if valid_report:
        assert 'accepted steps: 600' in output
        assert 'open in ParaView: fields.xdmf' in output


def test_cohesive_checkpoint_migration_is_explicit_and_nonmutating():
    source = {
        "schema": "agentfem.dof-mapped-cohesive-force.v3",
        "interface_identity": {"sha256": "physical-interface"},
        "law": {"mode": "normal", "initial_stiffness": 1000.0},
        "maximum_opening_by_key": {"facet:0": [0.1, 0.2]},
    }
    encoded = json.dumps(source, sort_keys=True)
    migrated = upgrades.migrate_cohesive_checkpoint(
        source,
        tangential="free",
    )
    assert json.dumps(source, sort_keys=True) == encoded
    assert migrated["schema"] == upgrades.COHESIVE_CHECKPOINT_SCHEMA
    assert migrated["interface_kinematics"] == "free"
    assert migrated["tangential_stiffness"] == 0.0
    assert migrated["state_by_field_and_key"] == {
        "maximum_opening": {"facet:0": [0.1, 0.2]}
    }
    with pytest.raises(ValueError, match="mixed-mode initiation"):
        upgrades.migrate_cohesive_checkpoint(
            source,
            tangential="mixed",
            acknowledge_physics_change=True,
        )


def test_project_config_and_run_context_are_portable(tmp_path):
    (tmp_path / "case.py").write_text("print('case')\n", encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        """[project]
name = "portable-case"
entrypoint = "case.py"

[run]
output_directory = "outputs"
""",
        encoding="utf-8",
    )
    config = project.ProjectConfig.load(tmp_path)
    assert config.check() == ()
    assert project.discover(tmp_path / "case.py") == config

    run = project.RunContext.create(config, run_id="test-run").prepare()
    assert run.artifact("fields/result.xdmf") == (
        tmp_path / "outputs" / "portable-case" / "test-run" / "fields" / "result.xdmf"
    )
    simulation = results.SimulationResult("portable")
    simulation.add_quantity("response", 2.0, unit="m")
    field = run.artifact("fields/result.xdmf")
    field.parent.mkdir(exist_ok=True)
    field.write_text("<Xdmf/>")
    simulation.add_artifact("fields_xdmf", field)
    simulation.metadata["visualization"] = {"primary_artifact": "fields_xdmf"}
    run.publish(simulation)
    summary = (run.output_directory / "summary.md").read_text(encoding="utf-8")
    assert "AgentFEM result · portable" in summary
    assert "MISSING files" not in summary
    assert "visualization: fields/result.xdmf" in summary
    assert str(tmp_path) not in summary
    field.unlink()
    from agentfem.presentation import result_summary_markdown
    assert "MISSING files: fields_xdmf" in result_summary_markdown(
        json.loads(run.manifest_path.read_text()), run.manifest_path)

    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    execution = json.loads(run.execution_path.read_text(encoding="utf-8"))
    latest = json.loads(
        (tmp_path / "outputs" / "portable-case" / "latest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["schema"] == "agentfem.simulation-result"
    assert execution["status"] == "completed"
    assert execution["structured_result"] is True
    assert execution["project_storage"]["protected_from_distribution_removal"]
    assert execution["output_storage"]["protected_from_distribution_removal"]
    assert latest["run_id"] == "test-run"
    assert latest["result_manifest"] == "test-run/result.json"
    assert latest["execution_record"] == "test-run/execution.json"


def test_human_run_layout_separates_readable_directory_from_machine_identity(
    tmp_path,
):
    (tmp_path / "case.py").write_text("print('case')\n", encoding="utf-8")
    config = project.ProjectConfig(
        root=tmp_path,
        name="beam",
        entrypoint=tmp_path / "case.py",
        output_directory=tmp_path / "outputs",
    )

    first = project.RunContext.create(
        config,
        run_id="immutable-machine-id-a",
        run_name="baseline",
        human_layout=True,
    ).prepare()
    assert first.output_directory == tmp_path / "outputs" / "001-baseline"
    assert first.run_id == "immutable-machine-id-a"
    assert first.run_number == 1
    first.write_execution("completed", structured_result=False)

    second = project.RunContext.create(
        config,
        run_id="immutable-machine-id-b",
        run_name="fine mesh",
        human_layout=True,
    )
    assert second.output_directory == tmp_path / "outputs" / "002-fine-mesh"
    latest = json.loads((tmp_path / "outputs" / "latest.json").read_text())
    assert latest["directory_name"] == "001-baseline"
    assert latest["run_name"] == "baseline"

    conflicting = project.RunContext(
        project_root=tmp_path,
        project_name="beam",
        run_id="different-machine-id",
        output_directory=first.output_directory,
        manifest_path=first.manifest_path,
        execution_path=first.execution_path,
        run_name="baseline",
        run_number=1,
    )
    with pytest.raises(FileExistsError, match="different execution"):
        conflicting.prepare()


def test_artifacts_cannot_escape_run_directory(tmp_path):
    config = project.ProjectConfig(
        root=tmp_path,
        name="safe",
        entrypoint=tmp_path / "case.py",
        output_directory=tmp_path / "outputs",
    )
    run = project.RunContext.create(config, run_id="safe-run")
    try:
        run.artifact("../outside.txt")
    except ValueError as exc:
        assert "inside the run directory" in str(exc)
    else:
        raise AssertionError("Escaping artifact path should fail.")


def test_failed_run_records_stage_traceback_and_machine_error_fields(tmp_path):
    (tmp_path / "case.py").write_text(
        "raise RuntimeError('deliberate failure')\n",
        encoding="utf-8",
    )
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='failed-case'\nentrypoint='case.py'\n",
        encoding="utf-8",
    )

    assert cli.main(
        [
            "run",
            "--project",
            str(tmp_path),
            "--run-id",
            "failed-run",
            "--json",
        ]
    ) == 1

    execution = json.loads(
        (
            tmp_path
            / "outputs"
            / "failed-case"
            / "failed-run"
            / "execution.json"
        ).read_text(encoding="utf-8")
    )
    assert execution["status"] == "failed"
    assert execution["stage"] == "case_execution"
    assert execution["error"]["stage"] == "case_execution"
    assert execution["error"]["code"] is None
    assert "RuntimeError: deliberate failure" in execution["error"]["traceback"]


def test_cli_init_and_check_use_installed_template(tmp_path):
    target = tmp_path / "case"
    assert cli.main(["init", str(target), "--name", "my-case"]) == 0
    assert (target / "case.py").is_file()
    assert (target / "agentfem.toml").is_file()
    assert cli.main(["check", "--project", str(target)]) == 0
    assert cli.main(["templates", "--json"]) == 0


@pytest.mark.parametrize(("template", "field", "field_unit", "quantity", "quantity_unit"), [
    ("static-solid", "S", "kg/(m*s^2)", "strain_energy", "kg*m^2/s^2"),
    ("steady-heat", "Temperature", "K", "temperature_minimum", "K"),
])
def test_installed_teaching_templates_publish_physical_units(
    tmp_path, template, field, field_unit, quantity, quantity_unit,
):
    case = tmp_path / template
    assert cli.main(["init", str(case), "--template", template]) == 0
    assert cli.main(["run", "--project", str(case), "--name", "units"]) == 0
    record = json.loads((case / "outputs/001-units/result.json").read_text())
    assert {item["name"]: item["unit"] for item in record["field_records"]}[field] == field_unit
    assert {item["name"]: item["unit"] for item in record["quantity_records"]}[quantity] == quantity_unit


def test_wsl_workspace_protection_copies_verifies_and_retains_source(
    tmp_path, monkeypatch
):
    home = tmp_path / "linux-home"
    source = home / "AgentFEMProjects"
    source.mkdir(parents=True)
    (source / "beam").mkdir()
    (source / "beam" / "case.py").write_text("print('safe')\n", encoding="utf-8")
    target = tmp_path / "windows-documents" / "AgentFEMProjects"

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    report = project.protect_workspace(target, link=source)

    assert report.protected is True
    assert report.storage == "windows_host"
    assert source.is_symlink()
    assert source.resolve() == target
    assert (target / "beam" / "case.py").read_text(encoding="utf-8") == (
        "print('safe')\n"
    )
    assert report.retained_source is not None
    assert (report.retained_source / "beam" / "case.py").is_file()


def test_wsl_workspace_protection_fails_closed_on_conflicting_target(
    tmp_path, monkeypatch
):
    source = tmp_path / "home" / "AgentFEMProjects"
    source.mkdir(parents=True)
    (source / "case.py").write_text("old\n", encoding="utf-8")
    target = tmp_path / "host" / "AgentFEMProjects"
    target.mkdir(parents=True)
    (target / "case.py").write_text("different\n", encoding="utf-8")

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    with pytest.raises(FileExistsError, match="differs"):
        project.protect_workspace(target, link=source)

    assert source.is_dir() and not source.is_symlink()
    assert (source / "case.py").read_text(encoding="utf-8") == "old\n"
    assert (target / "case.py").read_text(encoding="utf-8") == "different\n"


def test_wsl_workspace_protection_rejects_unverified_symlinks_without_mutation(
    tmp_path, monkeypatch
):
    source = tmp_path / "home" / "AgentFEMProjects"
    source.mkdir(parents=True)
    external = tmp_path / "external.dat"
    external.write_text("external\n", encoding="utf-8")
    (source / "external.dat").symlink_to(external)
    target = tmp_path / "host" / "AgentFEMProjects"

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    with pytest.raises(ValueError, match="symbolic links safely"):
        project.protect_workspace(target, link=source)

    assert source.is_dir() and not source.is_symlink()
    assert (source / "external.dat").is_symlink()
    assert not target.exists()


def test_wsl_workspace_protection_rejects_file_target(tmp_path, monkeypatch):
    source = tmp_path / "home" / "AgentFEMProjects"
    source.mkdir(parents=True)
    target = tmp_path / "host" / "AgentFEMProjects"
    target.parent.mkdir(parents=True)
    target.write_text("not a directory\n", encoding="utf-8")

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    with pytest.raises(ValueError, match="target is not a directory"):
        project.protect_workspace(target, link=source)

    assert source.is_dir()
    assert target.read_text(encoding="utf-8") == "not a directory\n"


def test_workspace_cli_reports_and_protects_generic_wsl_mamba_install(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    link = home / "AgentFEMProjects"
    target = tmp_path / "windows" / "AgentFEMProjects"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    assert cli.main(["workspace", "--path", str(target), "--json"]) == 2
    unsafe = json.loads(capsys.readouterr().out)
    assert unsafe["protected_from_distribution_removal"] is False

    assert (
        cli.main(
            ["workspace", "--protect", "--path", str(target), "--json"]
        )
        == 0
    )
    protected = json.loads(capsys.readouterr().out)
    assert protected["protected_from_distribution_removal"] is True
    assert link.is_symlink()


def test_project_storage_follows_protected_workspace_symlink(tmp_path, monkeypatch):
    home = tmp_path / "home"
    link = home / "AgentFEMProjects"
    target = tmp_path / "windows" / "AgentFEMProjects"
    project_root = target / "beam"
    project_root.mkdir(parents=True)
    link.parent.mkdir(parents=True)
    link.symlink_to(target, target_is_directory=True)

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(
        project,
        "_is_windows_host_path",
        lambda path: str(path).startswith(str(target)),
    )

    custody = project.storage_custody(link / "beam")

    assert custody["path"] == str(link / "beam")
    assert custody["resolved_path"] == str(project_root)
    assert custody["storage"] == "windows_host"
    assert custody["protected_from_distribution_removal"] is True
    assert custody["warning"] is None


def test_workspace_report_reuses_existing_link_without_host_discovery(
    tmp_path, monkeypatch
):
    link = tmp_path / "home" / "AgentFEMProjects"
    target = tmp_path / "windows" / "AgentFEMProjects"
    target.mkdir(parents=True)
    link.parent.mkdir(parents=True)
    link.symlink_to(target, target_is_directory=True)

    monkeypatch.setattr(project, "_running_under_wsl", lambda: True)
    monkeypatch.setattr(project.Path, "home", lambda: link.parent)
    monkeypatch.setattr(
        project,
        "_windows_documents_from_wsl",
        lambda: pytest.fail("configured workspace must not query the Windows host"),
    )
    monkeypatch.setattr(project, "_is_windows_host_path", lambda path: path == target)

    report = project.workspace_report()

    assert report.protected is True
    assert report.target == target


def test_template_copy_ignores_runtime_cache_directories(tmp_path, monkeypatch):
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "agentfem"
        / "templates"
        / "static-solid"
    )
    cache = source / "__pycache__"
    cache.mkdir(exist_ok=True)
    target = tmp_path / "cached-template"
    try:
        assert cli.main(["init", str(target), "--template", "static-solid"]) == 0
        assert not (target / "__pycache__").exists()
    finally:
        try:
            cache.rmdir()
        except OSError:
            pass


def test_cli_check_reports_syntax_failure(tmp_path):
    (tmp_path / "case.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='broken'\nentrypoint='case.py'\n",
        encoding="utf-8",
    )
    assert cli.main(["check", "--project", str(tmp_path), "--json"]) == 2


def test_capability_command_is_json_serializable(capsys):
    assert cli.main(["capabilities", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["schema"] == "agentfem.capabilities"
    assert "upgrade" in record["commands"]
    assert "verify" in record["commands"]
    assert "extensions" in record["commands"]
    assert "project" in record["public_modules"]
    assert "extensions" in record["public_modules"]
    assert "provenance" in record["public_modules"]
    assert "models" in record["public_api"]["core"]
    assert "surrogates" in record["public_api"]["advanced"]
    assert "backends" in record["public_api"]["expert"]
    assert "procedures" in record["public_api"]["advanced"]
    assert "solvers" in record["public_api"]["advanced"]
    assert "io" in record["public_api"]["expert"]
    assert "problems" in record["public_api"]["expert"]
    assert "time" in record["public_api"]["expert"]
    assert "io" not in record["public_api"]["core"]
    assert "step" in record["model_api"]["core"]
    assert "stiffness" in record["model_api"]["advanced"]
    assert "linear_static_step" in record["model_api"]["compatibility"]
    lifecycle = {
        item["name"]: item for item in record["model_api_contract"]
    }
    assert lifecycle["step"]["lifecycle"] == "recommended"
    assert lifecycle["linear_static_step"]["replacement"] == "model.step(...)"
    assert set(record["public_modules"]) == set().union(
        *map(set, record["public_api"].values())
    )
    assert any(item["name"] == "linear_elasticity" for item in record["constitutive"])
    evidence = {
        item["capability"]: item
        for item in record["constitutive_evidence"]
    }
    assert evidence["linear_elasticity"]["meets_declared_maturity"] is True
    assert evidence["mixed_mode_cohesive_interface"]["maturity"].startswith(
        "experimental_"
    )
    mesh_cells = {
        item["source_cell_type"]: item for item in record["mesh_cells"]
    }
    assert mesh_cells["quad"]["solver_ready"] is True
    assert mesh_cells["hexahedron20"]["import_maturity"] == "verified"
    assert mesh_cells["hexahedron20"]["solver_ready"] is True
    assert mesh_cells["quad8"]["import_maturity"] == "conditional"
    assert mesh_cells["quad8"]["solver_ready"] is False
    assert mesh_cells["wedge"]["import_maturity"] == "verified"
    assert mesh_cells["wedge"]["solver_ready"] is True
    assert mesh_cells["pyramid"]["import_maturity"] == "conditional"
    linear = next(
        item
        for item in record["step_providers"]
        if item["name"] == "linear_static_operators"
    )
    assert "solver_options" in linear["options"]["accepted"]
    assert record["extensions"]["schema"] == "agentfem.extensions"


def test_capability_command_is_progressively_human_readable(capsys):
    assert cli.main(["capabilities"]) == 0
    summary = capsys.readouterr().out
    assert "workflow" in summary
    assert "materials" in summary
    assert "Full machine record" in summary
    assert '"constitutive"' not in summary
    assert len(summary.splitlines()) <= 15

    assert cli.main(["capabilities", "meshes"]) == 0
    mesh_detail = capsys.readouterr().out
    assert "quadrilateral" in mesh_detail
    assert "source-element formulation equivalence" in mesh_detail

    assert cli.main(["capabilities", "linear_elasticity"]) == 0
    detail = capsys.readouterr().out
    assert "linear_elasticity" in detail
    assert "maturity:" in detail
    assert '"schema"' not in detail


def test_runs_and_show_make_structured_results_discoverable(tmp_path, capsys):
    (tmp_path / "case.py").write_text("print('case')\n", encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='beam'\nentrypoint='case.py'\n",
        encoding="utf-8",
    )
    config = project.ProjectConfig.load(tmp_path)
    run = project.RunContext.create(
        config,
        run_id="machine-evidence-id",
        run_name="baseline",
        human_layout=True,
    ).prepare()
    simulation = results.SimulationResult("static_load")
    simulation.add_quantity("displacement_max_abs", 0.0012, unit="m")
    run.publish(simulation)

    assert cli.main(["runs", "--project", str(tmp_path)]) == 0
    listing = capsys.readouterr().out
    assert "001-baseline" in listing
    assert "completed" in listing

    assert cli.main(["show", "latest", "--project", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "AgentFEM result · static_load" in shown
    assert "displacement_max_abs: 0.0012 m" in shown

    assert cli.main(["inspect", "--project", str(tmp_path), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["schema"] == "agentfem.simulation-result"
    assert inspected["run_id"] == "machine-evidence-id"
    assert inspected["run_name"] == "baseline"
    assert inspected["run_number"] == 1
    assert inspected["directory_name"] == "001-baseline"


def test_cli_inspects_abaqus_deck_without_converting_or_solving(tmp_path, capsys):
    source = tmp_path / "one_hex.inp"
    source.write_text(
        "\n".join(
            (
                "*Node",
                "1,0,0,0", "2,1,0,0", "3,1,1,0", "4,0,1,0",
                "5,0,0,1", "6,1,0,1", "7,1,1,1", "8,0,1,1",
                "*Element, type=C3D8R, elset=SOLID",
                "1,1,2,3,4,5,6,7,8",
                "*Material, name=STEEL",
                "*Elastic",
                "2e11,0.3",
            )
        ),
        encoding="utf-8",
    )
    report = tmp_path / "migration.json"

    assert cli.main(
        ["inspect-abaqus", str(source), "--write", str(report), "--json"]
    ) == 0

    emitted = json.loads(capsys.readouterr().out)
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert emitted["schema"] == "agentfem.abaqus-migration-report"
    assert emitted["topology_only_elements"] == ["C3D8R"]
    assert saved["source_sha256"] == emitted["source_sha256"]
    assert emitted["source_graph"]["complete"] is True
    assert emitted["source_graph"]["files"][0]["logical_path"] == "one_hex.inp"


def test_cli_creates_fail_closed_abaqus_migration_project(tmp_path, capsys):
    source_root = tmp_path / "legacy"
    source_root.mkdir()
    source = source_root / "model.inp"
    included = source_root / "mesh.inc"
    source.write_text(
        "\n".join(
            (
                "*Include, input=mesh.inc",
                "*Solid Section, elset=SOLID, material=STEEL",
                "*Material, name=STEEL",
                "*Elastic",
                "210000.,0.3",
                "*Density",
                "7.85e-9",
            )
        ),
        encoding="utf-8",
    )
    included.write_text(
        "*Node\n1,0,0,0\n*Element, type=C3D4, elset=SOLID\n1,1,1,1,1\n",
        encoding="utf-8",
    )
    target = tmp_path / "migrated"

    assert (
        cli.main(
            [
                "migrate-abaqus",
                str(source),
                str(target),
                "--name",
                "legacy-bracket",
                "--json",
            ]
        )
        == 0
    )
    record = json.loads(capsys.readouterr().out)
    migration = json.loads((target / "migration.json").read_text(encoding="utf-8"))

    assert record["schema"] == "agentfem.abaqus-migration-project"
    assert migration["schema"] == "agentfem.abaqus-migration-plan"
    assert migration["ready_to_solve"] is False
    assert Path(record["migration_report"]).is_file()
    assert "Abaqus migration review" in (target / "migration.md").read_text()
    assert "Native lowering gate" in (target / "migration.md").read_text()
    assert (target / "source" / "model.inp").is_file()
    assert (target / "source" / "mesh.inc").is_file()
    candidates = (target / "materials" / "candidates.py").read_text()
    assert "young=210000.0" in candidates
    assert '"migration_status": "candidate_not_activated"' in candidates
    assert "MATERIAL_CANDIDATES" in candidates
    loaded = materials.load(
        target / "materials" / "candidates.py",
        symbol="material_1",
    )
    assert loaded.name == "STEEL"
    assert loaded.behavior("mechanical").density == 7.85e-9
    assert loaded.metadata["migration_status"] == "candidate_not_activated"
    assert "fail-closed migration scaffold" in (target / "case.py").read_text()
    assert cli.main(["check", "--project", str(target), "--json"]) == 0


def test_cli_refuses_incomplete_abaqus_source_graph_atomically(tmp_path, capsys):
    source = tmp_path / "model.inp"
    source.write_text("*Include, input=missing.inc\n", encoding="utf-8")
    target = tmp_path / "migrated"

    assert cli.main(["migrate-abaqus", str(source), str(target), "--json"]) == 2

    failure = json.loads(capsys.readouterr().out)
    assert failure["status"] == "failed"
    assert "incomplete Abaqus source graph" in failure["error"]["message"]
    assert not target.exists()


def test_cli_lowers_and_activates_reviewed_abaqus_static_project(tmp_path, capsys):
    source = tmp_path / "static.inp"
    source.write_text(
        "\n".join(
            (
                "*Node",
                "1,0,0,0",
                "2,1,0,0",
                "3,0,1,0",
                "4,0,0,1",
                "*Nset, nset=FIXED",
                "1,2,3",
                "*Nset, nset=MOVED",
                "4",
                "*Element, type=C3D4, elset=SOLID",
                "1,1,2,3,4",
                "*Material, name=MAT",
                "*Elastic",
                "1000.,0.3",
                "*Density",
                "1.0",
                "*Solid Section, elset=SOLID, material=MAT",
                "*Step, name=LOAD",
                "*Static",
                "*Boundary",
                "FIXED,1,3,0.",
                "MOVED,1,2,0.",
                "MOVED,3,3,0.01",
                "*End Step",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "migrated"
    assert cli.main(["migrate-abaqus", str(source), str(target), "--json"]) == 0
    capsys.readouterr()

    assert (
        cli.main(
            [
                "lower-abaqus",
                str(target),
                "--reviewed-by",
                "Test Engineer",
                "--unit-system",
                "SI",
                "--activate",
                "--json",
            ]
        )
        == 0
    )
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "activated"
    assert Path(record["entrypoint"]).is_file()
    assert cli.main(["check", "--project", str(target), "--json"]) == 0


def test_cli_reports_structured_abaqus_lowering_findings(tmp_path, capsys):
    source = tmp_path / "unsupported.inp"
    source.write_text(
        "*Node\n1,0,0,0\n*Element, type=C3D8R, elset=SOLID\n"
        "1,1,1,1,1,1,1,1,1\n",
        encoding="utf-8",
    )
    target = tmp_path / "migrated"
    assert cli.main(["migrate-abaqus", str(source), str(target), "--json"]) == 0
    capsys.readouterr()

    assert (
        cli.main(
            [
                "lower-abaqus",
                str(target),
                "--reviewed-by",
                "Test Engineer",
                "--unit-system",
                "SI",
                "--json",
            ]
        )
        == 2
    )
    failure = json.loads(capsys.readouterr().out)
    details = failure["error"]["details"]
    assert details["status"] == "blocked"
    assert "AFM-ABAQUS-LOWER-ELEMENT-002" in {
        item["code"] for item in details["findings"]
    }


def test_upgrade_report_is_location_aware_and_does_not_rewrite_case(tmp_path):
    case = tmp_path / "case.py"
    source = """from agentfem import io\nwith io.XDMFTimeSeries('old.xdmf', domain) as writer:\n    writer.write_fields(0.0, u)\n"""
    case.write_text(source, encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='legacy'\nentrypoint='case.py'\n",
        encoding="utf-8",
    )

    report = upgrades.inspect_project(project.ProjectConfig.load(tmp_path))

    assert report.status == "review_recommended"
    assert {item.code for item in report.findings} == {
        "AFM-UPG-004",
        "AFM-UPG-101",
    }
    xdmf = next(item for item in report.findings if item.code == "AFM-UPG-101")
    assert xdmf.line == 2
    assert xdmf.semantic_review is True
    assert case.read_text(encoding="utf-8") == source


def test_upgrade_reports_material_specific_step_spelling_without_rewriting(tmp_path):
    case = tmp_path / "case.py"
    source = "step = model.hyperelastic_step(target=u, material=material)\n"
    case.write_text(source, encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='legacy-step'\nentrypoint='case.py'\n",
        encoding="utf-8",
    )

    report = upgrades.inspect_project(project.ProjectConfig.load(tmp_path))
    finding = next(item for item in report.findings if item.code == "AFM-UPG-104")

    assert finding.replacement == "model.step(...)"
    assert finding.semantic_review is True
    assert finding.automatic is False
    assert case.read_text(encoding="utf-8") == source


def test_upgrade_can_apply_only_safe_metadata_and_write_plan(tmp_path):
    (tmp_path / "case.py").write_text("print('safe')\n", encoding="utf-8")
    config = tmp_path / "agentfem.toml"
    original = "[project]\nname='safe'\nentrypoint='case.py'\n"
    config.write_text(original, encoding="utf-8")

    assert cli.main(
        [
            "upgrade",
            "--project",
            str(tmp_path),
            "--apply-safe",
            "--write-plan",
            "upgrade.json",
            "--json",
        ]
    ) == 0

    assert 'schema_version = "0.2.0"' in config.read_text(encoding="utf-8")
    assert config.with_suffix(".toml.bak").read_text(encoding="utf-8") == original
    saved = json.loads((tmp_path / "upgrade.json").read_text(encoding="utf-8"))
    assert saved["schema"] == "agentfem.upgrade-report"
    assert saved["status"] == "current"


def test_check_blocks_project_schema_newer_than_runtime(tmp_path):
    (tmp_path / "case.py").write_text("print('future')\n", encoding="utf-8")
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='future'\nentrypoint='case.py'\nschema_version='99.0.0'\n",
        encoding="utf-8",
    )

    assert cli.main(["check", "--project", str(tmp_path), "--json"]) == 2


def test_safe_upgrade_replaces_an_older_operational_schema(tmp_path):
    (tmp_path / "case.py").write_text("print('old')\n", encoding="utf-8")
    config = tmp_path / "agentfem.toml"
    config.write_text(
        "[project]\nname='old'\nentrypoint='case.py'\nschema_version='0.0.1'\n",
        encoding="utf-8",
    )

    changed = upgrades.apply_safe_metadata(project.ProjectConfig.load(tmp_path))

    assert changed
    assert 'schema_version="0.2.0"' in config.read_text(encoding="utf-8")


def test_upgrade_skips_installed_runtimes_but_preserves_user_helpers(tmp_path):
    (tmp_path / "agentfem.toml").write_text("[project]\nname='review'\nentrypoint='case.py'\n")
    (tmp_path / "case.py").write_text("# ordinary case\n")
    legacy = "model.add_step('legacy')\n"
    target = tmp_path / "runtime/core"
    metadata = target / "agentfem-1.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Name: agentfem\nVersion: 1\n")
    (metadata / "RECORD").write_text("")
    (target / "library.py").write_text(legacy)
    (tmp_path / "runtime/helpers.py").write_text(legacy)
    environment = tmp_path / "custom-environment"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = /python\n")
    (environment / "library.py").write_text(legacy)
    packages = tmp_path / "vendor/site-packages"
    packages.mkdir(parents=True)
    (packages / "library.py").write_text(legacy)
    source = tmp_path / "src"
    (source / "my_model.egg-info").mkdir(parents=True)
    (source / "helper.py").write_text(legacy)
    config = project.ProjectConfig.load(tmp_path)
    found = {item.path.relative_to(tmp_path).as_posix()
             for item in upgrades.inspect_project(config).findings
             if item.code == "AFM-UPG-104"}
    assert found == {"runtime/helpers.py", "src/helper.py"}
    # Installing a dependency directly beside the case does not hide the
    # entire explicitly selected project root and its user modules.
    local_metadata = tmp_path / "dependency-1.dist-info"
    local_metadata.mkdir()
    (local_metadata / "METADATA").write_text("Name: dependency\nVersion: 1\n")
    (local_metadata / "RECORD").write_text("")
    assert tmp_path / "runtime/helpers.py" in upgrades._project_python_files(config)
    # An explicitly chosen entrypoint remains inspectable, even in an excluded
    # tree. The inspection is advisory, not a hidden case-admission mechanism.
    from dataclasses import replace
    selected = replace(config, entrypoint=target / "library.py")
    assert target / "library.py" in upgrades._project_python_files(selected)


def test_upgrade_scans_project_modules_but_ignores_generated_outputs(tmp_path):
    (tmp_path / "case.py").write_text("from helpers import area\n", encoding="utf-8")
    (tmp_path / "helpers.py").write_text(
        "area = results.integral(1.0, measure=surface.measure)\n",
        encoding="utf-8",
    )
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "generated.py").write_text(
        "with io.XDMFTimeSeries('ignored.xdmf', domain):\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "agentfem.toml").write_text(
        "[project]\nname='modules'\nentrypoint='case.py'\nschema_version='0.2.0'\n",
        encoding="utf-8",
    )

    report = upgrades.inspect_project(project.ProjectConfig.load(tmp_path))

    assert [(item.code, item.path.name) for item in report.findings] == [
        ("AFM-UPG-103", "helpers.py")
    ]


def test_all_installed_templates_are_current_and_version_stamped(tmp_path):
    for template in cli._templates():
        target = tmp_path / template
        assert cli.main(
            ["init", str(target), "--template", template, "--name", template]
        ) == 0
        config = project.ProjectConfig.load(target)
        report = upgrades.inspect_project(config)
        assert config.created_with == __version__
        assert report.status == "current"
        source = config.entrypoint.read_text(encoding="utf-8")
        assert "io.XDMFTimeSeries" not in source


@pytest.mark.parametrize("first_fails", [False, True])
def test_consecutive_runs_isolate_same_named_local_materials(tmp_path, first_fails):
    import sys

    for i in (1, 2):
        folder = tmp_path / f"study_{i}"
        folder.mkdir()
        (folder/"agentfem.toml").write_text(f'[project]\nname="study_{i}"\n')
        (folder/"local_law.py").write_text(f"modulus = {i}\n")
        (folder/"local_data").mkdir()
        (folder/"local_data"/"__init__.py").write_text("from .load import force\n")
        (folder/"local_data"/"load.py").write_text(f"force = {3*i}\n")
        failure = first_fails and i == 1
        (folder/"case.py").write_text(
            "from local_law import modulus\nfrom local_data import force\n"
            f"assert (modulus, force) == ({i}, {3*i})\n"
            + ("raise RuntimeError('expected failure')\n" if failure else ""))
        status = cli.main(["run", "--project", str(folder), "--name", "isolation"])
        assert bool(status) == failure
        assert not {"local_law", "local_data", "local_data.load"}.intersection(sys.modules)
        assert sys.modules["agentfem.cli"] is cli


def test_official_run_cannot_borrow_previous_result_or_publish_a_failed_run(tmp_path):
    from agentfem._project_records import load_record

    (tmp_path/"agentfem.toml").write_text('[project]\nname="controls"\n')
    script = tmp_path/"case.py"
    script.write_text(
        "from agentfem import project, results\n"
        "import sys\n"
        "if 'empty' not in sys.argv:\n"
        "    project.current_run().publish(results.SimulationResult('proof'))\n"
        "if 'fail' in sys.argv: raise RuntimeError('after publication')\n")
    for index, name in enumerate(("valid", "empty", "fail", "again"), 1):
        code = cli.main(["run", "--project", str(tmp_path), "--name", name, "--", name])
        assert bool(code) == (name == "fail")
        directory = tmp_path/f"outputs/{index:03}-{name}"
        if name in ("empty", "fail"):
            with pytest.raises(ValueError, match="AFM-RECORD-RESULT"):
                load_record(directory, require_result=True)
        else:
            record, path = load_record(directory, require_result=True)
            assert path.parent == directory
            execution = json.loads((directory/"execution.json").read_text())
            assert execution["status"] == "completed" and execution["structured_result"]
            assert record["metadata"]["run"]["run_id"] == execution["run_id"]
    path.write_bytes((tmp_path/"outputs/001-valid/result.json").read_bytes())
    with pytest.raises(ValueError, match="AFM-RECORD-IDENTITY"):
        load_record(directory, require_result=True)


@pytest.mark.parametrize("element", ["tet10_hrz", "tet15_nodal"])
def test_pulse_project_publishes_the_requested_run(tmp_path, element):
    import csv
    import shutil
    from agentfem._project_records import load_record

    source = Path(__file__).resolve().parents[1] / "examples/explicit_nodal_pulse"
    for filename in ("case.py", "agentfem.toml"):
        shutil.copyfile(source/filename, tmp_path/filename)
    args = ["run", "--project", str(tmp_path), "--name", "proof", "--json"]
    if element != "tet15_nodal":
        args += ["--", "--element", element]
    assert cli.main(args) == 0
    execution, = (tmp_path/"outputs").rglob("execution.json")
    directory = execution.parent
    info = json.loads(execution.read_text())
    assert info["status"] == "completed" and info["structured_result"]
    record, manifest = load_record(directory, require_result=True)
    assert manifest.parent == directory
    assert {"sensor_csv", "sensor_metadata", "pulse_summary", "fields_xdmf"} <= record["artifacts"].keys()
    data = json.loads((directory/"run.json").read_text())
    assert data["element"] == element
    assert data["increments"] * data["dt"] == pytest.approx(50e-6, abs=1e-17)
    with (directory/"sensor.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == data["increments"] + 1
    assert json.loads((directory/"sensor.json").read_text())["samples"] == data["increments"] + 1
    assert data["dt"] > 0
    # The standalone destination must not bypass the project identity.
    outside = tmp_path/"other"
    assert cli.main(["run", "--project", str(tmp_path), "--name", "misdirected",
                     "--json", "--", "--element", element, "--output", str(outside)]) != 0
    assert not outside.exists()
    assert load_record(directory, require_result=True)[0] == record
