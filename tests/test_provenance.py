from __future__ import annotations

import json
import shutil
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import basix
from mpi4py import MPI
import numpy as np
import pytest
import ufl
from basix.ufl import element

from agentfem import cli, mesh, provenance, results
from agentfem.operators.identity import (
    mesh_executable_identity,
    meshtags_executable_identity,
)


@pytest.mark.parametrize("comm", (None, MPI.COMM_SELF))
def test_manifest_publication_failure_is_not_success(tmp_path, comm):
    parent = tmp_path / "not-a-directory"
    parent.write_text("occupied", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest publication failed"):
        results.SimulationResult("failed-write").write_manifest(
            parent / "result.json", comm=comm,
        )
    assert not (parent / "result.json").exists()


@pytest.mark.parametrize("comm", (None, MPI.COMM_SELF))
def test_failed_manifest_replacement_preserves_previous(tmp_path, monkeypatch, comm):
    result = results.SimulationResult("atomic-publication")
    manifest = result.write_manifest(tmp_path / "result.json", comm=comm)
    original = manifest.read_bytes()
    replace = Path.replace

    def fail_replace(path, target):
        if Path(target) == manifest:
            raise OSError("injected replacement failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_replace)
    result.add_quantity("new-response", 2.0)
    with pytest.raises(RuntimeError, match="injected replacement failure"):
        result.write_manifest(manifest, comm=comm)
    assert manifest.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    assert provenance.verify_manifest(manifest).verified


def _sealed_result(tmp_path):
    artifact = tmp_path / "field.bin"
    artifact.write_bytes(b"finite-element-field\n")
    result = results.SimulationResult("sealed-case")
    result.add_quantity("response", 1.25)
    result.add_artifact("field", artifact)
    manifest = result.write_manifest(tmp_path / "result.json")
    return manifest, artifact


def test_read_pinned_manifest_detects_later_artifact_changes(tmp_path):
    manifest, artifact = _sealed_result(tmp_path)
    pin = provenance.verify_manifest(manifest).seal_id
    record = provenance.read_verified_manifest(manifest, expected_seal=pin)
    assert record["name"] == "sealed-case"
    artifact.write_bytes(b"another value")
    with pytest.raises(ValueError, match="registered artifacts"):
        provenance.read_verified_manifest(manifest, expected_seal=pin)


def test_result_manifest_seal_verifies_registered_artifacts(tmp_path):
    manifest, artifact = _sealed_result(tmp_path)
    record = json.loads(manifest.read_text(encoding="utf-8"))
    report = provenance.verify_manifest(manifest)

    assert artifact.is_file()
    assert record["provenance_seal"]["producer"] == "AgentFEM"
    assert record["provenance_seal"]["origin"]["initiated_by"] == "Haoming Luo"
    assert record["provenance_seal"]["origin"]["repository"].endswith(
        "/haoming-luo/agentfem"
    )
    assert record["provenance_seal"]["completeness"] == "complete"
    assert record["runtime"]["schema"] == "agentfem.runtime-lock"
    assert record["runtime"]["identity"]["mpi"]["rank_count"] >= 1
    assert report.status == "verified"
    assert report.verified is True


def test_provenance_detects_artifact_and_manifest_changes(tmp_path):
    manifest, artifact = _sealed_result(tmp_path)
    artifact.write_bytes(b"changed\n")
    artifact_report = provenance.verify_manifest(manifest)
    assert artifact_report.status == "modified"
    assert "AFM-SEAL-004" in {item["code"] for item in artifact_report.issues}

    manifest, _ = _sealed_result(tmp_path)
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["quantity_records"][0]["value"] = 999.0
    manifest.write_text(json.dumps(record), encoding="utf-8")
    manifest_report = provenance.verify_manifest(manifest)
    assert manifest_report.status == "modified"
    assert "AFM-SEAL-003" in {item["code"] for item in manifest_report.issues}


@pytest.mark.parametrize("relative_artifacts", (True, False))
def test_manifest_self_reference_is_not_a_recursive_file_hash(
    tmp_path, relative_artifacts,
):
    manifest = tmp_path / "result.json"
    artifact = tmp_path / "field.bin"
    artifact.write_bytes(b"accepted field")
    result = results.SimulationResult("self-reference")
    result.add_artifact("field", artifact)
    result.add_artifact("result_manifest", manifest)
    result.add_artifact("same_path_other_name", manifest)
    original_artifacts = dict(result.artifacts)

    # Both first publication and replacement must avoid hashing their own
    # missing/previous bytes. The in-memory output locator remains available.
    for value in (1.0, 2.0):
        result.add_quantity("response", value)
        result.write_manifest(manifest, relative_artifacts=relative_artifacts)
        record = json.loads(manifest.read_text(encoding="utf-8"))
        assert set(record["artifacts"]) == {"field"}
        assert result.artifacts == original_artifacts
        assert provenance.verify_manifest(manifest).verified

    artifact.write_bytes(b"changed field")
    assert "AFM-SEAL-004" in {
        item["code"] for item in provenance.verify_manifest(manifest).issues
    }


def test_manifest_named_external_artifact_is_still_hashed(tmp_path):
    external = tmp_path / "previous.result.json"
    external.write_text('{"previous": true}', encoding="utf-8")
    result = results.SimulationResult("external-manifest")
    result.add_artifact("result_manifest", external)
    manifest = result.write_manifest(tmp_path / "result.json")
    assert provenance.verify_manifest(manifest).verified
    external.write_text('{"previous": false}', encoding="utf-8")
    assert "AFM-SEAL-004" in {
        item["code"] for item in provenance.verify_manifest(manifest).issues
    }


def test_missing_artifact_produces_truthful_incomplete_seal(tmp_path):
    result = results.SimulationResult("incomplete")
    result.add_artifact("future-field", tmp_path / "missing.xdmf")
    manifest = result.write_manifest(tmp_path / "result.json")
    report = provenance.verify_manifest(manifest)

    assert report.status == "incomplete"
    assert report.verified is False
    assert {item["code"] for item in report.issues} == {"AFM-SEAL-005"}


def test_cli_verify_is_machine_readable(tmp_path, capsys):
    manifest, _ = _sealed_result(tmp_path)

    assert cli.main(["verify", str(manifest), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["schema"] == "agentfem.provenance-verification"
    assert record["status"] == "verified"


def test_cli_verify_follows_project_latest_pointer(tmp_path, capsys):
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "case.py").write_text("pass\n", encoding="utf-8")
    (project_root / "agentfem.toml").write_text(
        "[project]\nname='sealed-project'\nentrypoint='case.py'\n"
        "[run]\noutput_directory='outputs'\n",
        encoding="utf-8",
    )
    run_directory = project_root / "outputs" / "sealed-project" / "run-1"
    run_directory.mkdir(parents=True)
    result = results.SimulationResult("latest-sealed")
    manifest = result.write_manifest(run_directory / "result.json")
    latest = run_directory.parent / "latest.json"
    latest.write_text(
        json.dumps(
            {
                "schema": "agentfem.latest-run",
                "result_manifest": str(manifest),
            }
        ),
        encoding="utf-8",
    )

    assert cli.main(["verify", "--project", str(project_root), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "verified"


@pytest.mark.parametrize("links", ["relative", "legacy", "legacy-windows"])
def test_copied_project_reads_and_verifies_its_own_run(tmp_path, capsys, links):
    from pathlib import PureWindowsPath
    from agentfem import feedback, project

    original = tmp_path / "original"
    original.mkdir()
    (original / "case.py").write_text("pass\n")
    (original / "agentfem.toml").write_text(
        "[project]\nname='copy-test'\nentrypoint='case.py'\n[run]\noutput_directory='outputs'\n"
    )
    run = project.RunContext.create(project.discover(original), human_layout=True).prepare()
    run.artifact("field.bin").write_bytes(b"published field")
    result = results.SimulationResult("portable field")
    result.add_artifact("field", "field.bin")
    run.publish(result)
    pointer = original / "outputs" / "latest.json"
    if links != "relative":
        meta = json.loads(pointer.read_text())
        folder = (run.output_directory if links == "legacy" else
                  PureWindowsPath("C:/previous/project/outputs") / run.output_directory.name)
        for key, filename in (("execution_record", "execution.json"), ("result_manifest", "result.json")):
            meta[key] = str(folder / filename)
        pointer.write_text(json.dumps(meta))
    moved = tmp_path / "项目 copy"
    shutil.copytree(original, moved)
    local = moved / run.output_directory.relative_to(original)
    for args in (["--project", str(moved)], [str(local / "execution.json")]):
        assert cli.main(["verify", *args, "--json"]) == 0
        assert Path(json.loads(capsys.readouterr().out)["path"]) == local / "result.json"
    assert cli.main(["inspect", "--project", str(moved), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == run.run_id
    assert feedback._resolve_execution(project=moved) == local / "execution.json"
    (local / "field.bin").write_bytes(b"changed after copy")
    assert cli.main(["verify", "--project", str(moved), "--json"]) == 2
    assert not json.loads(capsys.readouterr().out)["verified"]
    assert provenance.verify_manifest(run.manifest_path).verified


def test_unsealed_legacy_manifest_remains_readable_but_not_verified(tmp_path):
    manifest = tmp_path / "legacy.json"
    manifest.write_text(
        json.dumps({"schema": "agentfem.simulation-result", "artifacts": {}}),
        encoding="utf-8",
    )

    report = provenance.verify_manifest(manifest)
    assert report.status == "unsealed"
    assert report.issues[0]["code"] == "AFM-SEAL-001"


def test_runtime_lock_round_trip_and_addressable_mismatch(tmp_path):
    lock = provenance.freeze_runtime(tmp_path / "runtime.lock.json")
    stored = json.loads(lock.read_text(encoding="utf-8"))
    matching = provenance.compare_runtime(stored, actual=deepcopy(stored))

    assert matching.compatible is True
    assert matching.mismatches == ()

    changed = deepcopy(stored)
    changed["identity"]["mpi"]["rank_count"] += 1
    changed["fingerprint"] = provenance.content_fingerprint(changed["identity"])
    comparison = provenance.compare_runtime(stored, actual=changed)
    assert comparison.compatible is False
    assert comparison.mismatches[0]["path"] == "mpi.rank_count"

    tampered = deepcopy(stored)
    tampered["identity"]["machine"] = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        provenance.compare_runtime(tampered, actual=stored)


def test_runtime_requirement_can_warn_or_refuse(monkeypatch):
    frozen = provenance.runtime_manifest()
    changed = deepcopy(frozen)
    changed["identity"]["packages"]["agentfem"] = "different"
    changed["fingerprint"] = provenance.content_fingerprint(changed["identity"])
    monkeypatch.setattr(provenance, "runtime_manifest", lambda: changed)

    with pytest.warns(RuntimeWarning, match="packages.agentfem"):
        report = provenance.require_runtime(frozen, policy="warn")
    assert report.compatible is False
    with pytest.raises(RuntimeError, match="packages.agentfem"):
        provenance.require_runtime(frozen, policy="error")


def test_scientific_input_manifest_hashes_files_arrays_and_declared_objects(tmp_path):
    class Declared:
        def summary(self):
            return {"kind": "material", "young_modulus": 210.0e9}

    mesh = tmp_path / "mesh.inp"
    mesh.write_text("*NODE\n1, 0, 0, 0\n", encoding="utf-8")
    inputs = {
        "mesh": mesh,
        "material": Declared(),
        "observer_points": np.asarray(((0.0, 0.0), (1.0, 0.0))),
    }

    first = provenance.scientific_input_manifest(inputs)
    mesh.write_text("*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n", encoding="utf-8")
    second = provenance.scientific_input_manifest(inputs)

    assert first["complete"] is True
    assert first["record"]["mesh"]["status"] == "hashed"
    assert first["record"]["observer_points"]["kind"] == "array"
    assert first["fingerprint"] != second["fingerprint"]


def test_scientific_input_manifest_exposes_opaque_coverage_gap():
    class Opaque:
        pass

    manifest = provenance.scientific_input_manifest({"solver_object": Opaque()})

    assert manifest["complete"] is False
    assert manifest["missing"] == (
        {
            "path": "scientific_inputs.solver_object",
            "reason": "no_scientific_identity_contract",
        },
    )
    assert manifest["record"]["solver_object"]["fingerprinted"] is False


def test_result_manifest_carries_content_addressed_scientific_inputs(tmp_path):
    mesh = tmp_path / "mesh.inp"
    mesh.write_text("*NODE\n1, 0, 0, 0\n", encoding="utf-8")
    result = results.SimulationResult("identified")

    attached = result.add_scientific_inputs(
        mesh=mesh,
        material={"model": "elastic", "young": np.float64(210.0e9)},
    )
    saved = json.loads(
        result.write_manifest(tmp_path / "identified.json").read_text(encoding="utf-8")
    )

    assert attached["complete"] is True
    assert saved["scientific_inputs"]["fingerprint"] == attached["fingerprint"]
    assert saved["scientific_inputs"]["record"]["mesh"]["status"] == "hashed"


def test_scientific_input_manifest_reports_recursive_containers():
    recursive = []
    recursive.append(recursive)

    manifest = provenance.scientific_input_manifest({"recursive": recursive})

    assert manifest["complete"] is False
    assert manifest["missing"] == (
        {
            "path": "scientific_inputs.recursive[0]",
            "reason": "cyclic_object_graph",
        },
    )


def test_callable_fingerprint_includes_bound_defaults_and_source_file():
    def evaluator_factory(scale):
        def evaluator(value, factor=scale):
            return factor * value

        return evaluator

    first = provenance.scientific_input_manifest(evaluator_factory(1.0))
    second = provenance.scientific_input_manifest(evaluator_factory(2.0))

    assert first["complete"] is True
    assert first["record"]["source_file_sha256"]
    assert first["record"]["defaults"] == [1.0]
    assert first["fingerprint"] != second["fingerprint"]


def test_partial_callable_fingerprints_function_arguments_without_wrapper_source():
    def evaluate(value, *, scale):
        return scale * value

    first = provenance.scientific_input_manifest(partial(evaluate, scale=1.0))
    second = provenance.scientific_input_manifest(partial(evaluate, scale=2.0))

    assert first["complete"] is True
    assert first["record"]["kind"] == "partial_callable"
    assert first["record"]["keywords"] == {"scale": 1.0}
    assert first["fingerprint"] != second["fingerprint"]


def test_mesh_executable_identity_preserves_reference_cell_node_order():
    coordinates = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        dtype=float,
    )

    def domain(order):
        topology = SimpleNamespace(
            dim=2,
            cell_name=lambda: "quadrilateral",
            index_map=lambda _dimension: SimpleNamespace(size_local=1),
        )
        geometry = SimpleNamespace(
            dofmaps=(np.asarray((order,), dtype=np.int32),),
            input_global_indices=np.arange(4, dtype=np.int64),
            x=coordinates,
            dim=2,
        )
        return SimpleNamespace(
            topology=topology,
            geometry=geometry,
            comm=MPI.COMM_SELF,
        )

    forward = mesh_executable_identity(domain((0, 1, 2, 3)))
    reversed_cell = mesh_executable_identity(domain((0, 3, 2, 1)))

    assert forward["cell_node_order"] == "dolfinx_geometry_dofmap"
    assert forward["schema"] == "agentfem.mesh-executable-identity.v2"
    assert forward["coordinate_element"] is None
    assert forward["mesh_sha256"] == forward["connectivity_sha256"]
    assert forward["connectivity_sha256"] != reversed_cell["connectivity_sha256"]


def test_mesh_executable_identity_binds_absolute_coordinates_losslessly():
    def domain(coordinates):
        selected = np.asarray(coordinates, dtype=float)
        topology = SimpleNamespace(
            dim=1,
            cell_name=lambda: "interval",
            index_map=lambda _dimension: SimpleNamespace(size_local=1),
        )
        geometry = SimpleNamespace(
            dofmaps=(np.asarray(((0, 1),), dtype=np.int32),),
            input_global_indices=np.arange(2, dtype=np.int64),
            x=selected.reshape((-1, 1)),
            dim=1,
        )
        return SimpleNamespace(
            topology=topology,
            geometry=geometry,
            comm=MPI.COMM_SELF,
        )

    origin = mesh_executable_identity(domain((0.0, 0.01)))
    translated = mesh_executable_identity(domain((1.0e12, 1.0e12 + 0.01)))
    shortened = mesh_executable_identity(domain((1.0e12, 1.0e12 + 0.009)))

    assert origin["coordinate_key"] == "exact_ieee754_hex_with_input_node_id"
    assert origin["connectivity_sha256"] != translated["connectivity_sha256"]
    assert translated["connectivity_sha256"] != shortened["connectivity_sha256"]


def test_mesh_executable_identity_binds_coordinate_element_semantics():
    def domain(degree):
        geometry_element = basix.create_element(
            basix.ElementFamily.P,
            basix.CellType.triangle,
            degree,
            lagrange_variant=basix.LagrangeVariant.gll_warped,
        )
        coordinates = np.asarray(geometry_element.points, dtype=float)
        coordinate_element = ufl.Mesh(
            element("Lagrange", "triangle", degree, shape=(2,))
        )
        return mesh.from_arrays(
            cells=[list(range(len(coordinates)))],
            coordinates=coordinates,
            coordinate_element=coordinate_element,
            comm=MPI.COMM_SELF,
        )

    linear = mesh_executable_identity(domain(1))
    quadratic = mesh_executable_identity(domain(2))

    assert linear["coordinate_element"]["degree"] == 1
    assert quadratic["coordinate_element"] == {
        "kind": "geometry_identity",
        "cell_type": "triangle",
        "topological_dimension": 2,
        "geometric_dimension": 2,
        "basis_family": "P",
        "degree": 2,
        "variant": "gll_warped",
        "mapping": "identity",
        "nodes_per_cell": 6,
        "high_order": True,
        "embedded": False,
    }
    assert linear["mesh_sha256"] != quadratic["mesh_sha256"]


def test_meshtags_executable_identity_binds_membership_and_mesh():
    from dolfinx import mesh as dolfinx_mesh

    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (2, 1),
        comm=MPI.COMM_SELF,
        cell_type="quadrilateral",
    )
    first = dolfinx_mesh.meshtags(
        domain,
        domain.topology.dim,
        np.asarray((0, 1), dtype=np.int32),
        np.asarray((1, 2), dtype=np.int32),
    )
    changed = dolfinx_mesh.meshtags(
        domain,
        domain.topology.dim,
        np.asarray((0, 1), dtype=np.int32),
        np.asarray((2, 1), dtype=np.int32),
    )

    identity = meshtags_executable_identity(domain, first)
    changed_identity = meshtags_executable_identity(domain, changed)

    assert identity["schema"] == "agentfem.meshtags-executable-identity.v1"
    assert identity["global_tagged_entities"] == 2
    assert identity["mesh_sha256"] == mesh_executable_identity(domain)["mesh_sha256"]
    assert identity["meshtags_sha256"] != changed_identity["meshtags_sha256"]


def test_empty_result_does_not_claim_complete_input_coverage():
    manifest = results.SimulationResult("undeclared").scientific_input_manifest()

    assert manifest["complete"] is False
    assert manifest["missing"] == (
        {
            "path": "result:undeclared",
            "reason": "no_scientific_inputs_declared",
        },
    )
