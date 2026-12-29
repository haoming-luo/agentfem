# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Review real result seals with tiny saved records, without running a project."""

from hashlib import sha256
from importlib.metadata import Distribution
import json
from pathlib import Path
import zipfile

import pytest

from agentfem import provenance, verification
from agentfem.cli import _verification_gate
from tools import check_cast3m_downloads as audit


def _publication(project, **changes):
    folder = project / "outputs" / "001-baseline"
    folder.mkdir(parents=True)
    path, record = folder / "result.json", folder / "execution.json"
    installed = project.parent / "site" / "agentfem"
    run = dict(run_id="machine-id", directory_name=folder.name, project_root=str(project),
               result_manifest=str(path), execution_record=str(record))
    execution = dict(run, status="completed", structured_result=True)
    runtime = dict(mode="installed_distribution", source=None, source_root=None,
                   environment_consistent=True, runtime_version="1", distribution_version="1",
                   imported_package=str(installed), installed_distribution=str(installed))
    force = verification.VerificationClaim.compare(
        name="support", observable="Fy", actual=-2, expected=-2, reference="force balance"
    )
    report = verification.report(force).as_dict()
    doc = dict(schema="agentfem.simulation-result", metadata={"run": run}, status="completed",
               trust_level=report["trust_level"], verification=report, artifacts={"force": "force.csv"},
               runtime={"report": {"execution": runtime}})
    (folder / "force.csv").write_bytes(b"Fy\n-2\n")

    def save():
        doc["provenance_seal"] = provenance.seal_manifest(doc, base=folder, producer_version="1")
        path.write_text(json.dumps(doc))
        record.write_text(json.dumps(execution))

    save()
    gate = _verification_gate(execution, record)
    receipt = dict(execution, verification_gate=gate)
    # Even a freshly sealed inconsistent result must not inherit the original pass.
    sections = dict(run=run, runtime=runtime, execution=execution, receipt=receipt, gate=gate,
                    report=report, claim=report["claims"][0])
    for section, change in changes.items():
        sections[section].update(change)
    save()
    return receipt, project, installed, "1"


def test_machine_id_is_not_the_output_directory(tmp_path):
    args = _publication(tmp_path)
    path = Path(args[0]["result_manifest"])
    assert audit._review(*args) == dict(run="machine-id", claims=1,
                                         result_sha256=sha256(path.read_bytes()).hexdigest())
    (path.parent / "force.csv").write_bytes(b"Fy\n+2\n")
    with pytest.raises(ValueError):
        audit._review(*args)


@pytest.mark.parametrize("changes", [
    {"run": {"run_id": "001-baseline"}},
    {"receipt": {"directory_name": "machine-id"}},
    {"execution": {"directory_name": "002-newer"}},
    {"execution": {"status": "failed"}},
    {"receipt": {"structured_result": 1}},
    {"gate": {"passed": 1}},
    {"runtime": {"environment_consistent": False}},
    {"runtime": {"imported_package": "other/agentfem"}},
    {"runtime": {"distribution_version": "2"}},
    {"report": {"claims": []}},
    {"report": {"converged": False}},
    {"claim": {"kind": "runtime"}},
    {"claim": {"status": "failed"}},
])
def test_inconsistent_records_cannot_reuse_a_passing_receipt(tmp_path, changes):
    args = _publication(tmp_path, **changes)
    with pytest.raises(ValueError):
        audit._review(*args)


@pytest.mark.parametrize("changed", ["__init__.py", "stale.so", "extra.py", "stale.pyd", "old.pyc"])
def test_installed_code_must_match_in_both_directions(tmp_path, monkeypatch, changed):
    package = tmp_path / "agentfem"
    (package / "__pycache__").mkdir(parents=True)
    (package / "__pycache__/__init__.cpython-311.pyc").touch()
    source = package / "__init__.py"
    source.write_bytes(b"__version__ = '1'\n")
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.write(source, "agentfem/__init__.py")
    dist = Distribution.at(tmp_path / "agentfem-1.dist-info")
    monkeypatch.setattr(audit, "distribution", lambda name: dist)
    monkeypatch.setattr(audit, "installed_environment", lambda target: ("1", {}))
    assert audit._installed(wheel) == ("1", {}, package, 1)
    (package / changed).write_bytes(b"other")
    with pytest.raises(ValueError):
        audit._installed(wheel)
