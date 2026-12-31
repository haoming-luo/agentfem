# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The library is external; exercise the same three-way check with small fixtures."""

from hashlib import sha256
import json
import zipfile

import pytest

from validation.cast3m.audit_library import audit, main


def _zip(root, case, **changes):
    folder = f"AgentFEM-{case}"
    files = {"README.md": b"read me"}
    for name in ("case.py", "agentfem.toml"):
        files[name] = (root / "assets" / case / name).read_bytes()
    files.update(changes)
    with zipfile.ZipFile(root / "downloads" / f"{folder}.zip", "w") as archive:
        for name, data in files.items():
            archive.writestr(f"{folder}/{name}", data)


def _site(tmp_path, projects):
    root = tmp_path / "benchmarks"
    (root / "downloads").mkdir(parents=True)
    cards = []
    for case, script in projects.items():
        directory = root / "assets" / case
        directory.mkdir(parents=True)
        row = {"id": case, "batch": 23 if script else "platform", "deck": case.split("-")[0]}
        files = {"poster": "view.png", "animation": "view.gif"}
        if script is not None:
            files.update(code="case.py", manifest="agentfem.toml")
        for key, name in files.items():
            content = {"case.py": script, "agentfem.toml": '[project]\nentrypoint="case.py"'}
            data = content.get(name, name).encode()
            (directory / name).write_bytes(data)
            row[key] = f"assets/{case}/{name}"
            field = {"poster": "png", "animation": "gif"}.get(key, key)
            row[f"{field}_sha256"] = sha256(data).hexdigest()
        if script is not None:
            _zip(root, case)
        cards.append(row)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "benchmarks.json").write_text(json.dumps(cards))
    return root


def test_static_evidence_and_review_signals_are_not_errors(tmp_path, capsys):
    script = """from agentfem import models as m
from numpy.linalg import solve as invert
model = m.create()
u = model.field()
model.fix(u)
step = model.step()
result = step.solve_result()
x = invert(K, F)
raise RuntimeError("must not execute")
"""
    root = _site(tmp_path, {"first": script, "next": script + "m.next_only()\n", "ref-review": None})
    assert main([str(root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["sources"] == {"parsed": 2, "media_only": 1}
    assert report["counts"]["batches"] == {"23": 2, "platform": 1}
    assert report["cases"]["ref-review"]["deck"] == "ref"
    assert report["cases"]["first"]["public_calls"] == ["agentfem.models.create"]
    assert "step" in report["cases"]["first"]["receiver_methods"]
    review = report["review"]
    assert review["single_case_calls"] == {"agentfem.models.next_only": "next"}
    assert review["repeated_blocks"][0]["statements"] == 7
    assert any("numpy.linalg.solve" in hint for hint in review["signals"])


def test_environment_sources_prompt_review_without_scoring_or_running(tmp_path):
    script = """import os as runtime
from os import getenv as option, environ as settings
load = option("LOAD", 10)
window = settings.get("WINDOW", 1)
threads = runtime.environ["OMP_NUM_THREADS"]
note = 'os.getenv("not an input")'
raise RuntimeError("never run a case to inspect it")
"""
    report = audit(_site(tmp_path, {"rod": script}))
    signals = report["review"]["signals"]
    assert sorted(s for s in signals if "environment dependency" in s) == [
        "rod:3: review environment dependency os.getenv",
        "rod:4: review environment dependency os.environ",
        "rod:5: review environment dependency os.environ",
    ]
    assert not report["errors"]


def test_private_api_invalid_python_and_orphans_are_all_reported(tmp_path, capsys):
    root = _site(tmp_path, {
        "private": "from agentfem.models import _foo as f\nimport agentfem as af\naf._engine.run()",
        "broken": "def bad(",
        "lost": "import agentfem",
        "other": None,
    })
    catalog = tmp_path / "tools" / "benchmarks.json"
    cards = json.loads(catalog.read_bytes())
    catalog.write_text(json.dumps([*cards[:-1], cards[0], {"id": "../unsafe"}]))
    (root / "downloads" / "AgentFEM-lost.zip").rename(root / "downloads" / "AgentFEM-stray.zip")
    assert main([str(root)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert set(report["cases"]) == {"private", "broken", "lost", "other", "stray"}
    errors = "\n".join(report["errors"])
    for reason in ("private import", "private access", "invalid Python", "missing or linked ZIP",
                   "other: absent", "stray: absent", "duplicate id", "unsafe"):
        assert reason in errors


@pytest.mark.parametrize("change", ["case.py", "agentfem.toml", "unexpected.py"])
def test_zip_and_catalog_are_checked_independently(tmp_path, change):
    root = _site(tmp_path, {"beam": "import agentfem"})
    _zip(root, "beam", **{change: b"different"})
    (root / "assets" / "beam" / "view.png").write_bytes(b"changed")
    report = audit(root)
    assert any("invalid ZIP" in error for error in report["errors"])
    assert any("png_sha256 mismatch" in error for error in report["errors"])


def test_missing_project_and_bad_entrypoint_do_not_count_as_media_only(tmp_path):
    root = _site(tmp_path, {"gone": "x = 1", "wrong": "x = 2"})
    (root / "assets" / "gone" / "case.py").unlink()
    (root / "assets" / "wrong" / "agentfem.toml").write_text('[project]\nentrypoint="other.py"')
    report = audit(root)
    assert report["cases"]["gone"]["source"] == "missing"
    assert "wrong: invalid project entrypoint" in report["errors"]
    assert "wrong: manifest_sha256 mismatch" in report["errors"]


def test_dynamic_private_import_and_circular_reference(tmp_path):
    root = _site(tmp_path, {"rod": """from importlib import import_module as load
from agentfem.verification import VerificationClaim as Claim
load("agentfem._private")
Claim.compare(actual=target, expected=target)
"""})
    report = audit(root)
    assert report["errors"] == ["rod:3: private import agentfem._private"]
    assert any("self-referenced" in hint for hint in report["review"]["signals"])


def test_broken_catalog_does_not_hide_disk_projects(tmp_path):
    root = _site(tmp_path, {"beam": "import agentfem as af\naf.models.create()"})
    (tmp_path / "tools" / "benchmarks.json").write_text("{")
    report = audit(root)
    assert any("unreadable catalog" in e for e in report["errors"])
    assert report["cases"]["beam"]["public_calls"] == ["agentfem.models.create"]


def test_distribution_checks_the_public_workflow_without_running_it(tmp_path, capsys):
    script = """from agentfem import project as p
from agentfem.verification import VerificationClaim as Claim
run = p.current_run()
claim = Claim.compare(actual=measured, expected=independent)
run.publish(result)
"""
    root = _site(tmp_path, {"valid": script, "media": None})
    assert main([str(root), "--distribution"]) == 0
    assert not json.loads(capsys.readouterr().out)["errors"]
    invalid = """from agentfem.benchmarks import solve_case as solve
from agentfem.operators import assemble_vector as assemble
assert solve()
assemble(load).destroy()
"""
    report = audit(_site(tmp_path / "other", {"bad": invalid}), distribution=True)
    errors = "\n".join(report["errors"])
    for key in ("assert", "benchmarks", "assemble_vector", "destroy", "current_run",
                "VerificationClaim", "publication"):
        assert key in errors


def test_quantity_gate_belongs_to_the_published_result(tmp_path):
    source = """from agentfem import project
run = project.current_run()
result.check_quantity("U", expected=12, reference="free end")
run.publish(result)
"""
    for i, text in enumerate((source, source.replace("result.check", "other.check"),
                              source.replace("expected=12, ", ""))):
        errors = audit(_site(tmp_path / str(i), {"beam": text}), distribution=True)["errors"]
        assert bool(errors) == bool(i)


def test_source_audit_never_scans_old_runs_or_overwrites_duplicate_names(tmp_path, capsys):
    root = _site(tmp_path, {"beam": "from agentfem import models as m\nm.create()"})
    case = root / "assets" / "beam"
    (case / "outputs").mkdir()
    (case / "outputs" / "case.py").write_text("invalid python")
    assert main(["--projects", str(root / "assets")]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["ids"] == 1
    assert main(["--projects", str(root / "assets"), str(case)]) == 1
    assert "multiple projects named beam" in capsys.readouterr().out
