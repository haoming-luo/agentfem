# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import tomllib

import pytest

import extension_gate


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "examples" / "extensions" / "reference_material"


def test_installed_core_hash_ignores_only_runtime_bytecode(tmp_path):
    package = tmp_path / "agentfem"
    package.mkdir()
    (package / "core.py").write_text("VALUE = 1\n", encoding="utf-8")
    before = extension_gate._tree_sha256(package)

    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "core.cpython-311.pyc").write_bytes(b"runtime cache")
    assert extension_gate._tree_sha256(package) == before

    (package / "core.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert extension_gate._tree_sha256(package) != before


def test_reference_extension_is_a_separate_distribution_and_entry_point():
    configuration = tomllib.loads((REFERENCE / "pyproject.toml").read_text())
    project = configuration["project"]

    assert project["name"] == "agentfem-reference-material"
    assert project["dependencies"] == ["agentfem>=0.3.8"]
    assert configuration["project"]["entry-points"]["agentfem.extensions"] == {
        "agentfem-reference-material": "agentfem_reference_material:extension"
    }
    assert not (REFERENCE / "src" / "agentfem").exists()


def test_reference_project_declares_the_extension_without_source_paths():
    configuration = tomllib.loads((REFERENCE / "project" / "agentfem.toml").read_text())
    source = (REFERENCE / "project" / "case.py").read_text(encoding="utf-8")

    assert configuration["extensions"]["required"] == ["agentfem-reference-material"]
    assert "sys.path" not in source
    assert "agentfem_reference_material" not in source


def _distribution(root, name, module, pin, *, point=None):
    """Tiny pip-like target. Importing either package would fail the test."""
    info = root / (name.replace("-", "_") + "-1.0.dist-info")
    info.mkdir()
    (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
    (info / "direct_url.json").write_text(
        json.dumps({"archive_info": {"hashes": {"sha256": pin}}})
    )
    if point:
        (info / "entry_points.txt").write_text("[agentfem.extensions]\n" + point)
    path = root / module
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("raise RuntimeError('must not load during discovery')")
    (info / "RECORD").write_text(f"{module},,\n")
    return info


@pytest.fixture
def pair(tmp_path):
    _distribution(tmp_path, "agentfem", "agentfem/__init__.py", "a" * 64)
    return _distribution(
        tmp_path,
        "lab-package",
        "acme/materials/model.py",
        "b" * 64,
        point="lab.v1 = acme.materials.model:provider\n",
    )


def _inspect(path):
    return extension_gate._candidate_identity(path, "lab.v1", "a" * 64, "b" * 64)


def test_checks_both_local_distributions_without_importing(pair):
    assert _inspect(pair.parent) == (
        "1.0",
        {
            "entry_point": "acme.materials.model:provider",
            "distribution": "lab-package",
            "distribution_version": "1.0",
        },
    )
    (pair / "direct_url.json").write_text(
        json.dumps({"archive_info": {"hash": "sha256=" + "b" * 64}})
    )
    assert _inspect(pair.parent)[0] == "1.0"


@pytest.mark.parametrize(
    "receipt",
    [
        "{}",
        "null",
        "{",
        '{"archive_info":{"hashes":[]}}',
        json.dumps({"archive_info": {"hashes": {"sha256": "a" * 64}}}),
        json.dumps(
            {"archive_info": {"hash": "sha256=wrong", "hashes": {"sha256": "b" * 64}}}
        ),
    ],
)
def test_rejects_missing_mismatched_or_contradictory_receipt(pair, receipt):
    (pair / "direct_url.json").write_text(receipt)
    with pytest.raises(RuntimeError, match="Wheel receipt"):
        _inspect(pair.parent)


def test_disallows_reversed_candidates_and_incomplete_install(pair):
    with pytest.raises(RuntimeError, match="Wheel receipt"):
        extension_gate._candidate_identity(pair.parent, "lab.v1", "b" * 64, "a" * 64)
    _distribution(pair.parent, "extra", "extra.py", "c" * 64)
    with pytest.raises(RuntimeError, match="one other"):
        _inspect(pair.parent)


def test_cannot_borrow_provider_from_the_host(pair, tmp_path_factory, monkeypatch):
    host = tmp_path_factory.mktemp("host")
    _distribution(
        host,
        "other-package",
        "ambient.py",
        "c" * 64,
        point="lab.v1 = ambient:provider\n",
    )
    monkeypatch.syspath_prepend(str(host))
    (pair / "entry_points.txt").write_text("[agentfem.extensions]\nother = x:y\n")
    with pytest.raises(RuntimeError, match="exactly once"):
        _inspect(pair.parent)
    (pair / "entry_points.txt").write_text(
        "[agentfem.extensions]\nlab.v1 = ambient:provider\n"
    )
    with pytest.raises(RuntimeError, match="absent"):
        _inspect(pair.parent)


def test_rejects_entry_point_borrowing_a_core_module(pair):
    (pair / "entry_points.txt").write_text(
        "[agentfem.extensions]\nlab.v1 = agentfem:provider\n"
    )
    with pytest.raises(RuntimeError, match="not owned"):
        _inspect(pair.parent)


def test_refuses_short_source_commit_before_install(tmp_path):
    with pytest.raises(ValueError, match="full Git commit"):
        extension_gate.accept_extension(
            core_wheel=tmp_path / "core.whl",
            extension_wheel=tmp_path / "lab.whl",
            project=tmp_path,
            extension="lab.v1",
            core_commit="abcd1234",
        )
