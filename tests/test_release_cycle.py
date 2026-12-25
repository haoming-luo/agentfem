# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise a release and the next PR on both sides of tag creation."""

import json
from pathlib import Path
import sys

import pytest

from ci_validation_scope import classify_changes
from tools import release_cycle as cycle


@pytest.fixture
def freeze(tmp_path, monkeypatch):
    root = tmp_path / "clean release"
    package = root / "src/agentfem"
    (package / "release").mkdir(parents=True)
    (root / "docs").mkdir()
    monkeypatch.setattr(cycle.gate, "ROOT", root)
    monkeypatch.setattr(cycle.gate, "SOURCE_PACKAGE", package)
    git = cycle._git
    git("init", "--quiet")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "tag.gpgsign", "false")
    project = root / "pyproject.toml"
    project.write_text('[project]\nversion = "1.2.9.dev0"\n')
    git("add", ".")
    git("commit", "-qm", "development")
    project.write_text('[project]\nversion = "1.2.9"\n')
    (package / "__init__.py").write_text('__version__ = "1.2.9"\n')
    (root / "docs/agentfem.json").write_text(
        json.dumps({"version": "1.2.9"}, indent=2) + "\n"
    )
    contract = {
        "schema": "agentfem.release-contract",
        "target_version": "1.2.9",
        "channel": "stable",
        "workflows": [{"id": "a", "maturity": "experimental", "evidence": ["test"]}],
        "required_gates": ["a"],
    }
    cycle.gate.release_contract_path().write_text(json.dumps(contract, indent=2) + "\n")
    git("add", ".")
    git("commit", "-qm", "freeze")
    return root


def test_first_pr_cannot_reuse_final_version_even_before_tag(freeze):
    assert cycle.prepare(base="HEAD^")
    for tagged in (False, True):
        if tagged:
            cycle._git("tag", "v1.2.9")
        with pytest.raises(ValueError, match="already declares stable"):
            cycle.prepare(base="HEAD")
        assert not cycle._git("status", "--porcelain")


def test_patch_and_local_handoff_agree(freeze, monkeypatch):
    path = freeze.parent / "handoff.patch"
    monkeypatch.setattr(
        sys, "argv", ["release_cycle", "--base", "HEAD^", "--output", str(path)]
    )
    cycle.main()
    assert not cycle._git("status", "--porcelain")
    contract = cycle.gate.release_contract_path()
    original = contract.read_bytes()
    cycle._git("tag", "-a", "v1.2.9", "-m", "release")
    monkeypatch.setattr(sys, "argv", ["release_cycle", "--apply"])
    cycle.main()
    assert cycle.gate.check_versions() == "1.2.10.dev0"
    assert cycle.gate.check_release_contract() == dict(
        json.loads(original), target_version="1.2.10.dev0", channel="development"
    )
    assert (
        json.loads((freeze / "docs/agentfem.json").read_bytes())["version"]
        == "1.2.10.dev0"
    )
    assert contract.read_bytes() == original
    assert len(cycle._git("status", "--porcelain").splitlines()) == 4
    cycle.main()
    assert not cycle.prepare(base="HEAD")
    cycle._git("apply", "--reverse", "-", input=path.read_bytes())
    assert not cycle._git("status", "--porcelain")


@pytest.mark.parametrize(
    "problem", ["dirty", "wrong-tag", "collision", "manifest", "channel"]
)
def test_unsafe_handoff_preserves_every_file(freeze, monkeypatch, problem):
    cycle._git("tag", "v1.2.9", "HEAD^" if problem == "wrong-tag" else "HEAD")
    if problem == "dirty":
        (freeze / "draft").write_text("user work")
    if problem == "collision":
        cycle.gate.release_contract_path("1.2.10.dev0").write_text("existing contract")
    if problem == "manifest":
        (freeze / "docs/agentfem.json").write_text("{}")
    if problem == "channel":
        p = cycle.gate.release_contract_path()
        p.write_text(p.read_text().replace('"stable"', '"development"'))
    monkeypatch.setattr(sys, "argv", ["release_cycle", "--apply"])

    def snapshot():
        return {
            p: p.read_bytes()
            for p in freeze.rglob("*")
            if p.is_file() and ".git" not in p.parts
        }

    before = snapshot()
    with pytest.raises(ValueError):
        cycle.main()
    assert snapshot() == before


def test_guard_precedes_numerical_jobs_without_publishing():
    source = (
        Path(__file__).resolve().parents[1] / ".github/workflows/test.yml"
    ).read_text()
    scope = source.split("  release-candidate:", 1)[0]
    assert 'python -m tools.release_cycle --base "$BASE_SHA"' in scope
    assert "actions/upload-artifact" in scope and "next-development.patch" in scope
    assert "contents: write" not in scope and "--apply" not in scope
    assert classify_changes(["tools/release_cycle.py"]).level == "release"
