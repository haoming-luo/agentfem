# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from agentfem import _native_identity as native


def _record(prefix, name, path, **changes):
    row = {"_path": path.relative_to(prefix).as_posix(),
           "sha256_in_prefix": hashlib.sha256(path.read_bytes()).hexdigest(),
           "sha256": "pre-relocation", "prefix_placeholder": "/build"}
    row.update(changes)
    meta = prefix / "conda-meta"
    meta.mkdir(exist_ok=True)
    (meta / f"{name}-1-test.json").write_text(json.dumps(
        {"name": name, "version": "1", "paths_data": {"paths": [row]}}))


def test_managed_hash_requires_post_relocation_identity(tmp_path):
    path = tmp_path / "a.so"
    path.write_bytes(b"installed")
    _record(tmp_path, "agentfem", path)
    native._verify(tmp_path, "agentfem", "1", path)
    with pytest.raises(ImportError, match="identity mismatch"):
        native._verify(tmp_path, "agentfem", "2", path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _record(tmp_path, "agentfem", path, sha256_in_prefix=None, sha256=digest)
    with pytest.raises(ImportError, match="SHA-256"):
        native._verify(tmp_path, "agentfem", "1", path)
    _record(tmp_path, "agentfem", path, sha256_in_prefix=None, sha256=digest, prefix_placeholder=None)
    native._verify(tmp_path, "agentfem", "1", path)
    path.write_bytes(b"stale")
    with pytest.raises(ImportError, match="SHA-256"):
        native._verify(tmp_path, "agentfem", "1", path)


def test_managed_missing_and_shadowed_binaries(tmp_path):
    guard = native._Guard(tmp_path, tmp_path, "1")
    name = "agentfem._hill_surface"
    assert guard.find_spec("unrelated") is None
    with pytest.raises(ModuleNotFoundError) as missing:
        guard.find_spec(name, [str(tmp_path)])
    assert missing.value.name == name
    candidates = [tmp_path / ("_hill_surface" + suffix) for suffix in EXTENSION_SUFFIXES[:2]]
    for binary in candidates:
        binary.touch()
    with pytest.raises(ImportError, match="Conflicting"):
        guard.find_spec(name, [str(tmp_path)])
    assert guard.details[name]["candidates"] == list(map(str, candidates))


def test_gmp_must_be_owned_and_inside_prefix(tmp_path, monkeypatch):
    root = tmp_path / "agentfem"
    root.mkdir()
    binary = root / ("_q1_native" + EXTENSION_SUFFIXES[0])
    binary.touch()
    _record(tmp_path, "agentfem", binary)
    guard = native._Guard(root, tmp_path, "1")
    name = "agentfem._q1_native"
    gmp = tmp_path / "external.dylib"
    monkeypatch.setattr(native, "_gmp_origin", lambda _: gmp)
    with pytest.raises(ImportError, match="outside"):
        guard.find_spec(name, [str(root)])
    assert guard.details[name]["gmp_path"] == str(gmp)
    gmp = tmp_path / "lib" / "libgmp.so"
    gmp.parent.mkdir()
    gmp.touch()
    with pytest.raises(ImportError, match="Conda record"):
        guard.find_spec(name, [str(root)])
    _record(tmp_path, "gmp", gmp)
    assert guard.find_spec(name, [str(root)]).origin == str(binary)
    assert guard.details[name]["identity"] == "verified"


@pytest.mark.skipif(sys.platform == "win32", reason="Unix Conda marker")
def test_direct_solver_import_rejects_shadow_before_initialization(tmp_path):
    root = tmp_path / "agentfem"
    root.mkdir()
    for file in ("__init__.py", "_api_contract.py", "_native_identity.py", "_small_matrix.py"):
        shutil.copy(Path(native.__file__).with_name(file), root)
    (root / "_conda_native_v1").touch()
    (root / "_hex_native.py").write_text("raise AssertionError('shadow executed')")
    subprocess.run([sys.executable, "-c", """
import agentfem, numpy as np
from agentfem import _small_matrix as matrix
assert matrix._native_determinants is None
assert matrix.determinants_3x3(np.eye(3)[None])[0] == 1
try:
    import agentfem._hex_native
except ImportError as exc:
    assert 'Not a binary extension' in str(exc)
else:
    raise AssertionError('unexpected import')
assert agentfem._native_guard.details['agentfem._hex_native']['identity'] == 'rejected'
"""], cwd=tmp_path, check=True)
