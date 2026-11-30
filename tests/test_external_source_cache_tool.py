# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""External evidence integrity is independent of the installed solver."""
import hashlib
import json
from pathlib import Path
import runpy

import pytest

check_cache = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 "tools/check_external_source_cache.py"))["check_cache"]


def test_cache_match_missing_mismatch_and_explicit_scope(tmp_path):
    original = tmp_path / "original.txt"
    original.write_bytes(b"reference")
    record = {"id": "REF", "local_original": "original.txt (outside repository)",
              "sha256": hashlib.sha256(b"reference").hexdigest(),
              "files": [{"name": "unlocated.csv"}]}
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [record]}))
    assert check_cache(manifest, tmp_path)["passed"]
    original.write_bytes(b"changed")
    report = check_cache(manifest, tmp_path)
    assert not report["passed"] and report["records"][0]["status"] == "mismatch"
    assert report["dataset_files_without_local_path"] == [{"source_id": "REF", "name": "unlocated.csv"}]
    original.unlink()
    assert check_cache(manifest, tmp_path)["records"][0]["status"] == "missing"


@pytest.mark.parametrize("path", ["../outside.txt", "/outside.txt"])
def test_cache_rejects_paths_outside_declared_root(tmp_path, path):
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [
        {"id": "REF", "local_original": path, "sha256": "0"*64}]}))
    with pytest.raises(ValueError, match="within"):
        check_cache(manifest, tmp_path)
