# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-register integrity without private caches or network access."""

from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def register():
    return json.loads((ROOT/"evidence/creep/sources-051.json").read_text())


def test_source_ids_and_reconstructable_links():
    data = register()
    ids = [row["id"] for row in data["sources"]]
    assert len(ids) == len(set(ids))
    for row in data["sources"]:
        parsed = urlsplit(row["url"])
        assert parsed.scheme == "https" and parsed.netloc, row["id"]
        for key in ("accessed", "page_acquired", "published"):
            if key in row:
                date.fromisoformat(row[key])


def test_repository_evidence_targets_exist():
    data = register()
    for key in ("source_register", "evidence_guide"):
        assert (ROOT/data[key]).is_file()
    keys = ("protocol", "assessment", "runner", "assessor", "audit",
            "transient_assessment", "derived_table")
    for row in data["sources"]:
        targets = [row[key] for key in keys if key in row]+row.get("tests", [])
        for target in targets:
            path = target.split("::", 1)[0]
            assert not Path(path).is_absolute(), (row["id"], target)
            assert (ROOT/path).is_file(), (row["id"], target)


def test_recorded_hashes_are_complete_and_cached_originals_are_distinct():
    for row in register()["sources"]:
        for item in (row, *row.get("files", [])):
            for key in ("sha256", "page_sha256"):
                if key in item:
                    assert re.fullmatch(r"[0-9a-f]{64}", item[key]), (row["id"], key)
        if "local_page_cache" in row or "local_original" in row:
            assert row["repository_raw_files"] is False
            assert "page_sha256" in row or "sha256" in row
