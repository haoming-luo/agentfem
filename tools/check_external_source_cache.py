# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify explicitly located external originals without downloads or FEM imports."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def check_cache(manifest, workspace):
    manifest, workspace = Path(manifest), Path(workspace).resolve()
    payload = manifest.read_bytes()
    records, unlocated = [], []
    fields = (("local_original", "sha256"), ("local_page_cache", "page_sha256"),
              ("related_page_cache", "related_page_sha256"))
    for source in json.loads(payload)["sources"]:
        for path_key, hash_key in fields:
            if path_key not in source:
                continue
            # Existing source records append a human-readable location note.
            relative = source[path_key].split(" (", 1)[0]
            target = (workspace / relative).resolve()
            if Path(relative).is_absolute() or not target.is_relative_to(workspace):
                raise ValueError(f"Source {source['id']} must stay within the declared workspace.")
            expected = source[hash_key]
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Source {source['id']} has an invalid SHA-256.")
            actual = None
            if target.is_file():
                digest = hashlib.sha256()
                with target.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024*1024), b""):
                        digest.update(block)
                actual = digest.hexdigest()
            records.append({"source_id": source["id"], "path": relative,
                "status": "missing" if actual is None else "matched" if actual == expected else "mismatch",
                "expected_sha256": expected, "actual_sha256": actual})
        # URL-only dataset entries are not claimed as locally checked.
        unlocated.extend({"source_id": source["id"], "name": item["name"]}
                         for item in source.get("files", []))
    return {"manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "scope": "Declared local_original/local_page_cache/related_page_cache paths only; no download or license assessment.",
        "records": records, "dataset_files_without_local_path": unlocated,
        "passed": bool(records) and all(row["status"] == "matched" for row in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).resolve().parents[1] / "evidence/creep/sources-051.json")
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Root against which recorded local cache paths are resolved.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check_cache(args.manifest, args.workspace)
    text = json.dumps(report, indent=2)+"\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
