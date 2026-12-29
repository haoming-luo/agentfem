# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Recheck an extracted installed-inventory, without running cases or resealing.

Only entries reported as full and verified are eligible. A successful audit
does not promote a partial run or validate physics. Local checks may pass
while an upload filter silently drops a required checkpoint.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from agentfem.provenance import verify_manifest


def inside(root, name):
    if not isinstance(name, str) or not name or ":" in name or "\\" in name:
        raise ValueError("Expected a portable relative path.")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError("Non-portable artifact path.")
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError("Path leaves the archived project.")
    return candidate


def inspect_project(root, item, key="project"):
    folder = inside(root, item[key])
    if sha256(inside(folder, "case.py").read_bytes()).hexdigest() != item["case_sha256"]:
        raise ValueError("case.py differs from the tested input.")
    # Do not let a second run with a different seal satisfy the check.
    matches = []
    for path in inside(folder, "outputs").rglob("result.json"):
        path = inside(folder, path.relative_to(folder).as_posix())
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("provenance_seal", {}).get("seal_id") == item["seal"]:
            matches.append((path, record))
    if len(matches) != 1:
        raise ValueError("Expected one result with the recorded seal.")
    path, record = matches[0]
    if record["status"] != "completed":
        raise ValueError("The selected result is not complete.")
    missing = sorted({p for p in record["artifacts"].values() if not inside(path.parent, p).is_file()})
    check = verify_manifest(path)
    if missing or not check.verified or check.seal_id != item["seal"]:
        return {"missing": missing, "issues": [issue["code"] for issue in check.issues]}
    return None


def _failures(root, items, key):
    failures = {}
    for item in items:
        try:
            error = inspect_project(root, item, key)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            error = {"error": str(exc)}
        if error:
            failures[item[key]] = error
    return failures


def audit(directory):
    report = json.loads((directory / "projects.json").read_text(encoding="utf-8"))
    items = [item for item in report["projects"] if item["scope"] == "full" and item["verified"]]
    names = [item["project"] for item in items]
    if not items or len(set(names)) != len(names) or sorted(names) != sorted(report["coverage"]["full_verified"]):
        raise ValueError("Empty, duplicate or inconsistent verified inventory.")
    failures = _failures(directory / "projects", items, "project")
    result = {"original_verified": len(items), "archive_verified": len(items)-len(failures),
              "incomplete": failures}
    # Project-only archives predate the combined audit. Keep their counts stable.
    inventory = directory / "inventory.json"
    if inventory.exists() or (directory / "templates").exists():
        templates = json.loads(inventory.read_text(encoding="utf-8-sig"))["templates"]
        if (not templates or not all(row["verified"] for row in templates)
                or len({row["template"] for row in templates}) != len(templates)):
            raise ValueError("Empty, unverified or duplicate template inventory.")
        missing = _failures(directory / "templates", templates, "template")
        result.update(original_templates=len(templates), archive_templates=len(templates)-len(missing))
        failures.update({f"templates/{name}": details for name, details in missing.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    try:
        output = audit(parser.parse_args().inventory)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}))
        raise SystemExit(2)
    print(json.dumps(output, indent=2))
    raise SystemExit(1 if output["incomplete"] else 0)
