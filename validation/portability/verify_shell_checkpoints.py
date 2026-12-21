# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check transferred shell restart payloads against a trusted inventory of stations.

Seals can reference a JSON descriptor without registering every nested
payload. Check that no entire station went missing, then use each host's
own recorded sizes and hashes. Numerical equality is tested separately.
"""
import argparse
import json
import math
from pathlib import Path

from agentfem.checkpointing import validate_checkpoint_record


def inventory(project):
    result, = project.glob("outputs/**/result.json")
    root = result.parent.resolve()
    stations = {}
    for path in root.rglob("*.json"):
        if not path.resolve().is_relative_to(root):
            raise ValueError("Checkpoint descriptor outside the run.")
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema") not in {
                "flat-plastic-shell.spatial.v1", "private-flat-plastic-shell.v1"}:
            continue
        if not math.isfinite(record["time"]) or record["increment"] < 0:
            raise ValueError("Invalid accepted state.")
        files = {"state": record["bundle"]["record"], "section": record["section"]}
        for kind, group in (("surface", record.get("spatial_contact", {}).get("pairs", {})),
                            ("profile", record.get("profile_friction", {}))):
            for name, item in group.items():
                files[kind, name] = item["file"]
        seen = set()
        for item in files.values():
            name = item["path"]
            if (not name or name in seen or any(c in name for c in "/\\:")
                    or not name.endswith(".npz") or (path.parent / name).is_symlink()
                    or not (path.parent / name).resolve().is_relative_to(root)):
                raise ValueError("Invalid checkpoint payload path.")
            validate_checkpoint_record(path.parent, item)
            seen.add(name)
        # An adaptive step may reach the same physical station in a
        # different number of accepted increments on another backend.
        stations[path.relative_to(root).as_posix()] = (
            record["schema"], record["time"], set(files))
    if not stations:
        raise ValueError("Expected at least one shell checkpoint.")
    return stations


def verify(reference, candidate):
    expected, received = map(inventory, (reference, candidate))
    if expected != received:
        raise ValueError("Different checkpoint stations or payload roles.")
    return {"stations": len(received), "payloads": sum(len(row[-1]) for row in received.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    if args.candidate is None:
        print(json.dumps({"project": args.reference.name, "stations": len(inventory(args.reference))}))
    else:
        print(json.dumps(verify(args.reference, args.candidate)))
