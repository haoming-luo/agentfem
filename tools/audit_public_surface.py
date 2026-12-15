# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the installed discovery surface with a previous installation."""
import argparse
from importlib import import_module
import inspect
import json
from pathlib import Path

from agentfem import public_api
from agentfem._api_contract import model_methods
from agentfem._api_discovery import callable_record


def snapshot():
    modules = tuple(public_api())
    names = {f"models.Model.{name}" for name in model_methods("all")}
    for label in modules:
        module = import_module(f"agentfem.{label}")
        exports = set(getattr(module, "__all__", ())) | set(getattr(module, "_DOCUMENTED_REEXPORTS", ()))
        for name in sorted(exports | set(vars(module))):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if (inspect.isfunction(obj) or (name in exports and inspect.isclass(obj))) and (
                obj.__module__ or ""
            ).startswith("agentfem."):
                names.add(f"{label}.{name}")
    calls = {}
    for name in sorted(names):
        try:
            record = callable_record(name)
        except ValueError as exc:
            if not isinstance(exc.__cause__, (ValueError, TypeError)):
                raise
            # E.g. exception subclasses with a builtin constructor.
            calls[name] = None
            continue
        calls[name] = {key: record[key] for key in
                       ("callable_kind", "parameters", "returns", "lifecycle") if key in record}
    return {"modules": sorted(modules), "calls": calls}


def _optional_keywords(before, after):
    """Identify a strictly additive call shape, without certifying semantics."""
    if not before or not after or "parameters" not in before or "parameters" not in after:
        return []
    previous, current = before["parameters"], after["parameters"]
    if {**before, "parameters": current} != after or any("name" not in p for p in previous):
        return []
    known = {p["name"] for p in previous}
    if [p for p in current if p.get("name") in known] != previous:
        return []
    additions = [p for p in current if p.get("name") not in known]
    if not all(p.get("name") and not p["name"].startswith("_")
               and p.get("kind") == "keyword_only" and p.get("required") is False
               for p in additions):
        return []
    return [p["name"] for p in additions]


def compare(old, new):
    before, after = old["calls"], new["calls"]
    report = {
        "removed_modules": sorted(set(old["modules"]) - set(new["modules"])),
        "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k]),
        "added": sorted(after.keys() - before.keys()),
    }
    # Keep every difference in the strict review gate, including additions.
    additions = {k: keys for k in report["changed"]
                 if (keys := _optional_keywords(before[k], after[k]))}
    if additions:
        report["optional_keywords_only"] = additions
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New snapshot file; never overwritten.")
    parser.add_argument("--against", type=Path, help="Snapshot made with the previous version.")
    args = parser.parse_args()
    current = snapshot()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(current, stream, indent=2, allow_nan=False)
    report = {"modules": len(current["modules"]), "calls": len(current["calls"]),
              "uninspectable": [k for k, v in current["calls"].items() if v is None]}
    if args.against:
        report.update(compare(json.loads(args.against.read_text(encoding="utf-8")), current))
    print(json.dumps(report, indent=2))
    return int(any(report.get(key) for key in ("removed_modules", "removed", "changed")))


if __name__ == "__main__":
    raise SystemExit(main())
