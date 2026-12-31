# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Static review of a site checkout: python -m validation.cast3m.audit_library SITE/benchmarks

Never run the projects. Public calls are import-qualified spellings, not
proof of export, execution or physical correctness. Receiver methods have
no inferred type. Rarity and shared code are review leads, not violations.
"""

import argparse
import ast
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import tomllib
import zipfile
import zlib


_PROJECT = {"code": "case.py", "manifest": "agentfem.toml"}


def _name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _name(node.value, aliases)
        if base:
            return f"{base}.{node.attr}"
    return ""


def _private(name):
    return name.startswith("agentfem.") and any(p.startswith("_") for p in name.split("."))


def _inspect(data, case, errors, hints, *, distribution=False):
    tree = ast.parse(data)
    imports, public, methods = set(), set(), set()
    aliases = {}
    checked, published = set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for item in node.names:
            if isinstance(node, ast.ImportFrom):
                path = "." * node.level + ((node.module + ".") if node.module else "") + item.name
                aliases[item.asname or item.name] = path
            else:
                path = item.name
                root = path.partition(".")[0]
                aliases[item.asname or root] = path if item.asname else root
            imports.add(path)
            if _private(path):
                errors.append(f"{case}:{node.lineno}: private import {path}")
            if item.name == "*" or path.partition(".")[0] in {"dolfinx", "petsc4py"}:
                hints.append(f"{case}:{node.lineno}: review dependency {path}")

    for node in ast.walk(tree):
        if distribution and isinstance(node, ast.Assert):
            errors.append(f"{case}:{node.lineno}: assert disappears with python -O")
        # Inspect the imported object, not the value of any host variable.
        # Runtime choices and hidden model overrides require different verdicts.
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            source = _name(node, aliases)
            if source in {"os.getenv", "os.getenvb", "os.environ", "os.environb"}:
                hints.append(f"{case}:{node.lineno}: review environment dependency {source}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            name = _name(node, aliases)
            if _private(name):
                errors.append(f"{case}:{node.lineno}: private access {name}")
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and re.search(
            "solve|newton|assemble|integrator", node.name, re.I
        ):
            hints.append(f"{case}:{node.lineno}: local implementation {node.name}")
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func, aliases)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "publish" and node.args:
                published.add(ast.dump(node.args[0]))
            if node.func.attr == "check_quantity":
                keys = {item.arg for item in node.keywords}
                if (node.args or "observable" in keys) and {"expected", "reference"} <= keys:
                    checked.add(ast.dump(node.func.value))
        destroy = isinstance(node.func, ast.Attribute) and node.func.attr == "destroy"
        if distribution and (destroy or name.startswith("agentfem.benchmarks.") or
                             name == "agentfem.operators.assemble_vector"):
            operation = "destroy" if destroy else name
            errors.append(f"{case}:{node.lineno}: project must not delegate the deck or manage {operation}")
        if name in {"__import__", "importlib.import_module"}:
            target = node.args[0] if node.args else None
            if isinstance(target, ast.Constant) and _private(str(target.value)):
                errors.append(f"{case}:{node.lineno}: private import {target.value}")
            else:
                hints.append(f"{case}:{node.lineno}: dynamic import")
        if name.startswith("agentfem.") and not _private(name):
            public.add(name)
            if name.startswith("agentfem.benchmarks.") or case.lower() in name.split(".")[-1].lower():
                hints.append(f"{case}:{node.lineno}: case coupling {name}")
        elif isinstance(node.func, ast.Attribute) and _name(node.func, {}).partition(".")[0] not in aliases:
            methods.add(node.func.attr)
        if (name.startswith(("scipy.optimize.", "agentfem.operators.assemble_"))
                or name.endswith(".state.restore")
                or re.fullmatch(r"(numpy|scipy)(\.sparse)?\.linalg\.(s?solve|inv|pinv|lstsq|eig\w*)", name)):
            hints.append(f"{case}:{node.lineno}: numerical operation {name}")
        if name.endswith(".VerificationClaim.compare"):
            args = {a.arg: a.value for a in node.keywords}
            actual, expected = args.get("actual"), args.get("expected")
            if actual and (isinstance(actual, ast.Constant)
                           or expected and ast.dump(actual) == ast.dump(expected)):
                hints.append(f"{case}:{node.lineno}: literal or self-referenced observation")
    if not public:
        hints.append(f"{case}: no direct public AgentFEM call identified")
    if distribution:
        for requirement in ("agentfem.project.current_run", "agentfem.verification.VerificationClaim.compare"):
            if requirement.endswith(".VerificationClaim.compare") and checked & published:
                continue
            if requirement not in public:
                errors.append(f"{case}: missing {requirement}")
        if "publish" not in methods:
            errors.append(f"{case}: missing explicit result publication")
    statements = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
                  and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    evidence = {"imports": sorted(imports), "public_calls": sorted(public),
                "receiver_methods": sorted(methods)}
    return evidence, ([ast.dump(n) for n in statements], [n.lineno for n in statements])


def _repetition(blocks):
    """Longest exact top-level AST overlap per pair, ignoring imports and docstrings."""
    for left, right in combinations(blocks, 2):
        a, lines_a = blocks[left]
        b, lines_b = blocks[right]
        i, j, size = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
        if size >= 5:
            yield {"statements": size, "locations": [f"{left}:{lines_a[i]}", f"{right}:{lines_b[j]}"]}


def _package(path, files):
    with zipfile.ZipFile(path) as archive:
        expected = [f"{path.stem}/{name}" for name in (*_PROJECT.values(), "README.md")]
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("missing, duplicate or unexpected ZIP member")
        if not archive.read(f"{path.stem}/README.md").strip():
            raise ValueError("empty README.md")
        for name, content in files.items():
            if not content.strip() or archive.read(f"{path.stem}/{name}") != content:
                raise ValueError(f"empty or different ZIP member {name}")


def _project(root, case, card, errors, hints, blocks, distribution):
    directory = root / "assets" / case
    archive = root / "downloads" / f"AgentFEM-{case}.zip"
    row = {"batch": card.get("batch"), "deck": card.get("deck")}
    if not card:
        errors.append(f"{case}: absent from catalog")
    elif (not isinstance(row["batch"], (int, str)) or not row["batch"]
          or not isinstance(row["deck"], str) or not row["deck"]):
        errors.append(f"{case}: missing batch or deck")
        row = {"batch": None, "deck": None}
    if not directory.is_dir() or directory.is_symlink():
        errors.append(f"{case}: missing or linked asset directory")
        return dict(row, source="missing")
    files = {}
    code = archive.exists() or archive.is_symlink() or any(
        card.get(k) or card.get(k + "_sha256") or (directory / v).exists()
        or (directory / v).is_symlink() for k, v in _PROJECT.items()
    )
    for key in ("poster", "animation", *(_PROJECT if code else ())):
        relative = card.get(key)
        name = _PROJECT.get(key) or (Path(relative).name if isinstance(relative, str) else "")
        path = directory / name
        if not name or relative != f"assets/{case}/{name}":
            errors.append(f"{case}: unexpected {key} path")
        if not path.is_file() or path.is_symlink():
            errors.append(f"{case}: missing or linked {key}")
            continue
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        field = {"poster": "png", "animation": "gif"}.get(key, key) + "_sha256"
        if digest != card.get(field):
            errors.append(f"{case}: {field} mismatch")
        if key in _PROJECT:
            files[name] = data
            row[field] = digest
    if not code:
        return dict(row, source="media_only")
    if archive.is_symlink() or not archive.is_file():
        errors.append(f"{case}: missing or linked ZIP")
    else:
        try:
            _package(archive, files)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            errors.append(f"{case}: invalid ZIP: {exc}")
    if "agentfem.toml" in files:
        try:
            if tomllib.loads(files["agentfem.toml"].decode())["project"]["entrypoint"] != "case.py":
                raise ValueError
        except (TypeError, KeyError, ValueError):
            errors.append(f"{case}: invalid project entrypoint")
    if "case.py" not in files:
        return dict(row, source="missing")
    try:
        evidence, blocks[case] = _inspect(files["case.py"], case, errors, hints, distribution=distribution)
    except (SyntaxError, ValueError) as exc:
        errors.append(f"{case}: invalid Python: {exc}")
        return dict(row, source="invalid")
    return dict(row, source="parsed", **evidence)


def audit(root, *, distribution=False):
    errors, hints = [], []
    cards, cases, blocks = {}, {}, {}
    catalog = root.parent / "tools" / "benchmarks.json"
    try:
        records = json.loads(catalog.read_bytes())
    except (OSError, ValueError) as exc:
        errors.append(f"unreadable catalog: {exc}")
        records = []
    if not isinstance(records, list) or not records:
        errors.append("expected a nonempty tools/benchmarks.json array")
        records = []
    for index, card in enumerate(records):
        key = card.get("id") if isinstance(card, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r"[\w-]+", key) or key in cards:
            errors.append(f"catalog[{index}]: invalid or duplicate id {key!r}")
        else:
            cards[key] = card
    assets = {p.name for p in (root / "assets").glob("*") if p.is_dir() or p.is_symlink()}
    archives = set()
    for path in sorted((root / "downloads").glob("*.zip")):
        match = re.fullmatch(r"AgentFEM-([\w-]+)\.zip", path.name)
        if match:
            archives.add(match[1])
        else:
            errors.append(f"unexpected ZIP: {path.name}")
    for case in sorted(cards.keys() | assets | archives):
        try:
            row = _project(root, case, cards.get(case, {}), errors, hints, blocks, distribution)
        except (OSError, ValueError) as exc:
            errors.append(f"{case}: {exc}")
            row = {"source": "invalid", "batch": cards.get(case, {}).get("batch")}
        cases[case] = row
    return _report(cases, blocks, errors, hints, records=len(records), assets=len(assets),
                   zips=len(archives))


def audit_projects(roots):
    """Inventory explicit project roots or their immediate children, never old outputs."""
    cases, blocks, errors, hints = {}, {}, [], []
    for root in roots:
        files = [root / "case.py"] if (root / "case.py").exists() else sorted(root.glob("*/case.py"))
        if not files:
            errors.append(f"{root}: no project sources")
        for path in files:
            key = path.parent.name
            if key in cases:
                errors.append(f"multiple projects named {key}; select one version")
                continue
            try:
                data = path.read_bytes()
                evidence, blocks[key] = _inspect(data, key, errors, hints)
                cases[key] = dict(source="parsed", code_sha256=sha256(data).hexdigest(), **evidence)
            except (OSError, ValueError, SyntaxError) as exc:
                errors.append(f"{key}: {exc}")
                cases[key] = {"source": "invalid"}
    return _report(cases, blocks, errors, hints)


def _report(cases, blocks, errors, hints, **counts):
    uses = defaultdict(list)
    for case, row in cases.items():
        for call in row.get("public_calls", []):
            uses[call].append(case)
    return {
        "scope": "static_project_inventory_only",
        "counts": {**counts, "ids": len(cases), "public_calls": len(uses),
                   "sources": Counter(r["source"] for r in cases.values()),
                   "batches": Counter(str(r["batch"]) for r in cases.values() if "batch" in r)},
        "cases": cases,
        "review": {"signals": hints, "repeated_blocks": list(_repetition(blocks)),
                   "single_case_calls": {k: v[0] for k, v in uses.items() if len(v) == 1}},
        "errors": errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", type=Path, nargs="?")
    parser.add_argument("--projects", type=Path, nargs="+", help="Audit source projects without site assets")
    parser.add_argument("--distribution", action="store_true", help="Require editable verified downloads")
    args = parser.parse_args(argv)
    if bool(args.benchmarks) == bool(args.projects) or (args.projects and args.distribution):
        parser.error("choose a site [--distribution] or --projects ROOT ...")
    try:
        report = (audit_projects(args.projects) if args.projects else
                  audit(args.benchmarks.resolve(), distribution=args.distribution))
    except (OSError, ValueError) as exc:
        report = {"errors": [str(exc)]}
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
