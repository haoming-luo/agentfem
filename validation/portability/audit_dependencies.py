# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Locate direct PETSc and code-generation boundaries, not runtime support.

Run with ordinary Python from any directory. No solver imports are needed.
"""
import argparse
import ast
from collections import Counter
import json
import subprocess
from pathlib import Path


PACKAGES = ("petsc4py", "slepc4py", "dolfinx_mpc", "dolfinx.fem.petsc",
            "dolfinx.la.petsc", "dolfinx.nls.petsc")
COMPILES = {"dolfinx.fem.form", "dolfinx.fem.Expression", "dolfinx.fem.compile_form",
            "dolfinx.jit.ffcx_jit", "ffcx.codegeneration.jit.compile_forms"}


def dependencies(tree):
    """Record site, scope and evidence. A guarded import is still a review site."""
    aliases = {}
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                prefix = (node.module or "") + "." if isinstance(node, ast.ImportFrom) else ""
                name = prefix + item.name
                if name.startswith(("dolfinx", "ffcx")):
                    if item.asname or prefix:
                        aliases[item.asname or item.name] = name
                    else:
                        aliases[item.name.split(".")[0]] = item.name.split(".")[0]

    def visit(node, scope):
        def mark(kind, reason):
            sites.append({"line": node.lineno, "scope": scope, "kind": kind, "reason": reason})

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                prefix = (node.module or "") + "." if isinstance(node, ast.ImportFrom) else ""
                name = prefix + item.name
                if any(name == p or name.startswith(p + ".") for p in PACKAGES):
                    mark("petsc_module" if not scope else "petsc_local", name)
        if isinstance(node, ast.Attribute) and node.attr == "petsc_vec":
            mark("petsc_vector", node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            root, _, rest = ast.unparse(node.func).partition(".")
            name = aliases.get(root, root) + ("." + rest if rest else "")
            if name in COMPILES:
                mark("codegen", name)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "")
    return sites


def inventory(root):
    files = {}
    counts = Counter()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = dependencies(tree)
        kinds = {site["kind"] for site in hits}
        counts["scanned"] += 1
        counts.update(sorted(kinds))
        if any(k.startswith("petsc_") for k in kinds):
            counts["petsc_any"] += 1
        if hits:
            files[path.relative_to(root).as_posix()] = hits
    return {"module_counts": counts, "sites": files}


def new_codegen(previous, current):
    """Compare calls by enclosing function, ignoring moved lines and import aliases."""
    def sites(source):
        for hit in dependencies(ast.parse(source)):
            if hit["kind"] == "codegen":
                yield (hit["scope"], hit["reason"]), hit["line"]

    existing = Counter(key for key, _ in sites(previous))
    lines = current.splitlines()
    for key, line in sites(current):
        if existing[key]:
            existing[key] -= 1
            continue
        # A deliberate PETSc-only site must explain its scope locally.
        reason = lines[line-1].partition("# jit-only:")[2].strip()
        if not reason:
            yield line, key[1]


def check_changes(base):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True)

    failed = False
    changes = git("diff", "--no-renames", "--diff-filter=AM", "--name-status", base,
                  "HEAD", "--", "src/agentfem/**/*.py", "src/agentfem/*.py")
    for entry in changes.splitlines():
        status, path = entry.split("\t", 1)
        previous = "" if status == "A" else git("show", f"{base}:{path}")
        for line, name in new_codegen(previous, Path(path).read_text(encoding="utf-8")):
            print(f"::error file={path},line={line}::New direct {name} call. "
                  "Use a shared binding or explain the guarded path with # jit-only: reason.")
            failed = True
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Reject new direct JIT sites relative to this commit.")
    args = parser.parse_args()
    if args.base:
        raise SystemExit(int(check_changes(args.base)))
    print(json.dumps(inventory(Path(__file__).resolve().parents[2] / "src" / "agentfem"), indent=2))
