# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Locate direct PETSc and code-generation boundaries, not runtime support.

Run with ordinary Python from any directory. No solver imports are needed.
"""
import argparse
import ast
from collections import Counter
from io import StringIO
import json
import subprocess
import tokenize
from pathlib import Path


PACKAGES = ("petsc4py", "slepc4py", "dolfinx_mpc", "dolfinx.fem.petsc",
            "dolfinx.la.petsc", "dolfinx.nls.petsc")
COMPILES = {"dolfinx.fem.form", "dolfinx.fem.Expression", "dolfinx.fem.compile_form",
            "dolfinx.fem.forms.form", "dolfinx.fem.forms.compile_form",
            "dolfinx.fem.function.Expression", "dolfinx.jit.ffcx_jit",
            "ffcx.codegeneration.jit.compile_forms", "ffcx.codegeneration.jit.compile_expressions"}


def _imports(node):
    """Collect module bindings without leaking aliases between sibling functions."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            prefix = (child.module or "") + "." if isinstance(child, ast.ImportFrom) else ""
            for item in child.names:
                if item.asname or prefix:
                    yield item.asname or item.name, prefix + item.name
                else:
                    root = item.name.split(".")[0]
                    yield root, root
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        elif isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
            yield from _imports(child)


def _qualified(node, aliases):
    """Resolve simple names and attributes without evaluating Python expressions."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _qualified(node.value, aliases)
        if base:
            return f"{base}.{node.attr}"
    return None


def dependencies(tree, *, fingerprint=False):
    """Record site, scope and evidence. A guarded import is still a review site."""
    sites = []

    def visit(node, scope, aliases):
        def mark(kind, reason):
            sites.append({"line": node.lineno, "scope": scope, "kind": kind, "reason": reason})

        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = f"{scope}.{node.name}" if scope else node.name
            aliases = aliases.copy()
            if not isinstance(node, ast.ClassDef):
                for arg in ast.iter_child_nodes(node.args):
                    if isinstance(arg, ast.arg):
                        aliases.pop(arg.arg, None)
            aliases.update(_imports(node))
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            # A reference such as assemble = fem.form still performs a direct
            # compilation when called. Track this within its lexical scope.
            source = _qualified(node.value, aliases)
            if source and source.startswith(("dolfinx.", "ffcx.")):
                targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
                for target in targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = source
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                prefix = (node.module or "") + "." if isinstance(node, ast.ImportFrom) else ""
                name = prefix + item.name
                if any(name == p or name.startswith(p + ".") for p in PACKAGES):
                    mark("petsc_module" if not scope else "petsc_local", name)
        if isinstance(node, ast.Attribute) and node.attr == "petsc_vec":
            mark("petsc_vector", node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            name = _qualified(node.func, aliases)
            if name in COMPILES:
                mark("codegen", name)
                if fingerprint:
                    # Resolve the callee through aliases, retain arguments without line numbers.
                    sites[-1]["arguments"] = tuple(ast.dump(arg) for arg in (*node.args, *node.keywords))
        for child in ast.iter_child_nodes(node):
            visit(child, scope, aliases)

    visit(tree, "", dict(_imports(tree)))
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
        comments = {token.start[0] for token in tokenize.generate_tokens(StringIO(source).readline)
                    if token.type == tokenize.COMMENT and token.string.startswith("# jit-only:")
                    and token.string.removeprefix("# jit-only:").strip()}
        for hit in dependencies(ast.parse(source), fingerprint=True):
            if hit["kind"] == "codegen" and hit["line"] not in comments:
                yield (hit["scope"], hit["reason"], hit["arguments"]), hit["line"]

    existing = Counter(key for key, _ in sites(previous))
    for key, line in sites(current):
        if existing[key]:
            existing[key] -= 1
        else:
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
