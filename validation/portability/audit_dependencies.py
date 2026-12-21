# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Locate direct PETSc and code-generation boundaries, not runtime support.

Run with ordinary Python from any directory. No solver imports are needed.
"""
import ast
from collections import Counter
import json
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


if __name__ == "__main__":
    print(json.dumps(inventory(Path(__file__).resolve().parents[2] / "src" / "agentfem"), indent=2))
