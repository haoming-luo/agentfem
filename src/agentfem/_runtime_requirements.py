# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate explicit requirements against a local runtime, without inferring case semantics."""
from importlib import import_module


def _probe(report, name):
    forms = report.required.get("precompiled_forms")
    if name.startswith("forms:") and name[6:]:
        if forms is None:
            return False, "This route does not use a precompiled form pack.", "Select a matching packaged runtime."
        if forms.get("available") is not True or forms.get("inspection") != "loaded":
            return None, "A complete form load has not been verified.", "Check the pack with agentfem doctor."
        group = name[6:]
        if group not in forms["scopes"]:
            return False, "Group absent from the installed pack.", "Check required.precompiled_forms.scopes."
        return True, "The named group loaded. Individual form signatures still require binding.", ""
    if name not in {"petsc", "mumps", "jit", "dolfinx_mpc"}:
        return None, "Unknown prerequisite.", "Use petsc, mumps, jit, dolfinx_mpc or forms:GROUP."
    if forms is not None and name == "mumps":
        from .backends._serial_direct import mumps_context, UnsupportedForm
        try:
            mumps_context()
        except UnsupportedForm as exc:
            return False, str(exc), "Install a serial runtime with python-mumps or use PETSc with MUMPS."
        return True, "Serial python-mumps is available. PETSc is not required.", ""
    if forms is not None and name != "dolfinx_mpc":
        return False, "The precompiled serial route does not use PETSc or JIT.", (
            "Select a runtime with the requested capability. Preserve the solver settings.")
    if name == "jit":
        if not report.toolchain.get("jit_ready"):
            return False, "No C compiler detected.", "Check the JIT environment with agentfem doctor."
        if not report.solver_ready:
            return None, "The numerical runtime is not ready.", "Check agentfem doctor."
        return True, "JIT dependencies and compiler detected. No form was compiled.", ""
    if name == "dolfinx_mpc":
        try:
            import_module("dolfinx_mpc")
        except ModuleNotFoundError as exc:
            if exc.name == "dolfinx_mpc":
                return False, "Optional dolfinx_mpc package is absent.", "Select a runtime with matching dolfinx_mpc."
            raise
        return True, "The optional dolfinx_mpc module imports. Constraint compatibility remains unchecked.", ""
    petsc = report.required.get("petsc4py", {}).get("available")
    if petsc is not True:
        return petsc, "PETSc import has not been confirmed.", "Check the PETSc installation with agentfem doctor."
    if name == "petsc":
        return True, "The runtime loaded PETSc.", ""
    if import_module("petsc4py.PETSc").Sys.hasExternalPackage("mumps"):
        return True, "The PETSc build reports MUMPS support.", ""
    return False, "PETSc was built without MUMPS.", "Select a PETSc build with MUMPS."


def check_requirements(report, names):
    """Unknown and unavailable both fail a requested check. Never switch solvers."""
    rows = []
    if isinstance(names, str):
        names = [names]
    for name in dict.fromkeys(names):
        try:
            present, reason, action = _probe(report, name)
        except (ImportError, OSError, AttributeError, RuntimeError) as exc:
            present, reason, action = None, f"{type(exc).__name__}: {exc}", "Check the active numerical environment."
        status = {True: "available", False: "unsupported", None: "unknown"}[present]
        rows.append({"name": name, "status": status, "reason": reason, "next_action": action,
                     "code": f"AFM-PREREQUISITE-{status.upper()}"})
    return rows
