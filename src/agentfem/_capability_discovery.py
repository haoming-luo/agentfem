# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Build only requested discovery sections from their existing owners."""

from . import __version__, public_api
from ._api_contract import CAPABILITIES_SCHEMA_VERSION, CLI_COMMANDS, model_methods, model_method_contract
from .presentation import capability_sections

_RUNTIME_MODULES = {"dolfinx", "ufl", "basix", "ffcx", "numpy", "mpi4py", "petsc4py", "h5py", "scipy"}


def _numerical_sections(record, names, collect):
    """Retain workflow discovery when the numerical runtime is incomplete.

    Missing runtime modules are not unsupported physics. Unrelated import or
    programming errors still propagate to the ordinary CLI error boundary.
    """
    required = record.get("runtime", {}).get("required", {})
    missing = {name: item for name, item in required.items() if not item.get("available", False)}
    try:
        record.update(collect())
        return
    except ModuleNotFoundError as exc:
        if not exc.name or exc.name.split('.')[0] not in _RUNTIME_MODULES:
            raise
        error = {"dependency": exc.name, "message": str(exc)}
    except (ImportError, OSError) as exc:
        if not missing:
            raise
        error = {"required": missing, "message": str(exc)}
    for name in names:
        record[name] = ()
        record.setdefault("unavailable_sections", {})[name] = {
            "code": "AFM-CAPABILITY-RUNTIME-UNAVAILABLE", "status": "not_checked",
            "reason": error, "hint": "Use INSTALL.md to prepare one compatible FEniCSx environment, then run doctor. Workflow/task discovery remains available; no packages were changed."}


def _materials():
    from . import benchmarks, constitutive
    return {"constitutive": tuple(item.as_dict() for item in constitutive.capabilities()),
            "constitutive_evidence": tuple(item.as_dict() for item in benchmarks.audit_capability_evidence())}


def _meshes():
    from . import mesh
    return {"mesh_cells": tuple(item.summary() for item in mesh.compatibility_matrix())}


def _procedures():
    from . import step_providers
    return {"step_providers": tuple(item.summary() for item in step_providers.step_providers())}


def build_capability_record(topic=None, *, templates):
    sections = set(capability_sections(topic))
    record = {
        "schema": "agentfem.capabilities",
        "schema_version": CAPABILITIES_SCHEMA_VERSION,
        "agentfem_version": __version__,
    }
    if "public_modules" in sections:
        record["public_modules"] = public_api()
    if "commands" in sections:
        from ._architecture_contract import ownership_contract

        record.update({
            "commands": CLI_COMMANDS,
            "templates": templates(),
            "public_api": {level: public_api(level) for level in ("core", "advanced", "expert")},
            "model_api": {level: model_methods(level) for level in ("core", "advanced", "compatibility")},
            "model_api_contract": model_method_contract(),
            "ownership_contract": ownership_contract(),
        })
    if "runtime" in sections:
        from . import platforms

        record["runtime"] = platforms.runtime_report().summary()
    if "constitutive" in sections:
        _numerical_sections(record, ("constitutive", "constitutive_evidence"), _materials)
    if "mesh_cells" in sections:
        _numerical_sections(record, ("mesh_cells",), _meshes)
    if "step_providers" in sections:
        _numerical_sections(record, ("step_providers",), _procedures)
    if "extensions" in sections:
        from . import extensions

        record["extensions"] = extensions.extension_status()
    return record
