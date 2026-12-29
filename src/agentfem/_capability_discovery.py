# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Build only requested discovery sections from their existing owners."""

from . import __version__, public_api
from ._api_contract import CAPABILITIES_SCHEMA_VERSION, CLI_COMMANDS, model_methods, model_method_contract
from .presentation import capability_sections

_RUNTIME_MODULES = {"dolfinx", "ufl", "basix", "ffcx", "numpy", "mpi4py", "petsc4py", "h5py", "scipy"}


def _runtime_error_source(error):
    # A missing root package is unambiguous. A missing internal submodule,
    # bad AgentFEM import or unrelated local OSError must remain a real error.
    if isinstance(error, ModuleNotFoundError) and error.name in _RUNTIME_MODULES:
        return error.name
    trace = error.__traceback__
    while trace is not None:
        module = str(trace.tb_frame.f_globals.get("__name__", "")).split(".")[0]
        if module in _RUNTIME_MODULES:
            return module
        trace = trace.tb_next
    return None


def _numerical_sections(record, names, collect):
    """Retain discovery when imports fail inside a numerical dependency.

    Missing libraries, broken MPI loaders and unavailable runtime modules are
    not unsupported physics. Errors outside that boundary still propagate.
    """
    try:
        record.update(collect())
        return
    except (ImportError, OSError, RuntimeError) as exc:
        dependency = _runtime_error_source(exc)
        if dependency is None:
            raise
        error = {"dependency": dependency, "message": str(exc)}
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
        from ._api_contract import MACHINE_COMMANDS
        from ._architecture_contract import ownership_contract

        record.update({
            "commands": CLI_COMMANDS,
            "remote_commands": {name.removeprefix("remote_"): cmd
                                for name, cmd in MACHINE_COMMANDS.items() if name.startswith("remote_")},
            "templates": templates(),
            "public_api": {level: public_api(level) for level in ("core", "advanced", "expert")},
            "model_api": {level: model_methods(level) for level in ("core", "advanced", "compatibility")},
            "model_api_contract": model_method_contract(),
            "ownership_contract": ownership_contract(),
        })
    if "runtime" in sections:
        from . import platforms

        record["runtime"] = platforms.runtime_report(load_kernels=False).summary()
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
