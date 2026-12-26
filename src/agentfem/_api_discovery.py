# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Inspect installed public call signatures without evaluating a case."""

from importlib import import_module
import inspect
import math
import sys

from . import __version__, public_api
from ._api_contract import model_method_contract, model_methods


def _default(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return {"kind": "runtime_default", "python_type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _annotation(value):
    return value if isinstance(value, str) else inspect.formatannotation(value)


def callable_record(name: str) -> dict:
    """Describe a public function, exported constructor or Model method.

    Read an exact simple signature from installed source before importing FEM.
    Dynamic defaults/decorators and already-loaded modules use live inspection.
    No expression evaluation, arbitrary attribute chain, case execution or
    dependency installation is performed.
    """

    selected = str(name).removeprefix("agentfem.")
    parts = selected.split(".")
    if len(parts) not in (2, 3) or any(not part.isidentifier() or part.startswith("_") for part in parts):
        raise ValueError("Use a public MODULE.CALLABLE or models.Model.METHOD name.")
    module_name = parts[0]
    if module_name not in public_api():
        raise ValueError(f"{module_name!r} is not a public AgentFEM module.")
    is_method = len(parts) == 3 and parts[:2] == ["models", "Model"]
    if is_method and parts[2] not in model_methods("all"):
        raise ValueError("Expected a declared models.Model method.")
    if len(parts) == 3 and not is_method:
        # Only exact paths advertised by the installed task catalog. Never
        # import an arbitrary module or walk attributes from a CLI argument.
        from ._task_discovery import declares_entrypoint
        if not declares_entrypoint(f"agentfem.{selected}"):
            raise ValueError("Expected a declared task entrypoint.")
        module_name = ".".join(parts[:2])
    source = None
    if f"agentfem.{module_name}" not in sys.modules:
        from ._api_source import source_callable
        try:
            source = source_callable(module_name, 'Model' if is_method else parts[-1],
                method=parts[-1] if is_method else None)
        except LookupError as exc:
            raise ValueError(f"No public callable {selected!r} in this installed version.") from exc
    if source is not None:
        signature, kind, doc = source
        is_constructor = kind == 'constructor'
    else:
        try:
            module = import_module(f"agentfem.{module_name}")
        except ImportError as exc:
            raise RuntimeError(f"Cannot inspect installed module agentfem.{module_name}: {exc}") from exc
        owner = module.Model if is_method else module
        try:
            if (not is_method and parts[-1] in vars(module).get("_LAZY_EXPORTS", {})
                    and parts[-1] in vars(module).get("__all__", ())):
                function = getattr(module, parts[-1])
            else:
                function = inspect.getattr_static(owner, parts[-1])
        except AttributeError as exc:
            raise ValueError(f"No public callable {selected!r} in this installed version.") from exc
        is_constructor = (
            not is_method and inspect.isclass(function)
            and (parts[-1] in getattr(module, "__all__", ())
                 or parts[-1] in getattr(module, "_DOCUMENTED_REEXPORTS", {}))
        )
        if not (inspect.isfunction(function) or is_constructor) or not function.__module__.startswith("agentfem."):
            raise ValueError(f"{selected!r} is not an AgentFEM public function, exported class or Model method.")
        try:
            signature = inspect.signature(function, eval_str=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Installed callable {selected!r} does not expose an inspectable signature.") from exc
        doc = inspect.getdoc(function) or ''
    parameters = []
    for parameter in signature.parameters.values():
        if is_method and parameter.name == "self":
            continue
        item = {
            "name": parameter.name,
            "kind": parameter.kind.name.lower(),
            "required": parameter.default is inspect.Parameter.empty
                and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD),
        }
        if parameter.default is not inspect.Parameter.empty:
            item["default"] = _default(parameter.default)
        if parameter.annotation is not inspect.Parameter.empty:
            item["annotation"] = _annotation(parameter.annotation)
        parameters.append(item)
    record = {
        "schema": "agentfem.api-callable", "schema_version": "0.1.0",
        "agentfem_version": __version__, "callable": f"agentfem.{selected}",
        "callable_kind": "constructor" if is_constructor else ("model_method" if is_method else "function"),
        "requires_model_instance": is_method, "parameters": parameters,
        "summary": doc.split("\n\n")[0],
        "case_executed": False,
        "inspection": "installed_source" if source is not None else "live_runtime",
    }
    from ._physical_semantics import callable_semantics
    semantics = callable_semantics(selected)
    if semantics is not None:
        record["physical_semantics"] = semantics
    if is_constructor:
        record["returns"] = f"agentfem.{selected}"
    elif signature.return_annotation is not inspect.Signature.empty:
        record["returns"] = _annotation(signature.return_annotation)
    if is_method:
        record["lifecycle"] = next(item for item in model_method_contract() if item["name"] == parts[-1])
    if selected == "models.Model.step":
        record["provider_options"] = "models.step_capability(model, target=..., options=...)"
    return record


def format_callable(record):
    lines = [str(record["callable"]), str(record["summary"])]
    for item in record["parameters"]:
        requirement = "required" if item["required"] else "optional"
        default = ""
        if "default" in item:
            shown = "<runtime default>" if isinstance(item["default"], dict) else repr(item["default"])
            default = f", default={shown}"
        lines.append(f"  {item['name']}: {item['kind']}, {requirement}{default}")
    if "physical_semantics" in record:
        import json
        lines.append("Physical semantics: " + json.dumps(record["physical_semantics"], ensure_ascii=False))
    if "returns" in record:
        lines.append(f"Returns: {record['returns']}")
    if "provider_options" in record:
        lines.append(f"Provider options: {record['provider_options']}")
    return "\n".join(lines)
