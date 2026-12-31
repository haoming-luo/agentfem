"""Installed callable introspection, not guessed or separately maintained APIs."""

import inspect
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agentfem import cli, fields, models
from agentfem._api_discovery import callable_record


@pytest.mark.parametrize("name, function", [
    ("fields.displacement", fields.displacement),
    ("agentfem.fields.temperature", fields.temperature),
    ("models.create", models.create),
])
def test_function_parameters_match_installed_signature(name, function):
    record = callable_record(name)
    assert [item["name"] for item in record["parameters"]] == list(inspect.signature(function).parameters)
    assert record["case_executed"] is False
    assert record["requires_model_instance"] is False
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("name", ["integral", "l2_norm"])
def test_unloaded_result_function_with_runtime_defaults(name, monkeypatch):
    from agentfem import results
    monkeypatch.delitem(vars(results), name, raising=False)
    assert callable_record(f"results.{name}")["parameters"][0]["name"] == "expression"


def test_input_node_map_can_be_found_before_and_after_loading_spaces():
    from agentfem import spaces
    from agentfem._api_source import source_callable

    cold, kind, _ = source_callable("spaces", "InputNodeMap")
    assert kind == "constructor"
    live = callable_record("spaces.InputNodeMap")
    assert list(cold.parameters) == list(inspect.signature(spaces.InputNodeMap).parameters)
    assert [p["name"] for p in live["parameters"]] == list(cold.parameters)
    assert not live["case_executed"]
    assert set(spaces.__all__) == {
        name for name, item in vars(spaces).items()
        if not name.startswith("_") and getattr(item, "__module__", None) == spaces.__name__
    }


def test_field_parameters_do_not_invent_a_name_keyword():
    record = callable_record("fields.displacement")
    parameters = {item["name"]: item for item in record["parameters"]}
    assert "name" not in parameters
    assert parameters["domain"]["required"] is True
    assert parameters["degree"]["default"] == 1
    assert parameters["degree"]["kind"] == "keyword_only"
    assert record["returns"] == "UnknownField"


def test_model_method_excludes_self_and_keeps_lifecycle_and_provider_boundary():
    record = callable_record("models.Model.step")
    assert record["requires_model_instance"] is True
    assert record["lifecycle"]["tier"] == "core"
    expected = list(inspect.signature(models.Model.step).parameters)
    assert [item["name"] for item in record["parameters"]] == [name for name in expected if name != "self"]
    assert record["provider_options"].startswith("models.step_capability")


def test_compatibility_method_remains_identified_as_compatibility():
    record = callable_record("models.Model.add_field")
    assert record["lifecycle"]["tier"] == "compatibility"
    assert record["lifecycle"]["replacement"] == "model.field(...)"


@pytest.mark.parametrize("name", [
    "os.system", "fields.__dict__", "models.Model.__init__", "models.Model.name",
    "fields.not_a_function", "fields.displacement()", "models.Model.step.extra",
])
def test_private_arbitrary_and_unknown_queries_rejected(name):
    with pytest.raises(ValueError):
        callable_record(name)


def test_loaded_backend_keeps_declared_lazy_exports_inspectable():
    pytest.importorskip("petsc4py")
    from agentfem import backends
    for name in ("AdditiveTangentMatrix", "create_additive_tangent_matrix",
                 "FEniCSxTangentAction", "fenicsx_tangent_action"):
        record = callable_record("backends." + name)
        assert [p["name"] for p in record["parameters"]] == list(
            inspect.signature(getattr(backends, name)).parameters)
    with pytest.raises(ValueError):
        callable_record("backends._additive")


def test_installed_high_order_and_crack_guidance_resolves_each_call():
    from importlib import import_module
    from agentfem._task_discovery import task_record

    for task in ("mixed-heat", "crack-integrals", "modal-band", "wet-modes"):
        for path in task_record("task:" + task)["matches"][0]["entrypoints"]:
            record = callable_record(path)
            assert record["callable"] == path and not record["case_executed"]
            module, name = path.rsplit(".", 1)
            params = inspect.signature(getattr(import_module(module), name)).parameters
            assert [p["name"] for p in record["parameters"]] == list(params)


def test_gpu_task_entrypoints_can_be_inspected_without_a_gpu():
    from agentfem._task_discovery import task_record
    for path in task_record("GPU")["matches"][0]["entrypoints"]:
        record = callable_record(path)
        assert record["callable"] == path and not record["case_executed"]


def test_nested_task_entrypoints_are_inspectable_but_imports_are_not():
    from agentfem._task_discovery import task_record
    from agentfem.backends import precompiled

    for path in task_record("missing-forms")["matches"][0]["entrypoints"]:
        name = path.split(".")[-1]
        assert name in precompiled.__all__
        record = callable_record(path)
        assert record["callable"] == path and not record["case_executed"]
        assert [p["name"] for p in record["parameters"]] == list(
            inspect.signature(getattr(precompiled, name)).parameters)
    with pytest.raises(ValueError, match="declared task"):
        callable_record("backends.precompiled.atomic_write_text")


def test_cli_api_query_and_mutually_exclusive_topic(capsys):
    assert cli._dispatch(["capabilities", "--api", "fields.displacement", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["schema"] == "agentfem.api-callable"
    assert record["callable"] == "agentfem.fields.displacement"
    assert cli.main(["capabilities", "materials", "--api", "fields.displacement", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["stage"] == "argument_parsing"


def test_introspection_does_not_call_function_evaluate_annotations_or_repr_defaults(monkeypatch):
    class RuntimeDefault:
        def __repr__(self):
            pytest.fail("Do not evaluate runtime defaults while describing an API")

    def sample(domain, *, value=RuntimeDefault()):
        pytest.fail("API discovery must not execute the function")

    sample.__module__ = "agentfem.fields"
    sample.__annotations__ = {"domain": "must_not_be_evaluated()"}
    monkeypatch.setattr(fields, "displacement", sample)
    record = callable_record("fields.displacement")
    assert record["parameters"][0]["annotation"] == "must_not_be_evaluated()"
    assert record["parameters"][1]["default"]["kind"] == "runtime_default"
    assert callable_record("fields.displacement") == record


def test_core_call_paths_and_declared_model_methods_have_json_safe_descriptions():
    from agentfem import public_api

    names = [f"models.Model.{name}" for name in models.model_api("all")]
    for module_name in public_api("core"):
        module = importlib.import_module(f"agentfem.{module_name}")
        names.extend(
            f"{module_name}.{name}" for name, function in inspect.getmembers(module, inspect.isfunction)
            if not name.startswith("_") and function.__module__.startswith("agentfem.")
        )
        names.extend(
            f"{module_name}.{name}" for name in getattr(module, "__all__", ())
            if inspect.isclass(function := getattr(module, name, None))
            and function.__module__.startswith("agentfem.")
            and not issubclass(function, BaseException)
        )
    assert names
    for name in names:
        record = callable_record(name)
        assert record["callable"] == f"agentfem.{name}"
        json.dumps(record, allow_nan=False)


def test_source_supported_core_signatures_match_live_runtime_parameters():
    from agentfem import public_api
    from agentfem._api_source import source_callable
    from agentfem._api_discovery import _default
    checked = 0
    for module_name in public_api('core'):
        module = importlib.import_module(f'agentfem.{module_name}')
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith('_') or not function.__module__.startswith('agentfem.'):
                continue
            source = source_callable(module_name, name)
            if source is None:
                continue
            expected = inspect.signature(function)
            actual = source[0]
            assert list(actual.parameters) == list(expected.parameters), (module_name, name)
            for key, parameter in expected.parameters.items():
                declared = actual.parameters[key]
                assert declared.kind == parameter.kind, (module_name, name, key)
                if parameter.default is inspect.Parameter.empty:
                    assert declared.default is inspect.Parameter.empty
                else:
                    assert _default(declared.default) == _default(parameter.default), (module_name, name, key)
            checked += 1
    assert checked > 20


def test_exported_material_constructor_reports_inputs_without_constructing(monkeypatch):
    from agentfem import constitutive

    # The real constructor compiles source. Signature inspection must not.
    expected = inspect.signature(constitutive.StrainHistoryRuntime)
    record = callable_record("constitutive.StrainHistoryRuntime")
    assert record["callable_kind"] == "constructor"
    assert record["returns"] == "agentfem.constitutive.StrainHistoryRuntime"
    assert [item["name"] for item in record["parameters"]] == list(expected.parameters)
    assert record["requires_model_instance"] is False
    assert record["case_executed"] is False
    parameters = {item["name"]: item for item in record["parameters"]}
    assert parameters["manifest"]["required"] is True
    assert parameters["trusted"]["default"] is False

    class Sample:
        def __init__(self, source, *, trusted=False):
            pytest.fail("Discovery must not construct or compile a material")

    Sample.__module__ = "agentfem.constitutive"
    monkeypatch.setattr(constitutive, "StrainHistoryRuntime", Sample)
    assert callable_record("constitutive.StrainHistoryRuntime")["parameters"][0]["name"] == "source"
    monkeypatch.setattr(constitutive, "UndeclaredClass", Sample, raising=False)
    with pytest.raises(ValueError, match="exported class"):
        callable_record("constitutive.UndeclaredClass")


def test_uninspectable_signature_reports_the_requested_public_name(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ValueError("missing implementation metadata")

    monkeypatch.setattr(inspect, "signature", unavailable)
    with pytest.raises(ValueError, match="fields.displacement.*inspectable signature"):
        callable_record("fields.displacement")


@pytest.mark.parametrize("arguments,schema,code", [
    (["workflow"], "agentfem.capabilities", 0),
    (["--api", "fields.displacement"], "agentfem.api-callable", 0),
    (["--api", "backends.precompiled.install"], "agentfem.api-callable", 0),
    (["--api", "backends.precompiled.atomic_write_text"], "agentfem.cli-error", 2),
    (["--api", "constitutive.StrainHistoryRuntime"], "agentfem.api-callable", 0),
    (["--api", "fields.not_an_api"], "agentfem.cli-error", 2),
])
def test_actual_cli_discovery_never_executes_the_adjacent_case(tmp_path, arguments, schema, code):
    (tmp_path / "agentfem.toml").write_text("[project]\nname='do-not-run'\nentrypoint='case.py'\n")
    (tmp_path / "case.py").write_text(
        "from pathlib import Path\nPath('case-executed').touch()\n"
        "raise RuntimeError('Discovery executed a case')\n"
    )
    original = {path.name for path in tmp_path.iterdir()}
    completed = subprocess.run(
        [sys.executable, "-m", "agentfem._cli_entry", "capabilities", *arguments, "--json"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1]),
             "AGENTFEM_STATE_HOME": str(tmp_path / "state"), "AGENTFEM_TELEMETRY": "off"},
    )
    assert completed.returncode == code, completed.stdout + completed.stderr
    record = json.loads(completed.stdout)
    assert record["schema"] == schema
    if code == 0 and "--api" in arguments:
        assert record["case_executed"] is False
    assert {path.name for path in tmp_path.iterdir()} == original
