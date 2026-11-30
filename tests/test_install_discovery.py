# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Discovery remains useful in an incomplete environment without faking readiness."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from agentfem import cli


@pytest.mark.parametrize('topic,code', [('materials',2),('meshes',2),('procedures',0),('full',2),('norton',2)])
def test_missing_backend_keeps_cli_output_structured(tmp_path, topic, code):
    # A fresh process exercises real import boundaries, not a cached healthy module.
    source = '''
import importlib.abc, sys
class Missing(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'dolfinx','ufl'}:
   raise ModuleNotFoundError('injected missing backend: '+fullname, name=fullname)
sys.meta_path.insert(0,Missing())
from agentfem.cli import main
raise SystemExit(main(['capabilities']+([] if sys.argv[1]=='full' else [sys.argv[1]])+['--json']))
'''
    probe = subprocess.run([sys.executable,'-c',source,topic],cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH':str(Path(cli.__file__).resolve().parents[1]),
             'AGENTFEM_TELEMETRY':'off'}, capture_output=True,text=True,timeout=30)
    assert probe.returncode == code, probe.stderr
    record = json.loads(probe.stdout)
    assert record['schema'] == 'agentfem.capabilities'
    if code:
        assert record['unavailable_sections']
        assert all(item['status']=='not_checked' for item in record['unavailable_sections'].values())
    else:
        assert record['step_providers']  # Metadata that needs no backend remains available.
        assert not record.get('unavailable_sections')
    assert 'Traceback' not in probe.stderr
    assert not list(tmp_path.iterdir())


def test_internal_import_errors_are_not_relabelled_as_missing_physics():
    from agentfem._capability_discovery import _numerical_sections
    def broken():
        raise ModuleNotFoundError('internal defect',name='agentfem._typo')
    record = {}
    with pytest.raises(ModuleNotFoundError,match='internal defect'):
        _numerical_sections(record,('constitutive',),broken)
    assert not record


@pytest.mark.parametrize("kind", ["ImportError", "OSError", "RuntimeError"])
@pytest.mark.parametrize("topic", ["materials", "meshes", "norton", "full"])
def test_loader_and_abi_failures_keep_scoped_discovery_available(tmp_path, kind, topic):
    injected = tmp_path / "broken-runtime"; injected.mkdir()
    # The fault originates in a real imported dependency module, not in AgentFEM.
    (injected / "ufl.py").write_text(f"raise {kind}('injected numerical loader failure')\n")
    package = str(Path(cli.__file__).resolve().parents[1])
    code = "from agentfem.cli import main; raise SystemExit(main())"
    args = ["capabilities", *([] if topic == "full" else [topic]), "--json"]
    probe = subprocess.run([sys.executable, "-c", code, *args], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(injected), package)),
             "AGENTFEM_TELEMETRY": "off"}, capture_output=True, text=True, timeout=30)
    assert probe.returncode == 2, probe.stderr
    record = json.loads(probe.stdout)
    assert record["schema"] == "agentfem.capabilities"
    assert record["unavailable_sections"]
    assert all(item["reason"]["dependency"] == "ufl"
               for item in record["unavailable_sections"].values())
    assert "Traceback" not in probe.stderr


@pytest.mark.parametrize("topic", ["norton", "materials", "full"])
def test_human_discovery_does_not_confuse_unchecked_models_with_unknown_models(tmp_path, topic):
    injected = tmp_path / "broken-runtime"; injected.mkdir()
    (injected / "ufl.py").write_text("raise ImportError('injected numerical loader failure')\n")
    code = "from agentfem.cli import main; raise SystemExit(main())"
    probe = subprocess.run([sys.executable, "-c", code, "capabilities",
                            *([] if topic == "full" else [topic])], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(injected), str(Path(cli.__file__).resolve().parents[1]))),
             "AGENTFEM_TELEMETRY": "off"}, capture_output=True, text=True, timeout=30)
    assert probe.returncode == 2, probe.stderr
    assert "not checked" in probe.stdout.lower()
    assert "Unknown capability" not in probe.stdout
    assert "0 declared capabilities" not in probe.stdout


@pytest.mark.parametrize("error", [OSError("local permission error"),
    ImportError("internal import error"), RuntimeError("internal defect"),
    ModuleNotFoundError("wrong submodule", name="ufl._agentfem_typo")])
def test_unrelated_errors_propagate_even_when_another_runtime_dependency_is_missing(error):
    from agentfem._capability_discovery import _numerical_sections
    record = {"runtime": {"required": {"numpy": {"available": False}}}}
    def broken():
        raise error
    with pytest.raises(type(error), match=str(error)):
        _numerical_sections(record, ("constitutive",), broken)
    assert "unavailable_sections" not in record
