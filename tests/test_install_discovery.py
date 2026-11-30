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
