# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Windows pilot: verify refusal before extension load or JIT."""

import json

import dolfinx
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import platforms
from agentfem.backends import _compiled_forms as forms
from agentfem.backends.fenicsx import FEniCSxBackend


def test_reject_wrong_pack_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="AFM-FORM-PACK"):
        forms.probe()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runtime": {}}))
    with pytest.raises(RuntimeError, match="AFM-FORM-ABI"):
        forms.probe()
    entry = {"module": "libffcx_forms_123", "sha256": "0" * 64}
    pack = {"runtime": forms.identity(), "forms": {key: entry for key in "abc"}}
    manifest.write_text(json.dumps(pack))
    with pytest.raises(RuntimeError, match="AFM-FORM-INTEGRITY"):
        forms.probe()
    with pytest.raises(ValueError, match="AFM-FORM-UNSUPPORTED"):
        forms._load("not-in-pack")


def test_region_is_runtime_data_but_two_regions_do_not_collapse():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, cell_type=mesh.CellType.quadrilateral)
    v = ufl.TestFunction(fem.functionspace(domain, ("Lagrange", 1)))
    assert forms.signature(v * ufl.ds(2))[0].signature() == forms.signature(v * ufl.ds(9))[0].signature()
    with pytest.raises(ValueError, match="AFM-FORM-UNSUPPORTED"):
        forms.signature(v * ufl.ds(2) + v * ufl.ds(3))


def test_readiness_separates_jit_from_pack(monkeypatch, tmp_path):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    assert not platforms.runtime_report().solver_ready
    assert not FEniCSxBackend().descriptor.supports("petsc_linear_solve")
    monkeypatch.setattr(forms, "probe", lambda: None)
    monkeypatch.setattr(platforms, "_compiler_runtime", lambda: {"jit_ready": False})
    report = platforms.runtime_report()
    assert report.solver_ready
    assert FEniCSxBackend().descriptor.supports(report.required["precompiled_forms"]["scope"])
    assert not platforms.runtime_report(initialize_numerics=False).solver_ready
