# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the optional CUDA qualification path. No device required."""
import os
import shutil
import sys

import numpy as np
import pytest

from validation.portability import verify_explicit_gpu as replay


def test_replay_validates_frame_before_native_access():
    for key, bad in (("nodes", -1), ("mass", 0.), ("stress", np.inf)):
        data = replay.synthetic(37)
        data[key].flat[-1] = bad
        with pytest.raises(ValueError):
            replay.prepare(data)
    data = replay.synthetic(37)
    data["h"] = data["h"][:, ::2]
    with pytest.raises(ValueError, match="FP64"):
        replay.prepare(data)
    with pytest.raises(ValueError, match="Invalid result"):
        replay.compare({"work": np.array([np.nan])}, {"work": np.zeros(1)})


def test_replay_does_not_time_cpu_as_cuda(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["verify_explicit_gpu.py", "--device", "cuda"])
    with pytest.raises(SystemExit) as failure:
        replay.main()
    assert failure.value.code != 0


def test_fp64_replay_shared_nodes_and_polar_fallback(tmp_path):
    if not shutil.which(os.environ.get("CXX", "cl" if sys.platform == "win32" else "c++")):
        pytest.skip("Host C++ compiler unavailable")
    a = replay.prepare(replay.synthetic(259))
    report, result = replay.benchmark(tmp_path, a, 2, "cpu")
    assert 2 <= report["motion"]["spectral_rows"] < len(a["nodes"])
    assert "cuda_resident" not in report
    np.testing.assert_array_equal(result["rejected"][[96, 193]], 1.)
    from agentfem.constitutive._corotational import polar_strain_increment
    full = polar_strain_increment(a["old"], result["F"])
    keep = result["rejected"] == 0.
    for name, expected in (("strain", full.strain_increment), ("rotation", full.frame_new)):
        np.testing.assert_allclose(result[name][keep], expected[keep], rtol=0., atol=128*np.finfo(float).eps)
    result["strain"][96] = 1.
    with pytest.raises(ValueError, match="Rejected motion"):
        replay.check_motion(a, result)


@pytest.mark.parametrize("device", ("cpu", "torch-cpu"))
def test_explicit_impact_shared_kernels_and_independent_impulse(device):
    pytest.importorskip("dolfinx")
    if device == "torch-cpu":
        pytest.importorskip("torch")
    from validation.portability import verify_coupled_explicit as impact

    result = impact.qualify(7, 1, device)
    assert not result["nvidia_verified"]
    assert result["scalar_max_abs"]["impulse_balance"] < 2.e-12
    assert 0. < result["peak_damage"] <= 1.
    assert result["peak_pressure"] > 0 and result["peak_peeq"] > 0


def test_explicit_impact_rejects_missing_cuda_before_writing(monkeypatch, tmp_path):
    pytest.importorskip("dolfinx")
    from validation.portability import verify_coupled_explicit as impact

    out = tmp_path / "report.json"
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "argv", ["impact", "--device", "cuda", "--output", str(out)])
    with pytest.raises(RuntimeError, match="PyTorch"):
        impact.main()
    assert not out.exists()


def test_exported_impact_check_uses_only_reviewed_sources(tmp_path, monkeypatch):
    import ast
    from validation.portability import export_impact_notebook as exporter

    monkeypatch.chdir(tmp_path)
    (tmp_path / "case.py").write_text("private_input = True", encoding="utf-8")
    cell = exporter.notebook()["cells"][1]
    source = "".join(cell["source"])
    assignment = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.Assign) and node.targets[0].id == "sources")
    bundled = ast.literal_eval(assignment.value)
    assert set(bundled) == {*exporter.MODULES, "verify_coupled_explicit.py"}
    assert "private_input" not in source and str(tmp_path) not in source
    for name, text in bundled.items():
        assert not name.startswith("/") and ".." not in name.split("/")
        root = exporter.HERE if name == "verify_coupled_explicit.py" else exporter.PACKAGE
        assert text == (root / name).read_text(encoding="utf-8")
        compile(text, name, "exec")
