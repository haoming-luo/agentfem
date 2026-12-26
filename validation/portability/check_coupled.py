# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the same installed case on each target and compare the complete series."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def run():
    import agentfem
    import dolfinx
    from coupled_fields import model

    case = Path(__file__).with_name("coupled_fields.py")
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    native = sys.platform == "win32"
    assert native != dolfinx.has_petsc
    if native:
        from agentfem.backends import _compiled_forms as pack
        import ffcx.codegeneration.jit as jit

        def reject(*args, **kwargs):
            raise AssertionError("Consumer attempted runtime compilation")

        jit.compile_forms = jit.compile_expressions = dolfinx.jit.ffcx_jit = reject
        print("Installed pack", pack.probe())
        # Deliberately request a new signature. Never advance an unsupported step.
        step, _, _ = model(2, 7, 1)
        try:
            step.solve_result()
        except pack.UnsupportedForm as exc:
            assert "key=" in str(exc) and not step.completed_steps
            assert not np.any(step.current.x.array) and not np.any(step.previous.x.array)
            print(exc)
        else:
            raise AssertionError("Expected missing form diagnostic")
    runpy.run_path(str(case), run_name="__main__")
    Path("target.json").write_text(json.dumps({
        "platform": sys.platform, "petsc": dolfinx.has_petsc, "dolfinx": dolfinx.__version__,
        "version": agentfem.__version__, "case": hashlib.sha256(case.read_text(encoding="utf-8").encode()).hexdigest(),
    }))


def compare(root):
    targets = {}
    for directory in root.iterdir():
        info = json.loads((directory / "target.json").read_text())
        data = json.loads((directory / "measurements.json").read_text())
        history = np.load(directory / "history.npy", allow_pickle=False)
        assert history.shape == (5, 3, 1089) and np.isfinite(history).all()
        assert set(data) == {"1", "2", "control"}
        assert info["platform"] not in targets
        targets[info["platform"]] = (info, data, history)
    assert set(targets) == {"darwin", "linux", "win32"}
    ref, values, fields = targets["darwin"]
    for info, data, history in targets.values():
        assert all(info[key] == ref[key] for key in ("version", "case", "dolfinx"))
        for key in values:
            np.testing.assert_allclose(data[key], values[key], rtol=0, atol=1e-9, equal_nan=False)
        np.testing.assert_allclose(history, fields, rtol=0, atol=1e-9)
        print(info, "max field difference", np.max(np.abs(history-fields)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        compare(Path(sys.argv[1]))
