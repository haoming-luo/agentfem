# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the same installed case on each target and compare the complete series."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np


def check_guidance():
    """Follow the installed task card through each API query before importing FEM."""
    def query(flag, value):
        check = subprocess.run(
            [sys.executable, "-I", "-m", "agentfem._cli_entry", "capabilities", flag, value, "--json"],
            stdout=subprocess.PIPE, timeout=30)
        assert check.returncode == 0, check.stdout
        record = json.loads(check.stdout)
        assert record["case_executed"] is False
        return record

    task = query("--task", "缺失算子")["matches"][0]
    assert task["id"] == "missing-forms"
    for name in task["entrypoints"]:
        api = query("--api", name)
        assert api["callable"] == name and api["inspection"] == "installed_source"
    print("Installed preflight APIs:", task["entrypoints"])
    gpu = query("--task", "GPU")["matches"][0]
    assert gpu["id"] == "gpu-execution" and "doctor --gpu" in gpu["prerequisites"]
    for name in gpu["entrypoints"]:
        assert query("--api", name)["callable"] == name
    wave = query("--task", "newmark")["matches"][0]
    assert wave["id"] == "scalar-wave"
    name = "agentfem.problems.second_order_transient_run"
    api = query("--api", name)
    assert name in wave["entrypoints"] and api["callable"] == name
    assert "checkpoint_policy" in {item["name"] for item in api["parameters"]}
    restart = query("--task", "二阶瞬态怎么断点续算")["matches"]
    assert {item["id"] for item in restart} == {"scalar-wave", "restart"}
    for item in restart:
        advice = item["prerequisites"] + item["limitations"]
        assert "checkpoint_policy=policy" in advice and "identity=" in advice


def wave_history(path, *, cells=16, start=0):
    """Check the whole trajectory even near a zero crossing of velocity."""
    from agentfem import results
    from mixed_equations import square_order
    from second_order import T, profile, amplitudes

    times = results.inspect_visualization(path)["saved_times"]
    np.testing.assert_allclose(times, np.linspace(0., T, 101)[start:], atol=1.e-13, rtol=0)
    samples = []
    for i, t in enumerate(times):
        frame = results.read_visualization_frame(path, frame=i)
        xy = frame.points[:, :2]
        data = np.asarray([frame.point_data[key] for key in ("wave", "wave_t", "wave_tt")])
        exact = np.outer(amplitudes(t), profile(xy.T))
        # Use each field's peak modal amplitude, not its instantaneous value.
        rms = np.sqrt(np.mean((data - exact)**2, axis=1))
        assert np.all(rms < .005 * np.sqrt(1.09) * np.array([1., 2., 4.])), (t, rms)
        samples.append(data[:, square_order(xy, cells)])
    return np.asarray(samples)


def run():
    check_guidance()
    import agentfem
    import dolfinx
    from coupled_fields import model
    import mixed_equations
    import second_order

    case = Path(__file__).with_name("coupled_fields.py")
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    native = sys.platform == "win32"
    assert native != dolfinx.has_petsc
    if native:
        from agentfem.backends import _compiled_forms as pack
        import ffcx.codegeneration.jit as jit

        from build_coupled_check import integrals, precompiled, reject
        from verify_installed import guard

        guard("windows")
        jit.compile_forms = jit.compile_expressions = dolfinx.jit.ffcx_jit = reject
        assert not precompiled.plan(integrals())["missing"]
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
    nodal = []
    Path("mixed.json").write_text(json.dumps(mixed_equations.verify(nodal=nodal), allow_nan=False))
    np.save("mixed.npy", np.concatenate(nodal))
    wave = second_order.verify(output="wave.xdmf")
    Path("wave.json").write_text(json.dumps(wave, allow_nan=False))
    np.save("wave.npy", wave_history("wave.xdmf"))
    mixed = Path(mixed_equations.__file__)
    Path("target.json").write_text(json.dumps({
        "platform": sys.platform, "petsc": dolfinx.has_petsc, "dolfinx": dolfinx.__version__,
        "version": agentfem.__version__, "case": hashlib.sha256(case.read_text(encoding="utf-8").encode()).hexdigest(),
        "mixed": hashlib.sha256(mixed.read_text(encoding="utf-8").encode()).hexdigest(),
        "wave": hashlib.sha256(Path(second_order.__file__).read_text(encoding="utf-8").encode()).hexdigest(),
    }))


def compare(root):
    targets = {}
    for directory in root.iterdir():
        info = json.loads((directory / "target.json").read_text())
        data = json.loads((directory / "measurements.json").read_text())
        history = np.load(directory / "history.npy", allow_pickle=False)
        assert history.shape == (5, 3, 1089) and np.isfinite(history).all()
        assert set(data) == {"1", "2", "control"}
        extra = json.loads((directory / "mixed.json").read_text())
        assert set(extra) == {"coupled", "stokes", "fourth", "shift", "decoupled", "wrong_sign", "wrong_trace"}
        data.update(extra)
        nodes = np.load(directory / "mixed.npy", allow_pickle=False)
        assert nodes.shape == (4*65**2 + 4*33**2,) and np.isfinite(nodes).all()
        data["nodes"] = nodes
        wave = json.loads((directory / "wave.json").read_text())
        assert wave["mesh"]["trust"] == wave["time"]["trust"] == "verified"
        control = wave["wrong_damping"]
        assert control["converged"] and not control["accepted"]
        assert control["failed"] == ["final_a", "final_v", "initial_a"]
        rows = [*wave["mesh"]["samples"], *wave["time"]["samples"], control]
        assert len(rows) == 7
        data["wave_errors"] = [[row[k][f] for k in ("initial", "final") for f in "uva"] for row in rows]
        series = np.load(directory / "wave.npy", allow_pickle=False)
        assert series.shape == (101, 3, 289) and np.isfinite(series).all()
        data["wave_series"] = series
        restart = json.loads((directory / "restart.json").read_text())
        assert restart["case"] == info["wave"] and restart["restored_step"] == 37
        assert restart["max_abs"] <= 1e-12 and "time inputs" in restart["rejection"]
        data["restart_errors"] = [restart["errors"][f"{stage}_{field}"]
                                  for stage in ("restored", "final") for field in "uva"]
        resumed = np.load(directory / "resumed.npy", allow_pickle=False)
        assert resumed.shape == (64, 3, 1089) and np.isfinite(resumed).all()
        data["resumed"] = resumed
        assert info["platform"] not in targets
        targets[info["platform"]] = (info, data, history)
    assert set(targets) == {"darwin", "linux", "win32"}
    # Agreement within a tolerance is not transitive. In particular, checking
    # both targets against macOS alone can miss a Windows/Linux discrepancy.
    for left, right in combinations(sorted(targets), 2):
        ref, values, fields = targets[left]
        info, data, history = targets[right]
        assert all(info[key] == ref[key] for key in ("version", "case", "mixed", "wave", "dolfinx"))
        for key in values:
            np.testing.assert_allclose(data[key], values[key], rtol=0, atol=1e-9, equal_nan=False,
                                       err_msg=f"{left} vs {right}: {key}")
            print(left, right, key, np.max(np.abs(np.subtract(data[key], values[key]))))
        np.testing.assert_allclose(history, fields, rtol=0, atol=1e-9, err_msg=f"{left} vs {right}: history")
        print(left, right, "max field difference", np.max(np.abs(history-fields)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        compare(Path(sys.argv[1]))
