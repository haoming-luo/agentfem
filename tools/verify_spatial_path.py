# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent spatial-contact control. This is NOT a pass of a MUMPS project.

Use the standard press model and time controls. Compare its prescribed PETSc
solver with a separately requested portable LU solve on the same model.
"""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

from verify_forming_entry import ROOT, SHELL_FIELDS, compare, snapshot
from shell_verification import same


def common_endpoints(files, phase):
    """Keep actual accepted times; coalesce only roundoff at shared stations."""
    if files == ["--frozen"]:
        # Both adaptive traces are inputs, never reference forces or states.
        path = ROOT / "docs/reference/windows_native_056/press_stations.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        case = ROOT / "examples/spatial_shell_press/case.py"
        assert record["case_sha256"] == sha256(case.read_bytes()).hexdigest()
        traces = [record[route][phase] for route in ("petsc", "serial")]
    else:
        assert len(files) == 2
        traces = []
        for path in files:
            with np.load(path) as data:
                traces.append(data[phase+"_path"][:, 0])
    endpoints = []
    start = 0. if phase == "peak" else 1.
    for trace in traces:
        times = np.asarray(trace) - start
        assert times.ndim == 1 and np.isfinite(times).all() and times[-1] == 1.
        assert times[0] > 0. and np.all(np.diff(times) > 0.)
        endpoints.extend(times)
    grid = []
    for t in sorted(endpoints):
        if not grid or t - grid[-1] > 1.e-13:
            grid.append(float(t))
    return grid


def replay(policy, endpoints):
    """Retain the standard secant predictor while prescribing common stations."""
    from dataclasses import asdict
    from agentfem import steps

    sizes = iter(np.diff([0., *endpoints]))

    class Replay(steps.AutomaticIncrementation):
        def after_convergence(self, size, iterations, **kwargs):
            return next(sizes, size)

        def after_failure(self, size):
            raise AssertionError("A cutback would change the prescribed comparison history.")

    args = asdict(policy)
    args["initial"] = next(sizes)
    return Replay(**args)


def compare_press(a, b):
    with np.load(a) as ref, np.load(b) as run:
        for phase in ("peak", "free"):
            x, y = (data[phase+"_path"] for data in (ref, run))
            assert x.shape == y.shape and x.shape[1] == 22
            np.testing.assert_array_equal(x[:, 0], y[:, 0])
            for i, tool in enumerate(("punch", "left", "right")):
                for name, start, end in (("force", 1, 4), ("moment", 4, 7), ("work", 7, 8)):
                    cols = slice(start + i * 7, end + i * 7)
                    error = np.max(np.abs(x[:, cols] - y[:, cols]))
                    assert error <= 1.e-10 + 1.e-8*np.max(np.abs(x[:, cols])), (tool, name, error)
                    print(phase, tool, name, error)
    required = ("path", *SHELL_FIELDS)
    compare(a, b, required=tuple(f"{phase}_{k}" for phase in ("peak", "free") for k in required))


def probe(mode, root, histories):
    from agentfem import amplitudes, solvers

    source = ROOT / "examples" / "spatial_shell_press" / "case.py"
    case = runpy.run_path(str(source))

    def setup(checkpoint=None):
        model, shell = case["build"]()
        if checkpoint:
            shell.load(checkpoint, path_identity="offset-press")
        if mode == "petsc":
            return shell, case["forming_step"](model, shell)
        options, policy = case["controls"](.025)
        # This separate control requests the platform default LU from the
        # outset. Never run or rewrite the project's MUMPS request here.
        direct = solvers.NonlinearSolverOptions(atol=options.atol, rtol=options.rtol,
                                                max_it=options.max_it)
        return shell, model.step(kind="nonlinear_static", target=shell,
                                 amplitude=amplitudes.constant(1.), duration=1.,
                                 incrementation=policy, solver_options=direct)

    def advance(shell, step):
        rows = []

        def observe(current, fraction):
            row = [current.accepted_time]
            for name in ("punch", "left", "right"):
                load = step.contact_resultant(name)
                row.extend((*load.force, *load.moment, step.contact_work(name)))
            rows.append(row)

        if histories:
            start = shell.accepted_time
            endpoints = common_endpoints(histories, "peak" if start == 0. else "free")
            step.incrementation = replay(step.incrementation, endpoints)
        step.solve(accepted=observe)
        if histories:
            np.testing.assert_allclose(np.asarray(rows)[:, 0], start + np.asarray(endpoints),
                                       atol=1.e-13, rtol=0.)
        return {"path": np.asarray(rows), **snapshot(shell)}

    shell, step = setup()
    peak = advance(shell, step)
    assert shell.accepted_time == 1.
    assert peak["path"][-1, 3] < 0. and np.all(peak["path"][-1, (10, 17)] > 0.)
    assert max(peak[f"layer_{i}_equivalent_plastic_strain"].max() for i in range(5)) > 0.
    print("peak", peak["path"].shape, peak["path"][-1], flush=True)
    checkpoint = root / "peak.json"
    shell.save(checkpoint, path_identity="offset-press")
    free = advance(shell, step)
    assert shell.accepted_time == 2.
    assert 0. < np.linalg.norm(free["U"]) < np.linalg.norm(peak["U"])
    for j in (1, 8, 15):
        np.testing.assert_allclose(free["path"][-1, j:j+6], 0., rtol=0., atol=1.e-10)
    print("released", free["path"].shape, free["path"][-1], flush=True)
    fresh, restarted = setup(checkpoint)
    same(free, advance(fresh, restarted))
    return {key+"_"+k: v for key, data in (("peak", peak), ("free", free))
            for k, v in data.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    mode = sys.argv[1]
    if mode == "compare":
        compare_press(*sys.argv[2:])
    else:
        assert mode in {"petsc", "emulate", "windows"} and (
            len(sys.argv) in {3, 5} or sys.argv[3:] == ["--frozen"])
        if mode != "petsc":
            from verify_installed import guard
            guard(mode)
        import agentfem
        assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        with TemporaryDirectory() as root:
            result = probe(mode, Path(root), sys.argv[3:])
        with Path(sys.argv[2]).open("xb") as stream:
            np.savez(stream, **result)
