# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run untouched standard projects or a clearly bounded section probe, outside the checkout."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np

FULL = ("elliptic_plate", "geometric_elastic_column", "geometric_elastic_cantilever",
        "shell_edge_bending", "thermal_cylinder")
SECTIONS = ("spatial_shell_press", "numisheet93_draw_bend", "numisheet93_square_cup")
HERE = Path(__file__).resolve().parent


def stage(target):
    for name in FULL + SECTIONS:
        project = target / name
        project.mkdir(parents=True, exist_ok=False)
        source = HERE.parents[1] / "examples" / name
        for path in (source / "case.py", source / "agentfem.toml", *source.glob("*.csv")):
            shutil.copyfile(path, project / path.name)


def section_probe(destination):
    """Stop after the original model constructs its shell. No tool motion is claimed."""
    from agentfem import operators
    from agentfem.constitutive._surface_quadrature import SectionTrialRejected
    original = operators.plastic_shell

    class Complete(Exception):
        pass

    def observe(*args, **kwargs):
        shell = original(*args, **kwargs)
        section = shell.section
        assert len(section.layers) == 5
        data = {"sites": section.reference_field.owned_physical_points.reshape(-1, 3)}
        for step, stretch in enumerate((.012, .003)):
            # A controlled membrane extension + director gradient, followed by unloading.
            shell.state.sub(0).interpolate(
                lambda x: np.vstack((stretch*x[0], -.2*stretch*x[1], 0.*x[0])))
            shell.state.sub(1).interpolate(
                lambda x: np.vstack((0.*x[0], .01*stretch*x[0], 0.*x[0])))
            shell.state.x.scatter_forward()
            shell.refresh(time=step+1., dt=1.)
            section.commit()
            before = section.snapshot()
            for key, values in before.items():
                data[f"{step}_{key}"] = values.copy()
                assert np.isfinite(values).all()
            if step == 0:
                assert all(np.max(before[f"layer_{i}_equivalent_plastic_strain"]) > 0
                           for i in range(5))
                try:
                    with np.errstate(invalid="ignore"):
                        section.update(np.full_like(before["F"], np.nan), time=2., dt=1.)
                except SectionTrialRejected:
                    pass
                else:
                    raise AssertionError("Invalid section trial accepted")
                for k, v in before.items():
                    np.testing.assert_array_equal(section.snapshot()[k], v)
                    np.testing.assert_array_equal(section.transaction.trial[k].values, v)
        np.savez_compressed(destination, **data)
        raise Complete

    sys.argv = ["case.py"]
    with ExitStack() as stack:
        stack.enter_context(patch.object(operators, "plastic_shell", observe))
        try:
            from agentfem import _hill_surface
        except ImportError:
            _hill_surface = None
        accepted = 0
        if _hill_surface is not None:
            batch = _hill_surface.batch

            def counted(f, history, ep, sy, out, *args):
                nonlocal accepted
                result = batch(f, history, ep, sy, out, *args)
                accepted += int(np.count_nonzero(out[:, 52] > 0))
                return result

            stack.enter_context(patch.object(_hill_surface, "batch", counted))
        try:
            runpy.run_path("case.py", run_name="__main__")
        except Complete:
            if _hill_surface is not None and not accepted:
                raise AssertionError("Installed Hill48 accelerator unused")
            destination.with_suffix(".json").write_text(
                json.dumps({"native_point_updates": accepted}), encoding="utf-8")
            return
    raise AssertionError("Project did not construct a shell")


def verify(mode, root, output):
    import agentfem
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    output.mkdir(parents=True, exist_ok=False)
    cli = [sys.executable, "-m", "agentfem.cli"]
    if mode != "petsc":
        cli = [sys.executable, str(HERE / "verify_installed.py"), "--guard", mode]
    checks = {}
    for name in FULL + SECTIONS:
        print(name, flush=True)
        folder = output / name
        shutil.copytree(root / name, folder, ignore=shutil.ignore_patterns("outputs", "__pycache__"))
        case = folder / "case.py"
        digest = sha256(case.read_bytes()).hexdigest()
        if name in SECTIONS:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "probe", mode,
                            str(output / f"{name}.npz")], cwd=folder, check=True, timeout=1200)
        else:
            for action in ("check", "run", "inspect", "verify"):
                runtime = ["--local-runtime"] if action == "run" else []
                proc = subprocess.run([*cli, action, *runtime, "--json"], cwd=folder,
                                      capture_output=True, text=True, encoding="utf-8", timeout=180)
                if proc.returncode:
                    print(proc.stdout[-1600:], proc.stderr[-1000:])
                    proc.check_returncode()
                if action == "verify":
                    assert json.loads(proc.stdout)["verified"]
        assert digest == sha256(case.read_bytes()).hexdigest()
        checks[name] = {"scope": "full" if name in FULL else "section_only", "case_sha256": digest}
    (output / "standard.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled.")
    task = sys.argv[1]
    if task == "stage":
        stage(Path(sys.argv[2]))
    elif task == "probe":
        if sys.argv[2] != "petsc":
            from verify_installed import guard
            guard(sys.argv[2])
        section_probe(Path(sys.argv[3]))
    else:
        verify(task, Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
