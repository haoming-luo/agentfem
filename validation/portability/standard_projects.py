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
        "shell_edge_bending", "thermal_cylinder", "history_material", "reentrant_honeycomb")
SECTIONS = ("spatial_shell_press", "numisheet93_draw_bend", "numisheet93_square_cup")
HERE = Path(__file__).resolve().parent


def stage(target):
    for name in FULL + SECTIONS:
        project = target / name
        project.mkdir(parents=True, exist_ok=False)
        source = HERE.parents[1] / "examples" / name
        for path in (*source.glob("*.py"), source / "agentfem.toml", *source.glob("*.csv")):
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
                lambda x, stretch=stretch: np.vstack((stretch*x[0], -.2*stretch*x[1], 0.*x[0])))
            shell.state.sub(1).interpolate(
                lambda x, stretch=stretch: np.vstack((0.*x[0], .01*stretch*x[0], 0.*x[0])))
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


def history_probe(folder):
    """Homogeneous patch: check the local history law after a failed Newton trial."""
    from agentfem import amplitudes, fields, mesh, models, steps, studies
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("history_law", folder / "material.py")
    law = module_from_spec(spec)
    spec.loader.exec_module(law)
    for kind in ("triangle", "quadrilateral"):
        for mechanism in ("viscoelastic", "damage"):
            domain = mesh.mapped_grid(axes=([0., .5, 1.],)*2, cell_type=kind)
            model = models.create(study=studies.static_solid(
                dimension=2, nonlinear=True, assumption="plane_strain"), mesh=domain)
            u = model.field(fields.displacement(domain))
            material = law.HistoryMaterial(mechanism=mechanism)
            model.material(material)
            for axis in ("x", "y"):
                for end in (0., 1.):
                    model.fix(u, on=mesh.face(domain, axis=axis, value=end), component=axis,
                              value=.12*end if axis == "x" else 0.)
            step = model.step(target=u, duration=2., incrementation=steps.fixed(4), progress=False,
                              amplitude=amplitudes.tabular((0., .5, 1.), (0., 1., .2)))
            step.solve(until=.5)
            old = step._snapshot()
            def fail(point):
                raise RuntimeError("forced point rejection")
            with patch.object(material, "update", fail):
                try:
                    step.solve()
                except RuntimeError as exc:
                    assert "rejected increment" in str(exc)
                else:
                    raise AssertionError("Material failure was not propagated")
            assert step.time == 1.
            np.testing.assert_array_equal(step.solution.x.array, old["U"])
            for name, value in old["response"].items():
                np.testing.assert_array_equal(step._responses[name].x.array, value)
            step.solve()
            # Green strain of the prescribed uniaxial extension. Independent
            # scalar recurrence (backward Euler) or maximum strain for damage.
            q = 0.
            kappa = 0.
            for scale in (.5, 1., .6, .2):
                e = .5*((1. + .12*scale)**2 - 1.)
                ratio = .5/material.relaxation_time
                q = (q + ratio*e)/(1.+ratio)
                kappa = max(kappa, e)
            expected = np.r_[q, np.zeros(8), 2.] if mechanism == "viscoelastic" else [kappa, 2.]
            state = step.state.committed_state_vectors()
            np.testing.assert_allclose(state, np.broadcast_to(expected, state.shape),
                                       atol=1.e-10, rtol=1.e-9)
            assert step.time == 2. and len(step.accepted_increments) == 4


def run_project(cli, folder, *arguments, run_timeout=300):
    for action in ("check", "run", "inspect", "verify"):
        cmd = [*cli, action, "--json"]
        if action == "run":
            cmd.append("--local-runtime")
            if arguments:
                cmd.extend(("--", *arguments))
        proc = subprocess.run(cmd, cwd=folder, capture_output=True, text=True,
                              encoding="utf-8", timeout=run_timeout if action == "run" else 300)
        if proc.returncode:
            print(proc.stdout[-1600:], proc.stderr[-1000:])
            proc.check_returncode()
        if action == "verify":
            assert json.loads(proc.stdout)["verified"]


def history_runs(cli, folder):
    # Each segment is a new CLI invocation; no in-process trial state can leak.
    for law, assumption in (("viscoelastic", "plane_strain"), ("damage", "plane_stress")):
        args = ("--material", law, "--assumption", assumption, "--temperature-cycle", "--material-point")
        run_project(cli, folder, *args)
        run_project(cli, folder, *args, "--until", "0.5")
        checkpoint = sorted(folder.glob("outputs/*/accepted.npz"))[-1]
        run_project(cli, folder, *args, "--restart", str(checkpoint))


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
        elif name == "history_material":
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "history", mode,
                            str(folder)], cwd=folder, check=True, timeout=180)
            history_runs(cli, folder)
        else:
            run_project(cli, folder)
        assert digest == sha256(case.read_bytes()).hexdigest()
        checks[name] = {"scope": "full" if name in FULL else "section_only", "case_sha256": digest}
    (output / "standard.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled.")
    task = sys.argv[1]
    if task == "stage":
        stage(Path(sys.argv[2]))
    elif task in {"probe", "history"}:
        if sys.argv[2] != "petsc":
            from verify_installed import guard
            guard(sys.argv[2])
        (section_probe if task == "probe" else history_probe)(Path(sys.argv[3]))
    else:
        verify(task, Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
