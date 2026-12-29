# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed CLI outside the checkout, with a separate cold consumer."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import xml.etree.ElementTree as ET


def guard(mode):
    """Do not mask missing packages on Windows; forbid compiler and JIT use."""
    def reject_build(event, data):
        if event == "subprocess.Popen" and Path(str(data[0])).stem.lower() in {
            "cl", "clang", "clang-cl", "gcc", "cc", "g++", "link", "msbuild"
        }:
            raise AssertionError(f"Unexpected compiler: {data[0]}")

    sys.addaudithook(reject_build)
    if mode == "emulate":
        assert sys.platform != "win32"
        sys.modules["petsc4py"] = sys.modules["dolfinx.fem.petsc"] = None
    import dolfinx
    import dolfinx.jit
    if mode == "emulate":
        dolfinx.has_petsc = dolfinx.has_petsc4py = False
    else:
        assert sys.platform == "win32" and not dolfinx.has_petsc
        assert not dolfinx.has_petsc4py

    def reject_jit(*args, **kwargs):
        raise AssertionError("Unexpected FFCx JIT")

    dolfinx.jit.ffcx_jit = reject_jit


def guarded_cli(mode, args):
    guard(mode)
    # Guard the actual doctor worker, not its process supervisor.
    from agentfem.cli import main
    return main(args)


def measure(project, nx, k, mode):
    import h5py
    import numpy as np

    path, = project.glob("outputs/*/temperature.xdmf")
    grid = ET.parse(path).find(".//Grid[@GridType='Uniform']")
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        def data(selector):
            file, key = grid.findtext(selector + "/DataItem").strip().split(":", 1)
            assert file == path.with_suffix(".h5").name
            return h5[key][:]

        xyz = data("Geometry")
        values = data("Attribute[@Name='Temperature'][@Center='Node']")
    assert values.shape == ((nx + 1) * 7,) and xyz.shape == (values.size, 3)
    assert values.dtype == np.float64
    x = xyz[:, 0]
    q = 100 / (1 / k + 1 / 25)
    error = float(np.max(np.abs(values - (400 - q * x / k))))
    assert error < 1e-8, error
    rate = 0.2 * 25 * (values[np.isclose(x, 1)].mean() - 300)
    assert abs(rate - 0.2 * q) < 1e-7
    record = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
    problem = record["metadata"]["step"]["problem"]
    metrics = {"nodes": values.size, "conductivity": k, "max_error_K": error,
               "cold_K": float(values.min()), "convective_W": float(rate)}
    if mode != "petsc":
        assert problem["solver"]["kind"] == "scipy.sparse.linalg.splu"
        assert problem["solver"]["forms"] == "precompiled"
        reaction = problem["last_solve"]["constrained_residual_sum"]
        assert abs(reaction - 0.2 * q) < 1e-7, reaction
        metrics.update(reaction_W=reaction, error_W=abs(reaction - 0.2 * q))
    return metrics


def verify(output, mode):
    import agentfem
    import heat_verification
    import history_verification as history
    import nonlinear_verification as nonlinear
    from solid_verification import CELLS, PROJECTS, check, specimen
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    output.mkdir(parents=True, exist_ok=False)
    evidence = {"mode": mode, "python": sys.version, "timings_s": {}, "cases": []}
    cli = [sys.executable, "-m", "agentfem.cli"]
    if mode != "petsc":
        cli = [sys.executable, str(Path(__file__).resolve()), "--guard", mode]

    def command(cwd, *args, expected=0):
        start = perf_counter()
        result = subprocess.run([*cli, *args, "--json"], cwd=cwd, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", timeout=120)
        label = f"{cwd.name}-{args[0]}" + (f"-{args[1]}" if args[0] == "init" else "")
        evidence["timings_s"][label] = round(perf_counter() - start, 3)
        (output / f"{label}.json").write_text(result.stdout, encoding="utf-8")
        if result.returncode != expected:
            print(result.stdout[-2000:])
            raise RuntimeError(f"{label}: exit {result.returncode}, expected {expected}")
        return json.loads(result.stdout)

    runtime = command(output, "doctor")
    assert runtime["solver_ready"]
    evidence["packages"] = runtime["packages"]
    if mode == "windows":
        assert not runtime["toolchain"]["jit_ready"]
    if mode != "petsc":
        assert runtime["required"]["precompiled_forms"]["available"]
        assert "precompiled_forms" in json.dumps(command(output, "capabilities", "runtime"))
    def exercise(project, source=None):
        case = project / "case.py"
        if source is not None:
            case.write_text(source, encoding="utf-8", newline="\n")
        digest = hashlib.sha256(case.read_bytes()).hexdigest()
        command(project, "check", "--runtime", "--local-runtime")
        command(project, "run", "--local-runtime")
        command(project, "inspect")
        assert command(project, "verify")["verified"]
        assert hashlib.sha256(case.read_bytes()).hexdigest() == digest
        return digest

    for name in (*history.PROJECTS, *nonlinear.PROJECTS, "reaction"):
        suite = history if name in history.PROJECTS else nonlinear
        project = output / name
        template = "steady-heat" if name == "reaction" else "static-solid"
        command(output, "init", name, "--template", template, "--name", name)
        digest = exercise(project, suite.source(name))
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--challenge", mode],
                       cwd=project, timeout=120, check=True)
        metrics = suite.check(project, mode)
        metrics["retry_matches_clean"] = True
        metrics["case_sha256"] = digest
        evidence["cases"].append(metrics)
        print(json.dumps(metrics), flush=True)
    for stem in ("tension", "transient"):
        template = "static-solid" if stem == "tension" else "steady-heat"
        text = Path(__file__).with_name(stem + ".py").read_text(encoding="utf-8")
        for cell in CELLS:
            for degree in ((1, 2) if stem == "tension" else (1,)):
                name = f"{stem}-{cell}-{degree}"
                project = output / name
                command(output, "init", name, "--template", template, "--name", name)
                source = text.replace('CELL = "hexahedron"', f'CELL = "{cell}"')
                digest = exercise(project, source.replace("DEGREE = 1", f"DEGREE = {degree}"))
                metrics = check(project, mode) if stem == "tension" else heat_verification.check(project)
                metrics["case_sha256"] = digest
                evidence["cases"].append(metrics)
                print(json.dumps(metrics), flush=True)
    for name in PROJECTS:
        project = output / name
        command(output, "init", name, "--template", "static-solid", "--name", name)
        case = project / "case.py"
        digest = exercise(project, None if name == "beam" else specimen(case.read_text(encoding="utf-8"), name))
        metrics = check(project, mode)
        metrics["case_sha256"] = digest
        evidence["cases"].append(metrics)
        print(json.dumps(metrics), flush=True)
    for nx, k in [(30, 45), (17, 15)]:
        project = output / f"热传导 wall {nx}"
        command(output, "init", project.name, "--template", "steady-heat", "--name", f"wall{nx}")
        case = project / "case.py"
        source = None
        if nx != 30:
            source = case.read_text(encoding="utf-8")
            source = source.replace("(30, 6)", f"({nx}, 6)").replace("conductivity=45.0", f"conductivity={k}.0")
        digest = exercise(project, source)
        metrics = measure(project, nx, k, mode)
        metrics["case_sha256"] = digest
        evidence["cases"].append(metrics)
        print(json.dumps(metrics), flush=True)
    if mode != "petsc":
        project = output / "unsupported"
        command(output, "init", project.name, "--template", "steady-heat")
        case = project / "case.py"
        source = case.read_text(encoding="utf-8").replace("domain, value=300.", "domain, degree=2, value=300.")
        case.write_text(source, encoding="utf-8", newline="\n")
        rejected = command(project, "run", "--local-runtime", expected=1)
        assert rejected["error"]["code"] == "AFM-FORM-UNSUPPORTED"
        assert not list(project.glob("outputs/*/result.json"))
        evidence["unsupported"] = rejected["error"]["code"]
        for name, before, after, code in (
            ("higher", "degree=1", "degree=3", "AFM-FORM-UNSUPPORTED"),
            ("unrestrained", "model.clamp(displacement, on=left)",
             "model.fix(displacement, on=left, component=0)", "AFM-SERIAL-SINGULAR"),
        ):
            project = output / name
            command(output, "init", name, "--template", "static-solid", "--name", name)
            case = project / "case.py"
            source = case.read_text(encoding="utf-8")
            assert before in source
            case.write_text(source.replace(before, after), encoding="utf-8", newline="\n")
            rejected = command(project, "run", "--local-runtime", expected=1)
            assert rejected["error"]["code"] == code, rejected["error"]
            assert not list(project.glob("outputs/*/result.json"))
            evidence[name] = code
    (output / "measurements.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions.")
    if sys.argv[1:2] == ["--challenge"]:
        if sys.argv[2] != "petsc":
            guard(sys.argv[2])
        import history_verification as history
        import nonlinear_verification as nonlinear
        suite = history if Path.cwd().name in history.PROJECTS else nonlinear
        print(suite.challenge(Path.cwd()), flush=True)
        sys.exit(0)
    if sys.argv[1:2] == ["--guard"]:
        sys.exit(guarded_cli(sys.argv[2], sys.argv[3:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("windows", "emulate", "petsc"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.output.resolve(), args.mode)
