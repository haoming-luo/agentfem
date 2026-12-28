# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the documented Unix transaction in disposable, single-source environments."""
import argparse
import json
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
INSTALL = json.loads((ROOT / "docs/agentfem.json").read_bytes())["installation"]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
LAST_NOARCH = "0.6.0"  # Keep the migration fixture across releases.


def sources(prefix, version, channel, candidate):
    records = [json.loads(p.read_bytes()) for p in (prefix / "conda-meta").glob("*.json")]
    app, = [r for r in records if r["name"] == "agentfem"]
    assert app["version"] == version, (app["version"], version)
    for r in records:
        origin = candidate.as_uri() if candidate and r is app else channel
        if not r["url"].startswith(origin + "/"):
            raise RuntimeError(f"Unexpected package source for {r['name']}: {r['url']}")
    return app["url"]


def check(report, version, native):
    execution = report["execution"]
    assert report["solver_ready"] and execution["environment_consistent"], execution
    assert execution["runtime_version"] == execution["distribution_version"] == version
    records = execution["accelerators"]
    for key in ("hex_arithmetic", "hill_surface", "material_body_pipeline", "q1_geometry"):
        module = records[key]
        if native:
            assert module["available"] and module.get("identity") == "verified", module
        else:
            assert module["status"] == "not_built", module
    return records


def verify(root, args):
    command = shlex.split(INSTALL["recommended" if args.channel == "conda-forge" else "mainland_china"])
    source, *specs = command[command.index("-c") + 1:]
    channel = "https://conda.anaconda.org/conda-forge" if source == "conda-forge" else source
    specs.remove("agentfem")
    manager = shutil.which("micromamba") or shutil.which("mamba")
    if not manager:
        raise RuntimeError("Expected micromamba or mamba 2")
    # Use exactly the installer's dialect. Micromamba 2.10 also interprets
    # the child's --json and otherwise appends a second JSON document.
    setup = runpy.run_path(str(ROOT / "packaging/runtime/setup_environment.py"))
    run_options = setup["manager_run_options"](manager)
    if not run_options:
        raise RuntimeError("Unix acceptance requires Micromamba or Mamba 2")
    env = setup["clean_environment"](manager=manager)
    for key in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "CONDA_SUBDIR", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    # Two channels may run sequentially on the same host. Keep user state,
    # JIT caches and dependency downloads private to each transaction series.
    home = root / "home"
    home.mkdir()
    env.update(HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"),
               MAMBA_ROOT_PREFIX=str(root / "manager"), CONDA_PKGS_DIRS=str(root / "pkgs"),
               AGENTFEM_TELEMETRY="off", PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    prefix = root / "env"
    evidence = {}

    def options():
        return ["--override-channels", "-c", channel, "-p", str(prefix), "-y"]

    def execute(*parts, capture=False, reject=False):
        flags = run_options if parts[0] == "run" else ["--no-rc"]
        cmd = [manager, *flags, *parts]
        result = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=capture or reject)
        if reject:
            assert result.returncode and "agentfem-invalid-dependency" in result.stdout + result.stderr
        elif result.returncode:
            print(result.stdout or "", result.stderr or "", flush=True)
            result.check_returncode()
        return result.stdout

    def run(program, *parts, **kwargs):
        return execute("run", "-p", prefix, prefix / "bin" / program, *parts, **kwargs)

    def doctor():
        raw = run("agentfem", "doctor", "--json", capture=True)
        try:
            report = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Unexpected doctor output at {exc.pos}: {raw[exc.pos:exc.pos+480]!r}") from exc
        execution = report["execution"]
        assert report["process_exit_observed"] and report["process_return_code"] == 0
        assert Path(execution["environment_prefix"]).resolve() == prefix
        assert Path(execution["python_executable"]).resolve().is_relative_to(prefix)
        return report

    def transaction(stage, version, *, create=False):
        local = args.candidate if version == args.version else None
        extra = ["-c", local.as_uri()] if local else []
        print(f"{args.channel} / {stage} / {version}", flush=True)
        execute("create" if create else "install", *extra, *options(),
                *(specs if create else []), f"agentfem=={version}")
        origin = sources(prefix, version, channel, local)
        try:
            report = doctor()
        except subprocess.CalledProcessError as exc:
            # The frozen noarch baseline has a 30s first-import timeout on cold Macs.
            if stage != "baseline" or version != LAST_NOARCH or exc.returncode != 124:
                raise
            print("Retrying the old baseline after a cold-start timeout", flush=True)
            report = doctor()
        records = check(report, version, version != LAST_NOARCH)
        evidence[stage] = dict(package=origin, modules=records)
        print(origin, {k: v["status"] for k, v in records.items()}, flush=True)

    transaction("baseline", args.upgrade_from, create=True)
    before = (prefix / "conda-meta/history").read_bytes()
    execute("install", *options(), "agentfem-invalid-dependency==0", reject=True)
    assert (prefix / "conda-meta/history").read_bytes() == before
    check(doctor(), args.upgrade_from, args.upgrade_from != LAST_NOARCH)
    transaction("upgrade", args.version)
    # A leftover untagged binary must not win over the managed extension.
    shadow = Path(evidence["upgrade"]["modules"]["hex_arithmetic"]["path"]).with_name("_hex_native.so")
    if not shadow.resolve().is_relative_to(prefix):
        raise RuntimeError("Expected the accelerator inside the disposable environment")
    with shadow.open("xb"):
        pass
    try:
        run("python", "-I", "-c", """
from agentfem import _small_matrix as m, _native_guard
import numpy as np
assert m._native_determinants is None
assert _native_guard.details['agentfem._hex_native']['identity'] == 'rejected'
assert m.determinants_3x3(np.eye(3)[None])[0] == 1
""")
    finally:
        shadow.unlink()
    check(doctor(), args.version, True)
    transaction("rollback", args.upgrade_from)
    prefix = root / "fresh"
    transaction("fresh", args.version, create=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "install.json").write_text(json.dumps(evidence, indent=2))
    if args.numerical:
        # Install test tooling only after the unmodified user transaction passed.
        execute("install", *(["-c", args.candidate.as_uri()] if args.candidate else []),
                *options(), "pytest", f"agentfem=={args.version}")
        sources(prefix, args.version, channel, args.candidate)
        dispatch = json.loads(run("python", "-I", ROOT / "tools/verify_native_dispatch.py",
                                  "petsc", capture=True))
        assert dispatch["version"] == args.version
        print({k: v for k, v in dispatch.items() if k != "measurements"}, flush=True)
        run("python", "-I", "-m", "pytest", "-q", "-o", "pythonpath=", "--tb=short",
            *(ROOT / f"tests/test_{name}.py" for name in (
                "native_material_execution", "hill_surface_native", "hex_native", "builtin_q1_execution",
                "q1_exact_order", "native_damped_body")))
        if args.candidate:
            run("python", "-I", ROOT / "validation/portability/verify_director.py")
        report = args.output / "operators.json"
        run("python", "-I", ROOT / "validation/portability/verify_stiffness.py", "petsc", report)
        # Reuse the existing finite-value and pointwise cross-platform comparison.
        values = json.loads(report.read_bytes())
        values.update(dispatch["measurements"])
        report.write_text(json.dumps(values, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True, choices=("conda-forge", "tuna"))
    parser.add_argument("--candidate", type=Path, help="Local channel containing only the candidate")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--upgrade-from", default=LAST_NOARCH,
                        help="Published baseline to install and roll back to (default: last noarch).")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--numerical", action="store_true")
    args = parser.parse_args()
    if args.upgrade_from == args.version:
        parser.error("Upgrade baseline and target must differ.")
    args.output = args.output.resolve()
    if args.candidate:
        args.candidate = args.candidate.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="af-") as tmp:
        verify(Path(tmp).resolve(), args)
