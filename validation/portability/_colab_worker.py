# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Generated worker body. Run via run_colab_gpu.py on a disposable T4 only."""

import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zlib
from pathlib import Path


def main(config):
    import torch

    if not __debug__:
        raise RuntimeError("Qualification requires Python assertions.")
    assert torch.cuda.is_available() and torch.version.cuda.startswith("13.")
    assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name()
    assert sys.platform == "linux" and platform.machine() == "x86_64"
    print(
        "AFM_DEVICE", torch.cuda.get_device_name(), torch.__version__, sys.version.split()[0], flush=True
    )
    common = config["revision"]

    def sha(contents):
        return hashlib.sha256(contents).hexdigest()

    def fetch(url, digest, target):
        with urllib.request.urlopen(url, timeout=90) as response:
            body = response.read()
        if sha(body) != digest:
            raise ValueError("Unexpected source or installer. No execution.")
        target.write_bytes(body)

    def run(*cmd, cwd=None, env=None, timeout=450):
        proc = subprocess.run(
            cmd,
            cwd=cwd or work,
            env=env or environ,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        if proc.returncode:
            print("AFM_ERROR", repr(proc.stdout[-2300:]), flush=True)
            raise RuntimeError("Command failed with status " + str(proc.returncode))
        return proc.stdout

    space = tempfile.TemporaryDirectory(prefix="afm-solid-")
    work = Path(space.name)
    environ = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "LANG",
            "USER",
            "PATH",
            "LD_LIBRARY_PATH",
            "SSL_CERT_FILE",
            "CUDA_HOME",
            "CUDA_PATH",
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "SSL_CERT_DIR",
        )
    }
    environ.update(
        HOME=str(work),
        MAMBA_ROOT_PREFIX=str(work / "mamba"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        AGENTFEM_TELEMETRY="off",
        AGENTFEM_STATE_HOME=str(work / "state"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    base = work / "base.tar.gz"
    binary = work / "mm.tar.bz2"
    fetch("https://codeload.github.com/haoming-luo/agentfem/tar.gz/" + common, config["digest"], base)
    with tarfile.open(base) as f:
        f.extractall(work, filter="data")
    tree = work / ("agentfem-" + common)
    control = tree / "validation" / "portability"
    restart = control / "verify_gpu_restart.py"
    restart.write_text(globals()["RESTART"], encoding="utf-8")
    if "PDE" in globals():
        transient = control / "verify_gpu_transient.py"
        transient.write_bytes(zlib.decompress(base64.b64decode(globals()["PDE"], validate=True)))
    fetch(
        "https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2",
        "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad",
        binary,
    )
    with tarfile.open(binary) as f:
        f.extract("bin/micromamba", work, filter="data")
    prefix = work / "env"
    abi = f"python{sys.version_info.major}.{sys.version_info.minor}"
    print("AFM_CONDA", abi, flush=True)
    run(
        work / "bin/micromamba",
        "create",
        "-y",
        "-q",
        "--no-rc",
        "-p",
        prefix,
        "--override-channels",
        "-c",
        "conda-forge",
        abi.replace("python", "python="),
        "fenics-dolfinx=0.11.0",
        "scipy",
        "h5py",
        "mpich",
        "python-gmsh",
        "matplotlib-base",
        "pip",
        "setuptools>=77",
        "wheel",
        timeout=660,
    )
    py = prefix / "bin/python"
    environ.update(
        PATH=str(prefix / "bin") + ":" + environ["PATH"],
        CC="/usr/bin/gcc",
        CXX="/usr/bin/g++",
        CONDA_PREFIX=str(prefix),
        PETSC_DIR=str(prefix),
    )
    extras = work / "lib-cuda"
    print("AFM_WHEEL", flush=True)
    run(
        py,
        "-m",
        "pip",
        "wheel",
        "--no-build-isolation",
        "--no-deps",
        "--no-index",
        tree,
        "-w",
        work / "dist",
    )
    (wheel,) = (work / "dist").glob("*.whl")
    run(py, "-m", "pip", "install", "--no-deps", "--no-index", wheel)
    run(
        py,
        "-m",
        "pip",
        "install",
        "--target",
        extras,
        "--only-binary=:all:",
        "--no-deps",
        "--no-cache-dir",
        "nvmath-python==1.1.0",
        "nvidia-cudss-cu13==1.0.0.35",
        "cuda-pathfinder",
        "cuda-bindings>=13,<14",
    )
    torchbase = Path(torch.__file__).resolve().parents[1]
    extra_paths = [
        extras,
        torchbase,
        *[
            Path(x)
            for x in sys.path
            if ("site-packages" in x or "dist-packages" in x) and Path(x).is_dir()
        ],
    ]
    (prefix / "lib" / abi / "site-packages/agentfem-colab.pth").write_text(
        "".join(str(p) + "\n" for p in dict.fromkeys(extra_paths))
    )
    libs = [
        extras / "lib",
        extras / "nvidia/cu13/lib",
        torchbase / "nvidia/cu13/lib",
        torchbase / "torch/lib",
        prefix / "lib",
    ]
    environ["LD_LIBRARY_PATH"] = ":".join(
        [str(x) for x in libs if x.is_dir()] + [environ.get("LD_LIBRARY_PATH", "")]
    )
    print(
        "AFM_PROBE",
        run(
            py,
            "-c",
            "import dolfinx,agentfem,torch,sys; assert agentfem.__file__.startswith(sys.prefix); print(dolfinx.__version__,agentfem.__version__,torch.__version__,torch.cuda.get_device_name())",
        )[-180:],
        flush=True,
    )

    def emit(marker, data):
        raw = json.dumps(data, allow_nan=False).encode()
        encoded = base64.b64encode(zlib.compress(raw)).decode()
        for start in range(0, len(encoded), 1024):
            print(marker, encoded[start : start + 1024])
        print(marker, sha(raw), flush=True)

    def checks(label, env, source):
        home = work / label
        home.mkdir()
        print("AFM_STEP", label, flush=True)
        if config.get("dispatch_only"):
            # Save each completed control on the client even if the connection
            # drops later. Only the final digest-bound report can qualify a job.
            from threading import Timer
            cmd = [py, transient, "--dispatch-only", "--output", "dispatch.json"]
            if config.get("learn"):
                cmd.append("--learn")
            if config.get("extended"):
                cmd.append("--extended")
            with subprocess.Popen(cmd, cwd=home, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as proc:
                timer = Timer(450, proc.kill)
                timer.start()
                try:
                    tail = ""
                    for line in proc.stdout:
                        tail = (tail + line)[-2300:]
                        if line.startswith("AFM_DISPATCH "):
                            print(line.rstrip(), flush=True)
                    if proc.wait():
                        print("AFM_ERROR", repr(tail), flush=True)
                        raise RuntimeError("Dispatch controls failed.")
                finally:
                    timer.cancel()
            data = json.loads((home / "dispatch.json").read_text())
            module = Path(data["environment"]["module"]).resolve()
            assert module == source / "agentfem" / "__init__.py"
            data["environment"]["module"] = str(module.relative_to(work))
            return data
        run(
            py,
            control / "verify_gpu.py",
            "--device",
            "cuda",
            "--cells",
            "6",
            "--points",
            "32769",
            "--repeats",
            "3",
            "--output",
            "implicit.json",
            cwd=home,
            env=env,
        )
        implicit = json.loads((home / "implicit.json").read_text())
        module = Path(implicit["environment"]["module"]).resolve()
        assert module == source / "agentfem" / "__init__.py"
        implicit["environment"]["module"] = str(module.relative_to(work))
        print("AFM_IMPLICIT", label, implicit["j2"]["max_abs"], flush=True)
        recovery = {}
        for stage in ("write", "read"):
            run(py, restart, stage, "--directory", "restart", "--device", "cuda", cwd=home, env=env)
            recovery[stage] = json.loads((home / "restart" / (stage + ".json")).read_text())
        print("AFM_RESTART", label, recovery["read"]["table"]["max_abs"], flush=True)
        checked = dict(implicit=implicit, restart=recovery)
        if "PDE" in globals():
            print("AFM_PDE", label, flush=True)
            run(py, transient, "--pde", "--output", "pde.json", cwd=home, env=env)
            checked["pde"] = json.loads((home / "pde.json").read_text())
            if "dispatch" in checked["pde"]:
                checked["dispatch"] = checked["pde"].pop("dispatch")
        if config.get("implicit_only"):
            return checked
        emit(
            "AFM_STEP_" + label, dict(implicit=implicit, restart=recovery, job=record, wheel=wheel_digest)
        )
        run(
            py,
            control / "verify_resident_project.py",
            "--device",
            "cuda",
            "--capture",
            "--output",
            "results",
            cwd=home,
            env=env,
        )
        run(py, control / "verify_resident_project.py", "--read", "results", cwd=home, env=env)
        project = json.loads((home / "results/report.json").read_text())
        print("AFM_EXPLICIT", label, len(project["cases"]), flush=True)
        run(
            py,
            control / "verify_resident_wave.py",
            "--device",
            "cuda",
            "--output",
            "wave.json",
            cwd=home,
            env=env,
        )
        wave = json.loads((home / "wave.json").read_text())
        print("AFM_WAVE", label, [r["median_ms"] for r in wave["rows"]], flush=True)
        return dict(**checked, project=project, wave=wave)

    record = dict(
        revision=common, digest=config["digest"], files={}, restart_sha256=sha(restart.read_bytes())
    )
    if config.get("implicit_only"):
        record["implicit_only"] = True
    if config.get("candidate_only"):
        record["candidate_only"] = True
    if config.get("dispatch_only"):
        record["dispatch_only"] = True
    if config.get("learn"):
        record["learn"] = True
    if config.get("extended"):
        record["extended"] = True
    if "PDE" in globals():
        record["pde_sha256"] = sha(transient.read_bytes())
    wheel_digest = sha(wheel.read_bytes())

    def qualify():
        installed = prefix / "lib" / abi / "site-packages"
        files = record["files"]
        runs = {}
        report = dict(job=record, wheel=wheel_digest, runs=runs)
        if config["overlays"]:
            root = work / "comparison"
            shutil.copytree(
                installed / "agentfem", root / "agentfem", ignore=shutil.ignore_patterns("__pycache__")
            )
            for name, (original, packed) in config["overlays"].items():
                target = root / Path(name).relative_to("src")
                assert target.resolve().is_relative_to(root / "agentfem") and target.suffix == ".py"
                if original is None:
                    assert not target.exists() and not target.is_symlink()
                else:
                    assert sha(target.read_bytes()) == original
                target.write_bytes(zlib.decompress(base64.b64decode(packed, validate=True)))
                files[name] = sha(target.read_bytes())
        if not config.get("candidate_only"):
            runs["base"] = checks("base", environ, installed)
        if files:
            runs["candidate"] = checks("candidate", dict(environ, PYTHONPATH=str(root)), root)
        return report

    try:
        emit("AFM_OUT", qualify())
        # Collect optional timing after the full receipt. Never require
        # another assignment to run the comparison on the same hardware.
        if "SCALE" in globals():
            sources = {}
            for name, data in globals()["SCALE"].items():
                path = control / name
                path.write_bytes(zlib.decompress(base64.b64decode(data, validate=True)))
                sources[name] = sha(path.read_bytes())
            env = dict(environ)
            if config["overlays"]:
                env["PYTHONPATH"] = str(work / "comparison")
            for phase in ("wave", "implicit", "linear"):
                print("AFM_SWEEP", phase, flush=True)
                output = work / (phase + ".json")
                run(
                    py,
                    control / "verify_gpu_scale.py",
                    "--device",
                    "cuda",
                    "--output",
                    output,
                    "--only",
                    phase,
                    env=env,
                    timeout=640,
                )
                emit(
                    "AFM_SCALE_" + phase,
                    dict(
                        job=record,
                        wheel=wheel_digest,
                        controls=sources,
                        result=json.loads(output.read_text()),
                    ),
                )
    finally:
        space.cleanup()


if __name__ == "__main__":
    main(globals()["JOB"])
