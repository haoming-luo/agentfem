# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Finish a trusted solver kit on a Windows x64 builder, never on the end user's machine."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from packaging.utils import canonicalize_name, parse_wheel_filename


def viewer_wheels(archives, wheels):
    """Do not reinstall libraries supplied by the approved numerical stack."""
    installed = {canonicalize_name(name.rsplit("-", 2)[0]) for name in archives}
    if "matplotlib-base" in installed:
        installed.add("matplotlib")
    for path in wheels:
        name = parse_wheel_filename(path.name)[0]
        if name in installed:
            continue
        if name in {"numpy", "vtk", "mpi4py", "scipy", "h5py", "gmsh", "agentfem"}:
            raise ValueError(f"Unexpected runtime dependency: {name}")
        yield path


def build(kit):
    import runpy
    shared = runpy.run_path(str(Path(__file__).with_name("prepare.py")))
    manifest = kit / "payload.json"
    files = json.loads(manifest.read_bytes())
    lock = shared["runtime_lock"]((kit / "win-64.txt").read_bytes())
    if sys.platform != "win32" or not any(n.startswith(f"python-{sys.version_info.major}.{sys.version_info.minor}.")
                                           for n in lock):
        raise RuntimeError("Match the Python version and platform of the runtime.")
    viewer = tomllib.loads(Path("pyproject.toml").read_text("utf8"))["project"]["optional-dependencies"]["viewer"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--dest", tmp,
                        *viewer], check=True)
        (kit / "viewer").mkdir()
        for wheel in viewer_wheels(lock, Path(tmp).glob("*.whl")):
            target = kit / "viewer" / wheel.name
            data = wheel.read_bytes()
            target.write_bytes(data)
            files["viewer/" + target.name] = shared["sha"](data)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--onefile", "--noupx",
                        "--name", "Install-AgentFEM", "--workpath", tmp, "--specpath", tmp,
                        "--distpath", kit, Path(__file__).with_name("install.py").resolve()], check=True)
    exe = "Install-AgentFEM.exe"
    files[exe] = shared["sha"]((kit / exe).read_bytes())
    manifest.write_text(json.dumps(files, indent=2, sort_keys=True), encoding="ascii")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
