# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a readiness-only kit from an authenticated native-forms CI input ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bootstrap_runtime(data):
    """Stage the bootstrap DLLs from the same locked runtime before mamba can run."""
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for kind, names in {
            "pkg": ("Library/bin/msvcp140.dll", "Library/bin/msvcp140_atomic_wait.dll",
                    "Library/bin/vcruntime140.dll", "Library/bin/vcruntime140_1.dll"),
            "info": ("info/licenses/LICENSE.RTF",),
        }.items():
            part, = [n for n in archive.namelist() if n.startswith(kind + "-") and n.endswith(".tar.zst")]
            unpacked = subprocess.run(["zstd", "-dc"], input=archive.read(part),
                                      stdout=subprocess.PIPE, check=True).stdout
            with tarfile.open(fileobj=io.BytesIO(unpacked)) as package:
                for name in names:
                    member = package.getmember(name)
                    if not member.isfile():
                        raise ValueError(f"Invalid bootstrap member {name}")
                    files["bootstrap/" + Path(name).name] = package.extractfile(member).read()
    return files


def prepare(archive: Path, digest: str, destination: Path, *, seed=None):
    if sha(archive.read_bytes()) != digest.removeprefix("sha256:"):
        raise ValueError("Expected the GitHub artifact digest of the trusted build.")
    with zipfile.ZipFile(archive) as source:
        wheels = [n for n in source.namelist() if re.fullmatch(r"agentfem-[\w.+-]+\.whl", n)]
        if len(wheels) != 1 or len(source.namelist()) != len(set(source.namelist())):
            raise ValueError("Expected one AgentFEM wheel and unique ZIP entries.")
        files = [wheels[0], "bootstrap.tar.bz2", "win-64.txt", "forms-v1/manifest.json"]
        manifest = json.loads(source.read(files[-1]))
        runtime = manifest["runtime"]
        if runtime["platform"] != "win32" or runtime["machine"] != "AMD64" or not manifest["forms"]:
            raise ValueError("Expected packaged Windows x64 forms.")
        for form in manifest["forms"].values():
            name = form["module"] + runtime["extension"]
            if not re.fullmatch(r"libffcx_forms_[0-9a-f]+\.cp3\d+-win_amd64\.pyd", name):
                raise ValueError("Invalid module name.")
            member = "forms-v1/" + name
            if sha(source.read(member)) != form["sha256"]:
                raise ValueError("Form digest mismatch.")
            if member not in files:
                files.append(member)
        payload = {name: source.read(name) for name in files}
    lock = [s.strip() for s in payload["win-64.txt"].decode("ascii").splitlines()
            if s.strip() and not s.startswith("#")]
    if len(lock) < 2 or lock[0] != "@EXPLICIT" or not all(re.fullmatch(
            r"https://conda\.anaconda\.org/conda-forge/(win-64|noarch)/[\w.!+-]+#([a-f0-9]{32}|[a-f0-9]{64})", s)
            for s in lock[1:]):
        raise ValueError("Expected an explicit single-channel Windows lock with hashes.")
    if seed is not None:
        # Packaging may include original archives missing on a lagging mirror.
        # Never substitute another build or resolve dependencies on the user host.
        locked = {line.rsplit("/", 1)[1].split("#")[0]: line.split("#")[1] for line in lock[1:]}
        for path in seed.iterdir():
            expected = locked.get(path.name)
            if not expected or not path.is_file() or path.is_symlink():
                raise ValueError("Unexpected offline package.")
            data = path.read_bytes()
            algorithm = "sha256" if len(expected) == 64 else "md5"
            if hashlib.new(algorithm, data, usedforsecurity=False).hexdigest() != expected:
                raise ValueError("Offline package does not match the runtime lock.")
            payload["archives/" + path.name] = data
            if path.name.startswith("vc14_runtime-"):
                payload.update(bootstrap_runtime(data))
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("agentfem.cmd.in", "Install-AgentFEM.cmd", "Install-AgentFEM.ps1"):
        payload[name] = Path(__file__).with_name(name).read_bytes()
    for name, data in payload.items():
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    hashes = {name: sha(data) for name, data in sorted(payload.items())}
    (destination / "payload.json").write_text(json.dumps(hashes, indent=2), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256", help="Digest from GitHub Actions, not from inside the ZIP.")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=Path, help="Verified archives from this exact runtime lock.")
    args = parser.parse_args()
    prepare(args.archive, args.sha256, args.destination, seed=args.seed)
