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
import tempfile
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


def runtime_lock(data):
    lock = [s.strip() for s in data.decode("ascii").splitlines()
            if s.strip() and not s.startswith("#")]
    if len(lock) < 2 or lock[0] != "@EXPLICIT" or not all(re.fullmatch(
            r"https://conda\.anaconda\.org/conda-forge/(win-64|noarch)/[\w.!+-]+#([a-f0-9]{32}|[a-f0-9]{64})", s)
            for s in lock[1:]):
        raise ValueError("Expected an explicit single-channel Windows lock with hashes.")
    locked = {line.rsplit("/", 1)[1].split("#")[0]: line.split("#")[1] for line in lock[1:]}
    if len(locked) != len(lock) - 1:
        raise ValueError("Ambiguous runtime archive names.")
    return locked


def check_archive(data, expected):
    algorithm = "sha256" if len(expected) == 64 else "md5"
    if hashlib.new(algorithm, data, usedforsecurity=False).hexdigest() != expected:
        raise ValueError("Offline package does not match the runtime lock.")


def fetch_locked_archive(url, cache, expected):
    """Publish only verified downloads. A crashed transfer must not poison the cache."""
    archive = cache / url.rsplit("/", 1)[-1]
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        part = Path(scratch) / archive.name
        # curl retries transient HTTP failures itself, but cannot retry a process crash.
        for attempt in range(2):
            try:
                subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "3",
                                "--connect-timeout", "20", "--max-time", "240",
                                "-o", str(part), url], check=True)
                break
            except subprocess.CalledProcessError as exc:
                # Windows may return an unsigned NTSTATUS. Preserve ordinary curl errors.
                if attempt or 0 <= exc.returncode < 0x80000000:
                    raise
                print(f"Archive transfer terminated ({exc.returncode}), retrying {archive.name}", flush=True)
                part.unlink(missing_ok=True)
        check_archive(part.read_bytes(), expected)
        part.replace(archive)
    return archive


def complete_offline_kit(kit, cache, *, fetch_missing=False):
    """On a trusted packaging host only, complete a staging copy from a local cache."""
    manifest = kit / "payload.json"
    hashes = json.loads(manifest.read_text(encoding="ascii"))
    data = (kit / "win-64.txt").read_bytes()
    if sha(data) != hashes["win-64.txt"]:
        raise ValueError("Runtime lock changed.")
    locked = runtime_lock(data)
    sources = {}
    # Some mamba versions nest archives by channel and subdirectory.
    for path in cache.rglob("*"):
        if path.name in locked and path.is_file() and not path.is_symlink():
            sources[path.name] = path
    missing = [name for name in locked if name not in sources and "archives/" + name not in hashes]
    if missing and fetch_missing:
        # Only on the connected builder, from the validated original lock.
        # Never enable a network fallback in the offline installer.
        cache.mkdir(exist_ok=True, parents=True)
        from concurrent.futures import ThreadPoolExecutor

        def download(url):
            return fetch_locked_archive(url, cache, locked[url.rsplit("/", 1)[-1]])

        urls = (line.strip().split("#")[0] for line in data.decode("ascii").splitlines()
                if line.strip().startswith("https://"))
        with ThreadPoolExecutor(max_workers=6) as pool:
            for path in pool.map(download, (url for url in urls if url.rsplit("/", 1)[-1] in missing)):
                sources[path.name] = path
    elif missing:
        raise ValueError(f"Incomplete archive cache ({len(missing)} missing): {missing[:3]}")
    (kit / "archives").mkdir(exist_ok=True)
    for name, expected in locked.items():
        key = "archives/" + name
        if key in hashes:
            data = (kit / key).read_bytes()
            if sha(data) != hashes[key]:
                raise ValueError(f"Damaged seed archive: {name}")
        else:
            data = sources[name].read_bytes()
            check_archive(data, expected)
            (kit / key).write_bytes(data)
            hashes[key] = sha(data)
    manifest.write_text(json.dumps(hashes, indent=2, sort_keys=True), encoding="ascii")
    print(f"Offline kit contains {len(locked)} locked archives.")


# Pinned separately from the solver to support default Windows path limits.
FLAT_BOOTSTRAP = "01a89be3d83786b1258ff388f70e641b036852f7cac0a0f6fd051889f21962ea"


def accelerated_candidate(wheel, binary, extension):
    """Use the A checkout for Python and the trusted B build for matching compiled sources."""
    from wheel.wheelfile import WheelFile

    match = re.fullmatch(r"[.](cp3[0-9]+)-win_amd64[.]pyd", extension)
    if not match:
        raise ValueError("Invalid Windows extension ABI.")
    abi = match[1]
    tag = f"{abi}-{abi}-win_amd64"
    stem = wheel.name.removesuffix("-py3-none-any.whl")
    name = f"{stem}-{tag}.whl"
    info = f"{stem}.dist-info/"
    modules = {"agentfem/" + mod + extension for mod in ("_hex_native", "_hill_surface")}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(binary)) as native, WheelFile(wheel) as client:
        for archive in (client, native):
            if len(set(archive.namelist())) != len(archive.namelist()):
                raise ValueError("Duplicate wheel entries.")
        if {n for n in native.namelist() if n.endswith(".pyd")} != modules:
            raise ValueError("Missing or incompatible Windows accelerators.")
        metadata = native.read(info + "WHEEL")
        if f"Tag: {tag}" not in metadata.decode().splitlines() or b"Root-Is-Purelib: false" not in metadata:
            raise ValueError("Unexpected platform wheel metadata.")
        def sources(archive):
            return {n: archive.read(n) for n in archive.namelist() if n.endswith((".c", ".cpp", ".h"))}
        inputs = sources(client)
        if not {"agentfem/_hex_native.c", "agentfem/_hill_surface.cpp"} <= inputs.keys() or inputs != sources(native):
            raise ValueError("Native sources differ from the accepted build. Rebuild the shared pack.")
        output = Path(tmp) / name
        with WheelFile(output, mode="w") as target:
            for path in client.namelist():
                if path.endswith((".pyd", ".so")):
                    raise ValueError("Expected a pure Python candidate.")
                if path != info + "RECORD":
                    target.writestr(path, metadata if path == info + "WHEEL" else client.read(path))
            for path in sorted(modules):
                target.writestr(path, native.read(path))
        return name, output.read_bytes()


def prepare(archive: Path, digest: str, destination: Path, *, seed=None, bootstrap=None, wheel=None,
            accelerated=False):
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
        for signature, form in manifest["forms"].items():
            name = form["module"] + runtime["extension"]
            kind = "expressions" if signature.startswith("expression:") else "forms"
            if not re.fullmatch(rf"libffcx_{kind}_[0-9a-f]+\.cp3\d+-win_amd64\.pyd", name):
                raise ValueError("Invalid module name.")
            member = "forms-v1/" + name
            if sha(source.read(member)) != form["sha256"]:
                raise ValueError("Form digest mismatch.")
            if member not in files:
                files.append(member)
        payload = {name: source.read(name) for name in files}
        if accelerated:
            if wheel is None or wheel.name != wheels[0] or not wheel.name.endswith("-py3-none-any.whl"):
                raise ValueError("Expected a matching pure Python candidate wheel.")
            binaries = [n for n in source.namelist() if n.startswith("accelerated/") and n.endswith(".whl")]
            if len(binaries) != 1:
                raise ValueError("Expected one accelerated wheel in the shared build.")
            name, data = accelerated_candidate(wheel, source.read(binaries[0]), runtime["extension"])
            if binaries[0] != "accelerated/" + name:
                raise ValueError("Accelerated wheel version or ABI mismatch.")
            del payload[wheels[0]]
            payload[name] = data
    if wheel is not None and not accelerated:
        # CI overlays only the checked-out pure Python client. The ABI lock,
        # native modules and all bootstrap hashes remain owned by the same build.
        if wheel.name != wheels[0] or not wheel.name.endswith("-py3-none-any.whl"):
            raise ValueError("Expected a matching pure Python candidate wheel.")
        payload[wheel.name] = wheel.read_bytes()
    if bootstrap is not None:
        binary = bootstrap.read_bytes()
        if sha(binary) != FLAT_BOOTSTRAP:
            raise ValueError("Unexpected bootstrap digest.")
        payload["bootstrap.tar.bz2"] = binary
    if accelerated:
        # Keep the numerical build unchanged. These serial solver binaries
        # are pinned for the exact Windows Python ABI of the candidate kit.
        if runtime["extension"] != ".cp313-win_amd64.pyd":
            raise ValueError("The serial LU lock requires Windows x64 CPython 3.13.")
        additions = Path(__file__).with_name("serial-lu.txt").read_bytes()
        payload["win-64.txt"] = payload["win-64.txt"].rstrip() + b"\n" + additions
    locked = runtime_lock(payload["win-64.txt"])
    if seed is not None:
        # Packaging may include original archives missing on a lagging mirror.
        # Never substitute another build or resolve dependencies on the user host.
        for path in seed.iterdir():
            expected = locked.get(path.name)
            if not expected or not path.is_file() or path.is_symlink():
                raise ValueError("Unexpected offline package.")
            data = path.read_bytes()
            check_archive(data, expected)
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
    parser.add_argument("--bootstrap", type=Path, required=True, help="Pinned flat-cache bootstrap archive.")
    parser.add_argument("--wheel", type=Path, help="Matching pure Python wheel built from this checkout.")
    parser.add_argument("--accelerated", action="store_true", help="Require a matching native wheel from the same build.")
    args = parser.parse_args()
    prepare(args.archive, args.sha256, args.destination, seed=args.seed, bootstrap=args.bootstrap, wheel=args.wheel,
            accelerated=args.accelerated)
