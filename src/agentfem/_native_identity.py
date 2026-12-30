# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check installed binaries before extension initialization, not per increment."""
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, PathFinder
from pathlib import Path
import sys

_NAMES = frozenset("agentfem." + name for name in (
    "_hex_native", "_hill_surface", "_body_pipeline", "_q1_native", "_plane_triangle"))


def _verify(prefix, package, version, path):
    import hashlib
    import json

    files = list((prefix / "conda-meta").glob(f"{package}-[0-9]*.json"))
    if len(files) != 1:
        raise ImportError(f"Expected one Conda record for {package} under {prefix}, found {len(files)}")
    record = json.loads(files[0].read_bytes())
    if record["name"] != package or (version and record["version"] != version):
        raise ImportError(f"Conda identity mismatch for {package} {version}: {files[0]}")
    relative = path.relative_to(prefix).as_posix()
    entries = [item for item in record["paths_data"]["paths"] if item["_path"] == relative]
    if len(entries) != 1:
        raise ImportError(f"File not uniquely owned by Conda package {package}: {path}")
    item = entries[0]
    digest = item.get("sha256_in_prefix")
    if not digest and not item.get("prefix_placeholder"):
        digest = item.get("sha256")
    if not digest or digest != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ImportError(f"Missing or mismatched installed SHA-256: {path}")


def _gmp_origin(path):
    """Resolve a GMP symbol through Q1 itself, without searching for another library."""
    import ctypes as ct
    import os

    process = ct.CDLL(None)
    library = ct.CDLL(str(path))
    info = (ct.c_void_p * 4)()  # Dl_info: filename, base, symbol name, symbol address

    def origin(handle):
        if not process.dladdr(handle.__gmpq_init, info) or not info[0]:
            raise ImportError(f"Cannot locate GMP for {path}")
        return Path(os.fsdecode(ct.string_at(info[0]))).resolve(strict=True)

    linked = origin(library)
    # ELF global symbols can preempt the dependency selected by the loader.
    if sys.platform.startswith("linux") and hasattr(process, "__gmpq_init"):
        other = origin(process)
        if other != linked:
            raise ImportError(f"Conflicting GMP providers: {other} and {linked}")
    return linked


class _Guard:
    def __init__(self, root, prefix, version):
        self.root, self.prefix, self.version = root, prefix, version
        self.details = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _NAMES:
            return None
        details = self.details[fullname] = {"identity": "rejected"}
        try:
            spec = PathFinder.find_spec(fullname, path)
            if spec is None:
                raise ModuleNotFoundError(f"Missing managed extension {fullname}", name=fullname)
            details["path"] = spec.origin
            if not isinstance(spec.loader, ExtensionFileLoader):
                raise ImportError(f"Not a binary extension: {spec.origin}")
            binary = Path(spec.origin)
            stem = fullname.rsplit(".", 1)[1]
            candidates = [self.root / (stem + suffix) for suffix in EXTENSION_SUFFIXES]
            found = [p for p in candidates if p.is_file()]
            if binary.is_symlink() or found != [binary.parent.resolve(strict=True) / binary.name]:
                details["candidates"] = list(map(str, found))
                raise ImportError(f"Conflicting or redirected extensions for {fullname}: {details['candidates']}")
            binary = found[0]
            _verify(self.prefix, "agentfem", self.version, binary)
            if stem == "_q1_native":
                gmp = _gmp_origin(binary)
                details["gmp_path"] = str(gmp)
                if gmp.parent != self.prefix / "lib":
                    raise ImportError(f"GMP outside the active Conda environment: {gmp}")
                _verify(self.prefix, "gmp", None, gmp)
            details["identity"] = "verified"
            return spec
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ImportError(f"Cannot verify {fullname}: {exc}") from exc


def install(version):
    # Reloading the package must not add a second finder.
    for current in sys.meta_path:
        if isinstance(current, _Guard):
            return current
    guard = _Guard(Path(__file__).resolve().parent, Path(sys.prefix).resolve(), version)
    sys.meta_path.insert(0, guard)
    return guard
