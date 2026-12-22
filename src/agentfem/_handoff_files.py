# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit inventories for trusted project transfers. Never sweep the workspace."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tomllib
import unicodedata

from .project import PROJECT_FILENAME, ProjectConfig, RUN_SCHEMA, _record_target
from .provenance import _file_digest, _verify_record, content_fingerprint
from ._series_artifacts import frame_file_count, frame_files
from ._checkpoint_payloads import companions
from ._viewer_files import ResultDirectory, SUFFIXES

try:
    from ntpath import isreserved as _reserved
except ImportError:  # Python 3.11–3.12
    from pathlib import PureWindowsPath

    def _reserved(name):
        return PureWindowsPath(name).is_reserved()


def relative(name):
    """One on-wire spelling, valid on the source and destination."""
    if not isinstance(name, str) or "\\" in name or name.startswith("~"):
        raise ValueError(f"AFM-HANDOFF-PATH: expected relative POSIX path: {name!r}")
    for part in name.split("/"):
        if (not part or part.endswith((" ", ".")) or _reserved(part)
                or any(c in '<>:"|?*' or ord(c) < 32 for c in part)):
            raise ValueError(f"AFM-HANDOFF-PATH: nonportable component in {name!r}")
    return Path(name)


def local(root, name):
    path = root / relative(name)
    if path.resolve() != path:
        raise ValueError(f"AFM-HANDOFF-LINK: {name}")
    return path


def _key(name):
    return unicodedata.normalize("NFC", name).casefold()


def portable_names(names):
    seen = {}
    unique = set(names)
    file_keys = {_key(name) for name in unique}
    for name in sorted(unique):
        for part in relative(name).parents:
            if part != Path("."):
                parent = part.as_posix()
                if _key(parent) in file_keys or seen.setdefault(_key(parent), parent) != parent:
                    raise ValueError(f"AFM-HANDOFF-COLLISION: {name}")
        if seen.setdefault(_key(name), name) != name:
            raise ValueError(f"AFM-HANDOFF-COLLISION: {name}")
    return sorted(unique)


def _files(root, names):
    for name in portable_names(names):
        path = local(root, name)
        if not path.is_file():
            raise ValueError(f"AFM-HANDOFF-FILE: missing or ambiguous {name}")
        yield name, path


def inputs(root, assets=(), arguments=(), *, check_runtime=True):
    """Plan without importing the case or contacting a target."""
    root = Path(root).resolve(strict=True)
    config = local(root, PROJECT_FILENAME)
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    entry = data.get("project", {}).get("entrypoint", "case.py")
    output = data.get("run", {}).get("output_directory", "outputs")
    local(root, output)
    project = ProjectConfig.load(root)
    relative(project.name)
    errors = project.check() if check_runtime else ()
    if errors:
        raise ValueError("AFM-HANDOFF-PROJECT: " + "; ".join(errors))
    if isinstance(assets, str):
        raise ValueError("AFM-HANDOFF-INPUT: expected a sequence of names or arguments")
    files = {}
    for name, path in _files(root, [PROJECT_FILENAME, entry, *assets]):
        parts = [p.casefold() for p in relative(name).parts]
        if (parts[0] == "outputs" or _key(name).startswith(_key(output) + "/")
                or _key(name) == _key(output) or _key(output).startswith(_key(name) + "/")
                or any(p.startswith(".") or p in {"__pycache__", "venv", "node_modules"}
                       for p in parts)
                or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".pyc"}
                or parts[-1] in {"id_rsa", "id_ed25519", "credentials", "credentials.json"}):
            raise ValueError(f"AFM-HANDOFF-INPUT: excluded file {name}")
        files[name] = {"size": path.stat().st_size, "sha256": _file_digest(path)}
    return with_arguments({"project": project.name, "files": files,
                           "extensions": list(project.extensions)}, arguments)


def with_arguments(plan, arguments):
    if isinstance(arguments, str):
        raise ValueError("AFM-HANDOFF-INPUT: expected a sequence of arguments")
    arguments = list(arguments)
    if not all(isinstance(arg, str) and "\x00" not in arg for arg in arguments):
        raise ValueError("AFM-HANDOFF-INPUT: invalid case arguments")
    files = plan["files"]
    spec = {"project": plan["project"], "files": files, "arguments": arguments,
            "extensions": plan["extensions"]}
    return {**spec, "digest": content_fingerprint(spec),
            "input_bytes": sum(f["size"] for f in files.values())}


def free_space(directory):
    directory = directory.absolute()
    if not directory.anchor or not Path(directory.anchor).exists():
        raise ValueError("AFM-HANDOFF-SPACE: target drive not available")
    while not directory.exists():
        directory = directory.parent
    return shutil.disk_usage(directory).free


def require_space(directory, size):
    free = free_space(directory)
    if size > free:
        raise ValueError(f"AFM-HANDOFF-SPACE: need {size} bytes, have {free}")


def copy_files(source, destination, names):
    for name, path in _files(source, names):
        target = local(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def providers(required):
    """Capture declared distribution versions without importing provider code."""
    if not required:
        return {}
    from .extensions import discover_extensions
    installed = discover_extensions()
    result = {}
    for name in sorted(set(required)):
        choices = [d for d in installed if d.name == name]
        if len(choices) != 1 or not choices[0].distribution_version or not choices[0].distribution:
            raise ValueError(f"AFM-HANDOFF-PROVIDER: expected one versioned extension: {name}")
        result[name] = [choices[0].distribution, choices[0].distribution_version]
    return result


def checkpoint_files(root, artifact):
    """Select by sealed artifact key only, never a caller-supplied filesystem path."""
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    name = result["artifacts"].get(artifact)
    if not name:
        raise ValueError("AFM-HANDOFF-CHECKPOINT: no such artifact")
    path = local(root, name)
    if path.suffix == ".json":
        members = companions(path)
        if members:
            return name, {name, *((path.parent / k).relative_to(root).as_posix() for k in members)}
    elif path.suffix == ".npz" and any(
            item["path"] == name for item in result.get("checkpoint_records", ())):
        return name, {name}
    raise ValueError("AFM-HANDOFF-CHECKPOINT: expected a registered restart")


class _PublishedFiles(ResultDirectory):
    """A local viewer may open loose files. A transferred result cannot."""

    def __init__(self, root, names):
        super().__init__(root)
        self.names = names

    def resolve(self, name):
        path = super().resolve(name)
        if path.relative_to(self.root).as_posix() not in self.names:
            raise ValueError("AFM-HANDOFF-RECORD: unregistered result companion")
        return path


def result_files(root, receipt, *, digests=None, allow_partial=False):
    """Bind both records to this run before following any result references."""
    execution = root / "execution.json"
    manifest = root / "result.json"
    names = {"execution.json", "result.json"}
    for name in names:
        local(root, name)
    record = json.loads(execution.read_text(encoding="utf-8"))
    result = json.loads(manifest.read_text(encoding="utf-8"))
    metadata = result.get("metadata", {})
    run_id, project = receipt["run_id"], receipt["project"]
    lock = receipt.get("runtime_lock")
    if lock and result.get("runtime", {}).get("fingerprint") != lock:
        raise ValueError("AFM-HANDOFF-RUNTIME: published runtime differs from requested lock")
    for name, expected in receipt.get("providers", {}).items():
        for item in (record, metadata.get("run", {})):
            found = [[d.get("distribution"), d.get("distribution_version")]
                     for d in item.get("extensions", ()) if d.get("name") == name]
            if found != [expected]:
                raise ValueError(f"AFM-HANDOFF-PROVIDER: published extension differs: {name}")
    if (record.get("schema") != RUN_SCHEMA or not record.get("structured_result")
            or record.get("status") != "completed"
            or _record_target(execution, record, "result_manifest") != manifest
            or result.get("schema") != "agentfem.simulation-result"
            or not (result.get("status") == "completed" or allow_partial and result.get("status") == "partial")
            or any(item.get("run_id") != run_id or item.get("project") != project
                   for item in (record, metadata.get("run", {})))):
        raise ValueError("AFM-HANDOFF-IDENTITY: expected a matching structured run")
    for key, name in result.get("artifacts", {}).items():
        path = local(root, name)
        count = frame_file_count(metadata)
        if key == "process_arrays" and count is not None:
            names.update(p.relative_to(root).as_posix() for p in frame_files(path, count))
        else:
            names.add(name)
    descriptors = [path for _, path in _files(root, names) if path.suffix == ".json"
                   and path not in (execution, manifest)]
    if not _verify_record(manifest, result).verified:
        raise ValueError("AFM-HANDOFF-SEAL: result integrity check failed")
    for path in descriptors:
        for member, digest in companions(path).items():
            name = (path.parent / member).relative_to(root).as_posix()
            names.add(name)
            if digests is not None:
                digests[name] = digest
    size = sum(path.stat().st_size for _, path in _files(root, names))
    if digests is not None:
        # Reuse only verified regular-file hashes. A series seal covers the
        # ordered directory as a whole, not its individual members.
        for artifact in result["provenance_seal"]["artifacts"]:
            if "layout" not in artifact:
                digests[artifact["path"]] = artifact["sha256"]
    viewer = _PublishedFiles(root, names)
    for name in names:
        if Path(name).suffix.lower() in SUFFIXES:
            viewer.result(name)
    return names, size
