# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local result selection restricted to an explicitly selected directory."""

from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

SUFFIXES = frozenset({".xdmf", ".xmf", ".vtu", ".vtk", ".pvd"})


def result_browser_root(requested):
    """A file opens its containing project, or just its folder if standalone."""
    requested = Path(requested).expanduser().resolve(strict=True)
    if requested.is_dir():
        return requested
    for parent in requested.parents:
        if (parent / "agentfem.toml").is_file():
            return parent
    return requested.parent


class ResultDirectory:
    """A local browser scope, not a network file-serving endpoint.

    Read trusted simulation output only. This checks XML companion paths;
    it is not a sandbox for malicious VTK/HDF5 files or native readers.
    """

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Select a result directory.")

    def resolve(self, name):
        path = (self.root / name).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("Select a file inside the opened result directory.")
        return path

    def entries(self, directory="."):
        current = self.resolve(directory)
        if not current.is_dir():
            raise ValueError("Select a result directory.")
        entries = []
        for child in sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold())):
            if child.name.startswith("."):
                continue
            try:
                resolved = self.resolve(child)
            except (OSError, ValueError):
                continue
            if resolved.is_dir() or resolved.suffix.lower() in SUFFIXES:
                entries.append({"title": child.name,
                                "value": str(child.relative_to(self.root)),
                                "directory": resolved.is_dir()})
            if len(entries) >= 1000:
                raise ValueError("This folder has too many entries; open a more specific result directory.")
        return entries

    def projects(self):
        """Discover only the selected root and its immediate children."""
        from agentfem.project import ProjectConfig

        items = []
        candidates = [self.root] + [self.resolve(item["value"])
                                  for item in self.entries() if item["directory"]]
        for candidate in candidates:
            config = candidate / "agentfem.toml"
            if not config.is_file():
                continue
            try:
                project = ProjectConfig.load(self.resolve(config))
                if not project.output_directory.is_relative_to(candidate):
                    continue
            except (ValueError, OSError, TypeError):
                continue
            items.append({"title": project.name,
                          "value": str(candidate.relative_to(self.root))})
        counts = Counter(item["title"] for item in items)
        for item in items:
            if counts[item["title"]] > 1:
                item["title"] += " · " + item["value"]
        return items

    def runs(self, project):
        """Use the project's configured output directory, without loading code."""
        from agentfem.project import ProjectConfig

        root = self.resolve(project)
        config = ProjectConfig.load(self.resolve(root / "agentfem.toml"))
        if not config.output_directory.is_relative_to(root):
            raise ValueError("Project output directory must remain inside its project.")
        if not config.output_directory.exists():
            return []
        return [{"title": Path(item["value"]).name, "value": item["value"]}
                for item in self.entries(config.output_directory) if item["directory"]]

    def result(self, name):
        return self._selection(name, include_notice=False)[0]

    def selection(self, name):
        """Resolve fields plus an optional notice from this exact manifest."""
        return self._selection(name, include_notice=True)

    def _selection(self, name, *, include_notice):
        path = self.resolve(name)
        scope = self
        record = None
        if path.name == "result.json" and path.is_file():
            from ._project_records import load_record
            from ._result_menu import visualization_path

            record, _ = load_record(path, require_result=True)
            if record.get("status") != "completed":
                raise ValueError("Select a completed result or a saved field file.")
            selected = visualization_path(record, path)
            if not selected:
                raise ValueError("No primary visualization recorded. Select a field file.")
            # Even if the project is open, a moved manifest cannot choose
            # another run. Validate its companions under the normal rules.
            target = self.resolve(selected)
            if not target.is_relative_to(path.parent):
                raise ValueError("Choose a visualization inside this run directory.")
            scope = ResultDirectory(path.parent)
            path = target
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            raise ValueError("Select XDMF, VTU, VTK or PVD output.")
        pending, seen = [path], set()
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            if len(seen) > 10000:
                raise ValueError("Result index has too many referenced files.")
            if source.suffix.lower() not in {".xdmf", ".xmf", ".pvd", ".pvtu"}:
                continue
            document = ET.parse(source)
            suffix = source.suffix.lower()
            if suffix == ".pvtu":
                root = document.getroot()
                if root.get("type") != "PUnstructuredGrid" or not root.findall("./PUnstructuredGrid/Piece"):
                    raise ValueError("Expected a parallel unstructured grid with VTU pieces.")
            for node in document.iter():
                tag = node.tag.rsplit("}", 1)[-1]
                reference = None
                if tag == "DataItem" and node.get("Format", "XML").upper() in {"HDF", "BINARY"}:
                    reference = (node.text or "").strip()
                    if node.get("Format", "XML").upper() == "HDF":
                        reference = reference.rsplit(":", 1)[0]
                elif tag == "DataSet" and suffix == ".pvd":
                    reference = node.get("file")
                    if not reference or Path(reference).suffix.lower() not in {".vtu", ".pvtu"}:
                        raise ValueError("PVD frames must be local VTU or PVTU files.")
                elif tag == "Piece" and suffix == ".pvtu":
                    reference = node.get("Source")
                    if not reference or Path(reference).suffix.lower() != ".vtu":
                        raise ValueError("Parallel frame pieces must be local VTU files.")
                elif tag == "include":
                    pointer = "xpointer(/Xdmf/Domain/Grid[@GridType='Uniform'][1]/*[self::Topology or self::Geometry])"
                    if node.get("href") or node.get("xpointer") != pointer:
                        raise ValueError("External XML includes are not supported; select a self-contained result index.")
                if reference is not None:
                    companion = scope.resolve(source.parent / reference)
                    if not companion.is_file():
                        raise ValueError("Result companion is not a file.")
                    if suffix in {".pvd", ".pvtu"} and companion.suffix.lower() != Path(reference).suffix.lower():
                        raise ValueError("VTK companion and target file types must match.")
                    pending.append(companion)
        if record is not None:
            from .provenance import _check_registered_files

            _check_registered_files(record, scope.root, seen)
        notice = ""
        if record is not None and include_notice:
            from ._result_menu import field_run_brief, format_field_run

            notice = "\n".join(format_field_run(field_run_brief(record.get("metadata") or {})))
        return path, notice


class ViewerDownloads:
    """Expose only selected, completed exports through the session's HTTP root."""

    def __init__(self, root):
        from tempfile import TemporaryDirectory

        self.root = Path(root)
        self.check_root()
        self._session = TemporaryDirectory(prefix="agentfem-downloads-")
        self.directory = self._session.name

    def check_root(self):
        if self.root.is_symlink() or (self.root.exists() and not self.root.is_dir()):
            raise ValueError("The viewer export directory must be a directory, not a symlink.")

    def publish(self, folder):
        from shutil import copyfile

        self.check_root()
        if folder.parent != self.root or folder.is_symlink() or not folder.is_dir():
            raise ValueError("Select a local export.")
        target = Path(self.directory) / folder.name
        target.mkdir(exist_ok=True)
        for name in ("view.json", "figure.png", "animation.mp4"):
            source = folder / name
            link = target / name
            if source.is_symlink():
                raise ValueError("Export files must not be symlinks.")
            if source.is_file() and not link.exists():
                try:
                    link.hardlink_to(source)
                except OSError:  # Different volumes or read-only media.
                    copyfile(source, link)
        return f"viewer-exports/{folder.name}/"

    def forget(self, folder):
        (Path(self.directory) / folder.name / "view.json").unlink(missing_ok=True)

    def close(self, **_):
        self._session.cleanup()
