# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect a saved physical shell and its translating tools without a solver."""

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .inspection import _read, deform_visualization_frame


def _vector(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected three finite tool coordinates.")
    return v


def _surface(info, position, arrays):
    """Keep analytic surfaces exact, including unbounded cylinders."""
    surface = info["definition"]["body"]["surface"].copy()
    delta = _vector(position)
    key = info.get("geometry_key")
    if key is not None:
        if arrays is None:
            raise ValueError("Missing indexed tool geometry.")
        points = arrays[f"{key}_vertices"]
        triangles = arrays[f"{key}_triangles"]
        ids = arrays[f"{key}_facet_ids"]
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or triangles.ndim != 2 or triangles.shape[1] != 3
                or triangles.dtype.kind not in "iu" or not len(triangles)
                or triangles.min() < 0 or triangles.max() >= len(points)
                or ids.shape != (len(triangles),)):
            raise ValueError("Invalid tool vertices, facets or labels.")
        surface.update(vertices=points+delta, triangles=triangles, facet_ids=ids)
    else:
        origin = {"rigid_sphere_surface": "center", "rigid_cylinder_surface": "axis_point",
                  "rigid_plane_surface": "point"}.get(surface["kind"])
        if not origin:
            raise ValueError("Unsupported analytical tool. Inspect the saved definition directly.")
        surface[origin] = (_vector(surface[origin])+delta).tolist()
    return surface


def _at_time(path, times, coordinate):
    selected = None
    previous = -1
    indices = {t: i for i, t in enumerate(times)}
    last_index = -1
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            index = indices.get(row["time"])
            if (index is None or index <= last_index or row["increment"] <= previous):
                raise ValueError("Tool history does not match the saved sheet clock.")
            if row["time"] == coordinate:
                selected = row
            previous, last_index = row["increment"], index
    if selected is None:
        raise ValueError("No tool record at that sheet time. Check the stage prefix.")
    return selected


def read_shell_scene(run, *, frame=-1, prefix=""):
    """Read one accepted shell frame and the matching tool state from a trusted run.

    Pass a published directory or result.json. For separate stages use the
    same prefix as AcceptedFields.with_tools. The returned dict contains the
    deformed PyVista sheet (U already applied once), the saved history row
    and a mapping of tool names to surfaces in world coordinates. No
    interpolation. This verifies the stored files, not the mechanics.
    """
    from .._project_records import load_record
    from ..provenance import read_verified_manifest

    saved, manifest = load_record(run, require_result=True)
    record = read_verified_manifest(manifest, expected_seal=saved.get("provenance_seal", {}).get("seal_id"))
    artifacts = record["artifacts"]

    def artifact(key):
        filename = artifacts.get(key)
        if not filename or Path(filename).is_absolute():
            raise ValueError(f"Expected a local {key} artifact.")
        path = (manifest.parent / filename).resolve(strict=True)
        if not path.is_relative_to(manifest.parent):
            raise ValueError(f"Expected a local {key} artifact.")
        return path

    info = json.loads(artifact(prefix+"tool_definitions").read_text(encoding="utf-8"))
    if (info.get("schema") != "agentfem.spatial-tool-history.v1"
            or info["force_on"] != "shell" or info["coordinate"] != "shell.accepted_time"):
        raise ValueError("Expected a shell tool history with forces on the sheet.")
    output = record["metadata"]["field_output"]
    if output["geometry"] != "reference":
        raise ValueError("Tool inspection requires a reference mesh and physical displacement.")
    grid, times, index = _read(artifact("fields_xdmf"), frame)
    if list(times) != output["frame_times"]:
        raise ValueError("Sheet frame times differ from the result record.")
    row = _at_time(artifact(prefix+"tool_history"), times, times[index])
    if row["tools"].keys() != info["tools"].keys():
        raise ValueError("Tools differ between definition and history.")
    key = prefix+"tool_geometry"
    with (np.load(artifact(key), allow_pickle=False) if key in artifacts else nullcontext()) as data:
        surfaces = {name: _surface(tool, row["tools"][name]["translation"], data)
                    for name, tool in info["tools"].items()}
    return dict(sheet=deform_visualization_frame(grid, "U", reference_geometry=True),
                frame=index, history=row, surfaces=surfaces, force_on=info["force_on"],
                moment_origin=info["moment_origin"], run_id=record["metadata"].get("run", {}).get("run_id"))
