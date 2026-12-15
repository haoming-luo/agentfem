# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Files belonging to a published, numbered response series; never glob a directory."""
from collections.abc import Mapping


def frame_file_count(metadata):
    series = metadata.get("visualization") if isinstance(metadata, Mapping) else None
    if not isinstance(series, Mapping):
        return None
    if series.get("kind") == "accepted_time_series" and series.get("storage") == "frame_files":
        count = series.get("frame_count")
        return count if type(count) is int and count > 0 else 0
    return None


def frame_files(directory, count):
    # Frame numbers are output ordinals, not physical increments.
    yield directory / "mesh.h5"
    for i in range(count):
        yield directory / f"frame-{i:04d}.h5"
