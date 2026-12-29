# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run with pvpython and the published run directory. No GUI required."""

from pathlib import Path
import sys
import json
from paraview.simple import OpenDataFile, WarpByVector, Delete

root = Path(sys.argv[1]).resolve()
states = [json.loads(line) for line in (root / "tools/history.jsonl").read_text().splitlines()]
reader = OpenDataFile(str(root / "results.xdmf"))
times = reader.TimestepValues
assert list(times) == [row["time"] for row in states]
warp = WarpByVector(Input=reader, Vectors=["POINTS", "U"], ScaleFactor=1.0)
for time in times:
    warp.UpdatePipeline(time=time)
    assert warp.GetDataInformation().GetNumberOfCells() > 0
    if time in (0.0, 1.0, 2.0) or abs(time - 1.1875) < 1.0e-10:
        print(float(time), warp.GetDataInformation().GetBounds())
contacts = OpenDataFile(str(root / "peak/accepted_contact_points.vtp"))
contacts.UpdatePipeline()
assert contacts.GetDataInformation().GetNumberOfPoints() > 0
print("Playback steps:", len(times), "contact samples:", contacts.GetDataInformation().GetNumberOfPoints())
for source in (contacts, warp, reader):
    Delete(source)
