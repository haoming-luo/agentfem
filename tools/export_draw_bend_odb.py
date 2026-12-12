"""abaqus python tools/export_draw_bend_odb.py FULL_STANDARD.odb EXISTING_DIR

Only for springback_std_both.inp (SI units, native one-job steps).
Write both edge profiles for the existing measure_unloaded_flange.py tool.
"""

import argparse
import csv
from pathlib import Path


def export(odb, output):
    steps = list(odb.steps.values())
    if len(steps) != 4:
        raise ValueError("Expected the four-step Standard deck, not an import job.")
    parts = [
        i
        for i in odb.rootAssembly.instances.values()
        if sum(e.type == "S4R" for e in i.elements) == 175
    ]
    if len(parts) != 1:
        raise ValueError("Could not identify one 175-element S4R blank.")
    part = parts[0]
    profiles = []
    for stage, step in enumerate(steps[-2:]):
        frame = step.frames[-1]
        if abs(frame.frameValue - step.timePeriod) > 1e-8:
            raise ValueError("Last field frame is not the end of the step.")
        vals = frame.fieldOutputs["U"].getSubset(region=part).values
        disp = {
            v.nodeLabel: (
                v.dataDouble if str(v.precision) == "DOUBLE_PRECISION" else v.data
            )
            for v in vals
        }
        if stage == 0 and abs(disp[3000][2] + 0.070) > 1e-6:
            raise ValueError("Punch displacement is not -70 mm.")
        nodes = {n.label: n.coordinates for n in part.nodes}
        rows = []
        for offset in (0, 1000):
            for label in range(1, 352, 2):
                key = label + offset
                x, y, z = nodes[key]
                u = disp[key]
                # Coordinates from single-precision ODBs may not exactly
                # equal the nominal material stations at the window edges.
                xr, yr = (label - 1) / 2, offset / 200
                if max(abs(x * 1000 - xr), abs(y * 1000 - yr), abs(z * 1000)) > 1e-4:
                    raise ValueError("Unexpected blank node coordinates.")
                rows.append((xr, yr, (x + u[0]) * 1000, (z + u[2]) * 1000))
        profiles.append(rows)
    for name, rows in zip(("abaqus-loaded.csv", "abaqus-released.csv"), profiles):
        with (output / name).open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("reference_x", "reference_y", "x", "z"))
            writer.writerows(rows)


if __name__ == "__main__":
    from odbAccess import openOdb

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("odb")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    db = openOdb(path=args.odb, readOnly=True)
    try:
        export(db, args.output)
    finally:
        db.close()
