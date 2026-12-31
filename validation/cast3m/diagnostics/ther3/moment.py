# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit the unsplit ther3 heat balance without changing its acceptance tests."""
import json

import numpy as np

from validation.portability.thermal_reference import probe, surface, volume


def balance(load, temperature, power, *, surf=False):
    """Test with z, including jumps between triangular and quadrilateral traces."""
    t = np.asarray(temperature)
    if t.shape != (28,) or not np.isfinite(t).all() or not np.isfinite(power):
        raise ValueError("Expected 28 finite temperatures and a finite base power.")
    # Both horizontal split faces have area 1.5 m². The triangle pair
    # weights the two diagonal nodes by 1/3 instead of the quad's 1/4.
    # The lower cell owns the triangles at z=2, the upper one at z=4.
    # The vertical interface has zero z normal.
    d = t[[[8, 9, 10, 11], [14, 15, 16, 17], [18, 19, 20, 21]]] @ [1, -1, -1, 1]
    jump = (d[0] - d[1]) / 24
    top = surface().sum(1) @ t / 3
    skin = surface(surf=surf).sum(1) @ t / 3
    np.testing.assert_allclose(skin - top, -d[2]/24 if surf else 0., rtol=0., atol=1.e-9)

    # Integrals of q and z*q for nodal extension: heated layer, CUB8, PYR5s.
    if load == "source":
        expected, moment = 12 + 3 + 2.25, 60 + 10 + 7.75
    else:
        expected = {"flux": 60., "convection": 3 * 15 * (200 - skin)}[load]
        moment = 6 * expected
    np.testing.assert_allclose(power, expected, rtol=0., atol=1.e-9, err_msg="base power")
    np.testing.assert_allclose(top - 10., moment / (3 * 100) + jump,
                               rtol=0., atol=1.e-9, err_msg="first moment")
    return dict(removal_W=power, moment_Wm=moment, volume_top_C=top, skin_C=skin,
                jump_K=jump, F4_minus_top_K=t[20]-top, F4_C=t[20])


def audit(directory):
    """Read one archived unsplit run. SURF is an independent skin reconstruction."""
    record = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    watts = {q["name"]: q["value"] for q in record["quantity_records"] if q["unit"] == "W"}
    data = {name: np.loadtxt(directory / f"{name}.csv", delimiter=",", skiprows=1)
            for name in ("convection", "flux", "source")}
    points = data["source"][:, :3]
    # None of the three loads touches the six prescribed nodes. The run
    # exports heat removed (-sum R), not the signed support residual.
    K, _ = volume(points)
    reports = {}
    for name, ref, _ in probe(points, "full"):
        table = data[name]
        np.testing.assert_allclose(table, np.column_stack((points, ref)), rtol=0., atol=1.e-9)
        power = watts[name + "_power"]
        reaction = (K[:6] @ table[:, 3]).sum()
        np.testing.assert_allclose(reaction, -power, rtol=0., atol=1.e-9, err_msg="base reaction")
        reports[name] = dict(balance(name, table[:, 3], power), reaction_W=reaction)
    name, ref, row = next(probe(points, "full", surf=True))
    reports["SURF_convection"] = balance(name, ref, row["power_W"], surf=True)
    return reports


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Unsplit ther3 run with result.json and three CSVs")
    print(json.dumps(audit(parser.parse_args().directory), indent=2, allow_nan=False))
