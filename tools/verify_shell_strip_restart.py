"""Read XDMF as a viewer would and compare every resumed station to the full run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def verify(full, resumed):
    ref, run = (pv.get_reader(p/"results.xdmf") for p in (full, resumed))
    meta, other = (json.loads((p/"section-points.json").read_text()) for p in (full,resumed))
    assert meta["fields"] == other["fields"]
    assert ref.time_values == meta["times"] == list(range(15))
    assert run.time_values == other["times"] == list(range(10,15))
    errors = {}
    for t in run.time_values:
        grids = []
        for reader in (ref,run):
            reader.set_active_time_value(t)
            grid = reader.read()
            grids.append(grid.combine() if isinstance(grid,pv.MultiBlock) else grid)
        a,b = grids
        np.testing.assert_array_equal(a.points,b.points)
        np.testing.assert_array_equal(a.cells,b.cells)
        for name in ("U","UR_CELL",*meta["fields"]):
            x,y = (g.point_data[name] if name=="U" else g.cell_data[name] for g in grids)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10)
            errors[name] = max(errors.get(name,0.),float(np.max(abs(x-y))))
    peaks = {name:float(np.max(a.cell_data[name])) for name in meta["fields"]}
    assert len(peaks)==5 and max(peaks.values())>1e-5 and np.ptp(list(peaks.values()))>1e-5
    return {"compared_times":run.time_values,"max_absolute_errors":errors,"unloaded_layer_maxima":peaks}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full",type=Path)
    p.add_argument("resumed",type=Path)
    print(json.dumps(verify(**vars(p.parse_args())),indent=2))
