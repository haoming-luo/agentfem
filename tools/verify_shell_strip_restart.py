"""Read XDMF as a viewer would and compare every resumed station to the full run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def verify(full, resumed, *, peak=None):
    ref, run = (pv.get_reader(p/"results.xdmf") for p in (full, resumed))
    meta, other = (json.loads((p/"section-points.json").read_text()) for p in (full,resumed))
    assert meta["fields"] == other["fields"]
    assert ref.time_values == meta["times"] == list(range(15))
    assert run.time_values == other["times"] == list(range(10,15))
    sources = [run]
    if peak is not None:
        first = pv.get_reader(peak/"results.xdmf")
        first_meta = json.loads((peak/"section-points.json").read_text())
        assert first_meta["fields"] == meta["fields"]
        assert first.time_values == first_meta["times"] == list(range(11))
        sources.insert(0,first)
    errors = {}
    for reader_under_test,t in ((source,time) for source in sources for time in source.time_values):
        grids = []
        for reader in (ref,reader_under_test):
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
    return {"compared_times":sorted({time for source in sources for time in source.time_values}),
            "max_absolute_errors":errors,"unloaded_layer_maxima":peaks}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full",type=Path)
    p.add_argument("resumed",type=Path)
    p.add_argument("--peak",type=Path,help="Also compare all pre-interruption frames.")
    print(json.dumps(verify(**vars(p.parse_args())),indent=2))
