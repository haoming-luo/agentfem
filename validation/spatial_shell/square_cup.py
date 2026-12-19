# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit the complete accepted path independently of the model and controller."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np

# Metals 12 (2022), 52, Table 1, experimental extrema, mm.
EXPERIMENT = {"Dx": (26.75, 29.60), "Dy": (26.75, 29.58), "Dd": (14.60, 16.31)}
STAGES = {"seat": 1., "draw15": 16., "draw40": 41.}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gauges(x, u):
    points = [[75., 0., 0.], [0., 75., 0.], [75., 75., 0.]]
    match = np.linalg.norm(x[None, :, :] - np.array(points)[:, None, :], axis=2) < 1.e-7
    require((match.sum(1) == 1).all(), "Expected two edge gauges and one corner")
    return np.asarray(points), u[match.argmax(1)]


def measure(x, u):
    _, (a, b, corner) = gauges(x, u)
    return dict(Dx=float(-a[0]), Dy=float(-b[1]), Dd=float(-sum(corner[:2])/np.sqrt(2.)))


def compare(draw):
    return {k: dict(value=v, experiment=EXPERIMENT[k], inside=bool(lo <= v <= hi),
                    distance_mm=max(lo-v, v-hi, 0.))
            for k,v in draw.items() for lo,hi in [EXPERIMENT[k]]}


def histories(root):
    rows = []
    for stage,end in STAGES.items():
        folder = root / stage
        meta = json.loads((folder/"tools.json").read_text())
        require(meta["force_on"] == "shell" and set(meta["tools"]) == {"punch","holder","die"},
                "Wrong contact tools or force convention")
        segment = list(map(json.loads, (folder/"history.jsonl").read_text().splitlines()))
        require(segment and segment[-1]["time"] == end, f"Incomplete {stage}")
        rows.extend(segment)
    return rows


def balance(rows):
    require(rows[0]["time"] == 0. and rows[0]["initial"], "Missing initial frame")
    t = np.array([r["time"] for r in rows])
    require((np.diff(t)>0).all() and [r["increment"] for r in rows] == list(range(len(t))),
            "Missing or repeated increment")
    def series(name, get):
        return np.array([get(row["tools"][name]) for row in rows[1:]])
    for name in ("punch","holder","die"):
        pose = series(name, lambda r:r["translation"])
        np.testing.assert_allclose(pose[:,:2], 0., atol=1.e-12)
        if name != "holder":
            np.testing.assert_allclose(pose[:,2], 0. if name=="die" else -np.maximum(t[1:]-1.,0.), atol=1.e-10)
        else:
            require(np.isfinite(pose).all() and np.ptp(pose[:,2]) > 1.e-6,"Inactive holder")
        work = series(name, lambda r:r["friction_dissipation"])
        require(np.isfinite(work).all() and (np.diff(work)>=-1.e-7).all() and work[-1]>0.,
                f"{name}: expected cumulative frictional dissipation")
    names = ("punch", "holder", "die")
    punch, holder, die = [series(k, lambda r:r["resultant"]["force"][2]) for k in names]
    gap = max(float(series(k, lambda r:r["max_penetration"]).max()) for k in names)
    residual = float(abs(punch+holder+die).max())
    error = float(abs(holder + 4150.*np.minimum(1.,t[1:])).max())
    require(error <= .01 and residual <= .011, "Quarter holder force or vertical balance failed")
    require(0. < gap < .078, "Penetration outside development limit (10% of gauge)")
    return dict(frames=len(t), quarter_balance_N=residual, quarter_holder_error_N=error,
                peak_punch_kN=float(-.004*punch.min()), max_penetration_mm=gap)


def audit(root, *, raw=False):
    rows = histories(root)
    report = balance(rows)
    times = [float(t.attrib["Value"]) for t in ElementTree.parse(root/"results.xdmf").findall(".//Time")]
    np.testing.assert_allclose(times,[r["time"] for r in rows], rtol=0., atol=1.e-10)
    with h5py.File(root/"results.h5") as f:
        x = f["Mesh/ReferenceGeometry"][:]
        cells = len(f["Mesh/Topology"])
        require(len(f["Frames"]) == len(times), "Tool and sheet frame counts differ")
        for time,key in zip(times,sorted(f["Frames"]),strict=True):
            frame = f["Frames"][key]
            require(abs(frame.attrs["coordinate"]-time)<1.e-10,"Unmatched sheet frame")
            u = frame["Point/U"][:]
            ep = np.array([frame[f"Cell/equivalent_plastic_strain_SP{i}"][:] for i in range(1,6)])
            require(u.shape==x.shape and np.isfinite(u).all() and ep.shape==(5,cells)
                    and np.isfinite(ep).all() and ep.min()>=-1.e-12, "Invalid displacement or layer history")
        require(ep.max()>0., "No plasticity")
        draw = measure(x,u)
    if not raw:
        data = json.loads((root/"result.json").read_text())
        require(data["status"]=="completed","Expected completed result")
        quantities = {q["name"]:q["value"] for q in data["quantity_records"] if q["unit"]=="mm"}
        for k,v in draw.items():
            np.testing.assert_allclose(quantities[k],v,rtol=0.,atol=1.e-8)
        for key in STAGES:
            require(all(f"{key}_tool_{suffix}" in data["artifacts"] for suffix in ("definitions", "history")),
                    "Missing published tool artifact")
    return dict(**report, quarter_cells=cells, stroke_mm=40., draw_in_mm=compare(draw))


def check_restart(root, restart):
    """Compare every post-checkpoint state with a fresh installed process."""
    def segment(folder):
        return list(map(json.loads, (folder/"draw40/history.jsonl").read_text().splitlines()))

    reference, replay = segment(root), segment(restart)
    require(reference and replay and len(reference)==len(replay), "Restart interval changed")
    with h5py.File(root/"results.h5") as a, h5py.File(restart/"results.h5") as b:
        require(len(b["Frames"])==len(replay), "Restart frame count changed")
        for attr in ("Topology", "ReferenceGeometry"):
            np.testing.assert_array_equal(a["Mesh"][attr][:],b["Mesh"][attr][:])
        for src,dst,left,right in zip(sorted(a["Frames"])[-len(replay):],sorted(b["Frames"]),
                                      reference,replay,strict=True):
            require(left==right, f"Tool records differ at {src}")
            f,g = a["Frames"][src],b["Frames"][dst]
            require(f.attrs["coordinate"]==g.attrs["coordinate"]==left["time"],"Restart frame time changed")
            for group in ("Point","Cell"):
                require(set(f[group]) == set(g[group]),"Restart field names changed")
                for key in f[group]:
                    np.testing.assert_array_equal(f[group][key][:],g[group][key][:],err_msg=f"{src}/{key}")
    return len(replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--require-experiment",action="store_true")
    parser.add_argument("--restart",type=Path)
    args = parser.parse_args()
    report = audit(args.run)
    if args.restart:
        report["identical_restart_frames"] = check_restart(args.run,args.restart)
    print(json.dumps(report,indent=2,allow_nan=False))
    if args.require_experiment and not all(v["inside"] for v in report["draw_in_mm"].values()):
        raise SystemExit("Outside experimental envelope")
