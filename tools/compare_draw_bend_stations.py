# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare accepted checkpoints and corresponding tool wrenches; never run a solver."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np


def read_station(root, station, log=None):
    path = root / f"stroke-{station:g}"
    meta = json.loads((path / "shell.json").read_text())
    with np.load(path / "tools.npz") as tools:
        wrench = tools.get("tool_wrench_x_z_my")
        if wrench is None or log is not None:
            transcript = log or root.with_name(root.name+".log")
            if not transcript.is_file():
                raise ValueError(f"Legacy checkpoint has no complete tool wrenches; supply its solve log: {path}")
            lines = [line for line in transcript.read_text().splitlines() if line.startswith(f"punch {station:g} mm ")]
            if len(lines) != 1:
                raise ValueError(f"Expected one accepted station {station} in the log for {root}.")
            logged = np.asarray(ast.literal_eval(lines[0].split("[Fx,Fz,My] ")[1].split(" support")[0]))
            if wrench is not None:
                np.testing.assert_allclose(wrench,logged,rtol=0.,atol=1e-10)
            wrench = logged
        if wrench.shape != (3,3) or not np.isfinite(wrench).all():
            raise ValueError(f"Invalid tool wrenches at {path}.")
        if float(tools["time"]) != meta["time"] or tools["last_down"][1] != station:
            raise ValueError(f"Inconsistent tool and section checkpoint at {path}.")
        np.testing.assert_allclose(wrench[:,1],tools["last_load"],rtol=0,atol=1e-10)
        work = tools["work"]
    with np.load(path / meta["section"]["path"]) as section:
        keys = section["cell_keys"]
        layers = [[section[f"layer_{i}_{name}"] for i in range(5)] for name in
                  ("equivalent_plastic_strain","plastic_deformation_gradient")]
    return (meta["path_identity"],meta["time"]),keys,wrench,work,layers


def compare(reference,candidate,station,reference_log=None):
    a,b = read_station(reference,station,reference_log),read_station(candidate,station)
    if a[0] != b[0]:
        raise ValueError("The checkpoints have different load identities or times.")
    np.testing.assert_array_equal(a[1],b[1])
    def error(x,y,limit):
        np.testing.assert_allclose(x,y,rtol=0,atol=limit,equal_nan=False)
        return float(np.max(np.abs(x-y)))
    for w in (a[2],b[2]):
        error(w[2,1],-175.,1e-5)
    return dict(mm=station,holder_N=-b[2][2,1],force_N=error(a[2][:,:2],b[2][:,:2],2e-5),
                moment_Nmm=error(a[2][:,2],b[2][:,2],.002),work_Nmm=error(a[3],b[3],1e-5),
                layer_errors=[[error(x,y,1e-8) for x,y in zip(u,v,strict=True)]
                              for u,v in zip(a[4],b[4],strict=True)])


def compare_project_station(reference, run, station):
    """Compare saved layers, work and pressure load across project and legacy formats."""
    old = reference / f"stroke-{station:g}"
    new = run / "forming/states" / old.name
    a, b = (json.loads((p/"shell.json").read_text()) for p in (old, new))
    with (np.load(old / "tools.npz") as tools,
          np.load(old / a["section"]["path"]) as x,
          np.load(new / b["section"]["path"]) as y):
        np.testing.assert_allclose([a["time"], b["time"], tools["time"].item()],
                                   17+8*station, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(tools["last_down"][1], station, atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(x["cell_keys"], y["cell_keys"])
        current = b["tool_travels"]
        load = -current["holder"]["planar_force"][1]
        np.testing.assert_allclose([load, -tools["last_load"][2]], 175., atol=1.e-5, rtol=0.)
        work = [current[k]["work"] for k in ("die", "punch", "holder")]
        np.testing.assert_allclose(work, tools["work"], atol=1.e-5, rtol=0., equal_nan=False)
        layers = {}
        for variable in ("equivalent_plastic_strain", "plastic_deformation_gradient"):
            errors = []
            for layer in range(5):
                key = f"layer_{layer}_{variable}"
                before, after = x[key], y[key]
                np.testing.assert_allclose(before, after, atol=1.e-8, rtol=0., equal_nan=False)
                errors.append(float(np.max(np.abs(after-before))))
            layers[variable] = errors
        return dict(mm=station, holder_N=load, work_Nmm=float(np.max(abs(work-tools["work"]))),
                    layer_errors=layers)


def compare_released_project(reference,run,*,log,profile):
    """Compare two physical edges by material station, not noisy floating-point y order."""
    from agentfem.benchmarks._draw_bend_wall import benchmark_gate,measures
    def error(x,y,limit):
        np.testing.assert_allclose(x,y,rtol=0.,atol=limit,equal_nan=False)
        return float(np.max(np.abs(x-y)))
    _,cell_keys,wrenches,work,layers = read_station(reference,70.,log)
    state=run/"forming/states/stroke-70"
    s=json.loads((state/"shell.json").read_text())
    r=json.loads((run/"result.json").read_text())
    tools=r["metadata"]["forming_tool_resultants"]
    actual=np.asarray([[tools[k]["force"][0],tools[k]["force"][2],tools[k]["moment"][1]]
                      for k in ("die","punch","holder")])
    assert abs(actual[-1,1]+175.)<=1.e-5
    actual_work=[s["tool_travels"][k]["work"] for k in ("die","punch","holder")]
    report=dict(force_N=error(actual[:,:2],wrenches[:,:2],2.e-5),
        moment_Nmm=error(actual[:,2],wrenches[:,2],.002),work_Nmm=error(actual_work,work,1.e-5),
        holder_N=-actual[-1,1],frames=r["metadata"]["field_output"]["frame_count"])
    with np.load(state/s["section"]["path"]) as values:
        np.testing.assert_array_equal(values["cell_keys"],cell_keys)
        report["layer_errors"]=[[error(values[f"layer_{i}_{name}"],v,1.e-8) for i,v in enumerate(rows)]
            for name,rows in zip(("equivalent_plastic_strain","plastic_deformation_gradient"),layers,strict=True)]
    old,new=[np.genfromtxt(p,delimiter=",",names=True) for p in
             (profile,run/"forming/released-profile.csv")]
    def edges(table):
        return [np.sort(table[np.isclose(table["reference_y"],y)],order="reference_x") for y in (0.,5.)]
    maxima=[]
    for a,b in zip(edges(old),edges(new),strict=True):
        error(a["reference_x"],b["reference_x"],1.e-9)
        maxima.extend(error(a[k],b[k],1.e-5) for k in ("x","z"))
    report["max_profile_error_mm"]=max(maxima)
    frozen,current=measures(old),measures(new)
    report["right_flange_deg"]=current["edge_5"]["outer_flange_deg"]
    report["flange_difference_deg"]=error(report["right_flange_deg"],frozen["edge_5"]["outer_flange_deg"],1.e-5)
    report.update(benchmark_gate(current))
    if not report["right_flange_in_experimental_envelope"]:
        raise ValueError("Unloaded flange outside the frozen comparison interval.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path,help="Checkpoint directory beside its .log file.")
    parser.add_argument("candidate",type=Path)
    parser.add_argument("stations",type=float,nargs="+")
    parser.add_argument("--reference-log",type=Path,help="Reference solve log if named separately.")
    parser.add_argument("--project",action="store_true",help="Candidate is an ordinary project run directory.")
    args = parser.parse_args()
    for station in args.stations:
        report = (compare_project_station(args.reference,args.candidate,station) if args.project
                  else compare(args.reference,args.candidate,station,args.reference_log))
        print(json.dumps(report))
