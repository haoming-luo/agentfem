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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path,help="Checkpoint directory beside its .log file.")
    parser.add_argument("candidate",type=Path)
    parser.add_argument("stations",type=float,nargs="+")
    parser.add_argument("--reference-log",type=Path,help="Reference solve log if named separately.")
    args = parser.parse_args()
    for station in args.stations:
        print(json.dumps(compare(args.reference,args.candidate,station,args.reference_log)))
