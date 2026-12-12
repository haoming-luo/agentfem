# SPDX-License-Identifier: Apache-2.0
"""Time accepted shell increments in an ordinary project, without editing case.py.

Run this development tool with the intended AgentFEM environment. Pass the
entry point and the project's own arguments; outputs still go to a new run.
Use --profile to measure constitutive subcalls separately. Nested times must
not be added. Whole-process wall time also includes output and startup.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--capture",type=Path,help="New directory for serial accepted-state comparisons (outside step timing).")
    parser.add_argument("case",type=Path)
    parser.add_argument("args",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.capture:
        args.capture.mkdir(exist_ok=False,parents=True)
    path=args.case.resolve(strict=True)
    from agentfem.operators._shell_contact_state import ShellFaceEquilibrium
    elapsed=[]
    times={}
    advance=ShellFaceEquilibrium.advance

    def timed_advance(self,*a,**kw):
        t=perf_counter()
        times.clear()
        it=advance(self,*a,**kw)
        record=dict(accepted_time=kw["time"],seconds=perf_counter()-t,newton_iterations=it,**times)
        elapsed.append(record)
        if args.capture:
            import numpy as np
            if self.shell.section.domain.comm.size != 1:
                raise ValueError("This timing capture compares serial projects only.")
            arrays = {"shell":self.shell.state.x.array}
            for name in sorted(self.contacts):
                if hasattr(self,"contact_resultant"):  # also measure the baseline wheel
                    wrench = self.contact_resultant(name)
                else:
                    from agentfem._step_plastic_shell import _accepted_face_resultant
                    wrench = _accepted_face_resultant(self,name)
                arrays[name+"_force"] = wrench.force
                arrays[name+"_moment"] = wrench.moment
                if name in self._work_probes:
                    arrays[name+"_work"] = self.contact_work(name)
            for i,layer in enumerate(self.shell.section.layers):
                for name,field in layer.committed.items():
                    arrays[f"SP{i+1}_{name}"] = field.values
            np.savez(args.capture/f"step-{len(elapsed):04d}.npz",**arrays)
        print("accepted shell increment",json.dumps(record),flush=True)
        return it

    with ExitStack() as stack:
        stack.enter_context(patch.object(ShellFaceEquilibrium,"advance",timed_advance))
        if args.profile:
            from agentfem.constitutive import _hill48_points as hill
            from agentfem.operators._plastic_shell import PlasticShellAssembly
            for obj,key in ((hill,"_plastic_return"),(hill,"_plastic_tangent"),(PlasticShellAssembly,"refresh")):
                def timed(*a,fn=getattr(obj,key),name=key,**kw):
                    t=perf_counter()
                    try:
                        return fn(*a,**kw)
                    finally:
                        times[name]=times.get(name,0.)+perf_counter()-t
                stack.enter_context(patch.object(obj,key,timed))
        stack.enter_context(patch.object(sys,"argv",[str(path),*args.args]))
        stack.enter_context(patch.object(sys,"path",[str(path.parent),*sys.path]))
        t=perf_counter()
        runpy.run_path(str(path),run_name="__main__")
        print("project elapsed",json.dumps(dict(seconds=perf_counter()-t,accepted=len(elapsed))))


if __name__=="__main__":
    main()
