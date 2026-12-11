# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in diagnostic instrumentation for the frozen Hill48 benchmark."""
from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch


class DrawBendProfile(ExitStack):
    points = 0
    seconds = 0.

    def attach(self, shell, law):
        batch, solve = law.update_batch, shell.solve_increment

        def material(request):
            start = perf_counter()
            try:
                return batch(request)
            finally:
                self.points += request.point_count
                self.seconds += perf_counter()-start

        def sheet(*args, **kwargs):
            start, points, seconds = perf_counter(), self.points, self.seconds
            try:
                return solve(*args, **kwargs)
            finally:
                print("sheet solve",kwargs["time"],"seconds",perf_counter()-start,
                      "including material seconds",self.seconds-seconds,
                      "point calls",self.points-points,flush=True)
        self.enter_context(patch.object(law,"update_batch",material))
        self.enter_context(patch.object(shell,"solve_increment",sheet))

    @contextmanager
    def joint(self, law):
        from ffcx.codegeneration import jit
        from scipy import optimize
        from agentfem.constitutive import _hill48, _hill48_points

        points,seconds = self.points,self.seconds
        with ExitStack() as stack:
            times = {}
            for obj, attr, key in (
                (jit,"_compile_objects","jit"), (_hill48_points,"_plastic_return","_plastic_return"),
                (_hill48_points,"_plastic_tangent","_plastic_tangent"), (law,"update","update"),
                (optimize,"least_squares","least_squares"), (_hill48,"_hill_partials","_hill_partials"),
            ):
                times[key] = 0.
                def timed(*args, _fn=getattr(obj,attr), _key=key, **kwargs):
                    start = perf_counter()
                    try:
                        return _fn(*args,**kwargs)
                    finally:
                        label = "scalar_tangent" if _key=="_hill_partials" and kwargs.get("with_stress") else _key
                        times[label] = times.get(label,0.)+perf_counter()-start
                stack.enter_context(patch.object(obj,attr,timed))
            yield times
        times.update(points=self.points-points,provider=self.seconds-seconds)
