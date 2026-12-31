# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Common increment control for history-dependent shell assemblies."""
import numpy as np


class ShellLoadPath:
    """An assembly supplies state, accepted_time and a trial solve."""

    def _display_fields(self, state):
        """Shared reference-geometry displacement and cell rotation buffers."""
        from dolfinx import fem
        if not hasattr(self, "_display_kinematics"):
            self._display_kinematics = tuple(fem.Function(
                fem.functionspace(state.function_space.mesh, (family, degree, (3,))), name=name)
                for family, degree, name in (("Lagrange", 1, "U"), ("DG", 0, "UR_CELL")))
        for i, field in enumerate(self._display_kinematics):
            field.interpolate(state.sub(i))
        return self._display_kinematics

    def solve_load_path(self, external_work, bcs, *, coefficient, amplitude,
                        incrementation, duration, options, accepted=None, time_controls=(),
                        increment_solver=None):
        """Advance a scalar load on an existing shell without rebuilding its history.

        The amplitude is evaluated at the normalized stage coordinate (0 to 1).
        The material receives the elapsed time on the assembly clock. A callback
        sees only accepted increments; it may checkpoint or publish a frame.
        """
        from ..steps import AutomaticIncrementation, FixedIncrementation
        from ..diagnostics import ComputationalFailure
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a positive finite stage duration.")
        adaptive = isinstance(incrementation, AutomaticIncrementation)
        if not adaptive and not isinstance(incrementation, FixedIncrementation):
            raise TypeError("Use steps.fixed, steps.at or steps.automatic for a shell load path.")
        if adaptive and incrementation.maximum_inelastic_increment is not None:
            raise ValueError("Shell load paths do not yet measure the inelastic increment limit.")
        start = self.accepted_time
        points = None if adaptive else iter(incrementation.load_factors)
        # For an increment-indexed path, n * (i / n) can depend on where
        # the run was split. Keep physical controls on the same exact ticks;
        # never round a user-supplied nonuniform or adaptive schedule.
        unit_ticks = (
            not adaptive and duration == incrementation.increments
            and all(f == i / incrementation.increments
                    for i, f in enumerate(incrementation.load_factors, 1))
        )
        size = incrementation.initial if adaptive else None
        fraction = 0.
        committed_count = cuts = 0
        previous_increment = None
        while fraction < 1.:
            if adaptive and committed_count >= incrementation.max_increments:
                raise RuntimeError("Shell load path exhausted the accepted increment budget.")
            end = min(1.,fraction+size) if adaptive else next(points)
            if (adaptive and 1.-end <= 1.e-12) or (not adaptive and end == incrementation.load_factors[-1]):
                end = 1.
            value = float(amplitude(end))
            if not np.isfinite(value):
                raise ValueError("Shell load amplitude must be finite.")
            old_value = float(coefficient.value)
            old = self.state.x.array.copy() if adaptive else None
            time = start + (committed_count + 1 if unit_ticks else duration * end)
            controls = [(c,float(c.value),float(history(time))) for c,history in time_controls]
            if any(not np.isfinite(new) for _,_,new in controls):
                raise ValueError("Prescribed shell tool motion must be finite.")
            coefficient.value = value
            for c,_,new in controls:
                c.value = new
            try:
                if previous_increment is not None:
                    delta, previous_size = previous_increment
                    self.state.x.array[:] = old + delta*((end-fraction)/previous_size)
                    self.state.x.scatter_forward()
                solve = self.solve_increment if increment_solver is None else increment_solver
                iterations = solve(external_work,bcs,time=time,
                                                  dt=time-self.accepted_time,options=options)
            except (Exception, KeyboardInterrupt) as exc:
                coefficient.value = old_value
                for c,previous,_ in controls:
                    c.value = previous
                if old is not None:
                    self.state.x.array[:] = old
                    self.state.x.scatter_forward()
                if not (adaptive and isinstance(exc, ComputationalFailure)
                        and exc.diagnostic["code"] in {"AF-SHELL-NONLINEAR-DIVERGENCE",
                                                       "AF-SHELL-MATERIAL-RETURN",
                                                       "AF-SHELL-AMBIGUOUS-PROJECTION",
                                                       "AF-TOOL-LINE-SEARCH","AF-TOOL-ITERATION-LIMIT",
                                                       "AF-TOOL-SINGULAR","AF-TOOL-PREDICTOR"}):
                    raise
                size = incrementation.after_failure(end-fraction)
                cuts += 1
                if size < incrementation.minimum or cuts > incrementation.max_cutbacks:
                    raise
                continue
            if adaptive:
                previous_increment = self.state.x.array-old,end-fraction
                size = incrementation.after_convergence(end-fraction,iterations)
            fraction = end
            committed_count += 1
            cuts = 0
            if accepted is not None:
                accepted(self,fraction)
        return committed_count
