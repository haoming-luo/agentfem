# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Proportional reference loading on a history-bearing shell section."""

import json
import math

import ufl
from dolfinx import fem

from . import amplitudes, constraints, loads, solvers, steps
from .boundary_models import ShellProfileContact


class ShellLoadStep:
    def __init__(self, model, request):
        shell = request.target
        if (model.domain is not shell.section.domain or len(model.materials) != 1
                or model.materials[0].item is not shell.section.material
                or model.materials[0].region is not None):
            raise ValueError("Shell step requires its assembly's mesh and whole-domain material.")
        if (model.eigenstrains or model.study.assumption != "shell"
                or any(not isinstance(b,ShellProfileContact) for b in model.boundary_models)):
            raise ValueError("Expected shell reference loads, fixed constraints and supported profile contact.")
        if any(request.option(key) is not None for key in ("K", "F")):
            raise ValueError("Shell load steps assemble registered loads and section stiffness.")
        selected = request.option("constraints")
        assets = tuple(constraints.constraint_assets(model.constraints if selected is None else selected))
        if any(not isinstance(a, constraints.DirichletConstraint) for a in assets):
            raise TypeError("Shell load step supports fixed Dirichlet constraints only.")
        self.bcs = [a.bc for a in assets]
        # DOLFINx boundary conditions expose the underlying C++ subspace.
        if any(not shell.state.function_space._cpp_object.contains(bc.function_space) for bc in self.bcs):
            raise ValueError("Shell constraints must act on this shell's degrees of freedom.")
        self.amplitude = amplitudes.as_amplitude(request.option("amplitude"))
        self.incrementation = steps.normalize(request.option("incrementation"))
        self.duration = float(request.option("duration"))
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Expected positive finite shell stage duration.")
        opts = request.option("solver_options") or solvers.NonlinearSolverOptions()
        if not isinstance(opts, solvers.NonlinearSolverOptions):
            raise TypeError("Shell step requires NonlinearSolverOptions.")
        self.options = opts.petsc_options()
        # Inspect the convergence reason in the assembly: an ordinary divergent
        # SNES must take the typed cutback path, not escape as a PETSc exception.
        self.options["snes_error_if_not_converged"] = False
        test = ufl.TestFunction(shell.state.function_space)
        translation, _ = ufl.split(test)
        terms = []
        for load in model.loads:
            if isinstance(load, loads.BodyLoad):
                if (load.value.ufl_shape != (3,) or load.measure.integral_type() != "cell"
                        or load.measure.ufl_domain() not in (None, model.domain.ufl_domain())
                        or any(d != model.domain.ufl_domain() for d in ufl.domain.extract_domains(load.value))):
                    raise ValueError("Shell distributed loads require three force components per reference mesh area.")
                if shell._reference_position is not None:
                    raise NotImplementedError("Shell area loading requires the physical surface measure, not chart area.")
                terms.append(load.form(translation))
                continue
            if not isinstance(load, (loads.ShellEdgeMoment, loads.BoundaryLoad)):
                raise TypeError("Expected a shell edge moment, edge traction or distributed reference-area load.")
            if getattr(load.location, "domain", None) is not model.domain:
                raise ValueError("Shell edge load belongs to a different mesh or has no edge location.")
            if isinstance(load, loads.BoundaryLoad) and (
                    load.measure.integral_type() != "exterior_facet" or load.value.ufl_shape != (3,)):
                raise ValueError("Shell edge tractions require a boundary measure and three global components.")
            terms.append(load.form(test if isinstance(load, loads.ShellEdgeMoment) else translation))
        if not terms and not model.boundary_models:
            raise ValueError("Activate a shell load or profile contact.")
        self.shell = shell
        self.name = request.option("name") or "shell_load"
        self.load_names = tuple(load.name for load in model.loads)
        self.scale = fem.Constant(model.domain, float(self.amplitude(0.)))
        contributions = [self.scale * term for term in terms]
        self.time_controls = []
        self.contacts = {}
        self._force_tool = None
        for boundary in model.boundary_models:
            if boundary.name in self.contacts:
                raise ValueError("Give each active shell contact a distinct name.")
            if shell._reference_position is not None:
                raise NotImplementedError("Shell profile contact requires a flat reference surface measure.")
            schedule = boundary.body.motion_schedule
            motion = (0.,0.)
            if schedule is not None:
                factor = fem.Constant(model.domain,float(schedule.factor_at(shell.accepted_time)))
                self.time_controls.append((factor,schedule.factor_at))
                motion = tuple(d*factor for d in schedule.motion.translation)
            control = boundary.force_control
            if control is not None:
                if self._force_tool is not None or model.domain.comm.size != 1:
                    raise ValueError("Joint tool equilibrium supports one force-controlled tool on one MPI rank.")
                if not isinstance(self.incrementation,steps.FixedIncrementation):
                    raise ValueError("Use fixed increments for a force-controlled shell tool.")
                travel = fem.Constant(model.domain,float(control.initial_travel))
                motion = tuple(d*travel for d in control.direction)
            face = shell.face_position(signed_offset=boundary.signed_offset)
            frame = boundary.frame(face,translation=motion)
            pressure = boundary.law.pressure(frame.gap)
            measure = ufl.Measure("dx",domain=model.domain,metadata={"quadrature_degree":4})
            variation = ufl.derivative(face,shell.state,test)
            contributions.append(ufl.dot(pressure*frame.normal,variation)*measure)
            self.contacts[boundary.name] = (frame,pressure,measure)
            if control is not None:
                i,j = boundary.axes
                axis_normal = control.direction[0]*frame.normal[i]+control.direction[1]*frame.normal[j]
                key = json.dumps((boundary.body.scientific_identity,boundary.axes,control.direction,
                                  boundary.signed_offset))
                self._force_tool = (control,travel,pressure*axis_normal*measure,boundary.name,key)
        self.work = sum(contributions)

    def summary(self):
        return {"name": self.name, "kind": "plastic_shell_load",
                "loads": self.load_names, "boundaries":tuple(self.contacts), "duration": self.duration,
                "amplitude": self.amplitude.summary(), "incrementation": self.incrementation.summary()}

    @property
    def tool_travel(self):
        """Travel along the force axis. Read in an accepted callback or after solve."""
        return None if self._force_tool is None else float(self._force_tool[1].value)

    def solve(self, *, accepted=None):
        def solve_tool(work,bcs,*,time,dt,options):
            control, travel, reaction, name, key = self._force_tool
            old = self.shell._tool_travels.get(name)
            if old is not None:
                if old["frame"] != key:
                    raise ValueError("Cannot reuse tool travel on a different profile or travel axis.")
                travel.value = old["travel"]
            iterations,_ = self.shell.solve_coupled_tool_increment(work,bcs,travel=travel,
                reaction=reaction,target=control.target(time),bracket=control.travel_bounds,
                force_atol=control.force_atol,time=time,dt=dt,options=options)
            self.shell._tool_travels[name] = {"frame":key,"travel":float(travel.value)}
            return iterations
        self.shell.solve_load_path(self.work, self.bcs, coefficient=self.scale,
            amplitude=self.amplitude, incrementation=self.incrementation, duration=self.duration,
            options=self.options, accepted=accepted, time_controls=self.time_controls,
            increment_solver=solve_tool if self._force_tool is not None else None)
        return self.shell.state
