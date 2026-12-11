# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Shell contact histories, keyed by boundary rather than registration order."""
import json
import math

import numpy as np
import ufl
from dolfinx import fem

from .. import loads, steps

from ..boundary_models._profile_contact import _ProfileFrictionHistory


class ShellContactHistory:
    def __init__(self, domain):
        self.domain = domain
        self.rows = {}

    def bind(self,name,identity):
        if name not in self.rows:
            self.rows[name] = identity,_ProfileFrictionHistory(self.domain)
        key,history = self.rows[name]
        if key != identity:
            raise ValueError(f"Friction history on {name!r} belongs to a different tool or law.")
        return history

    def save(self,path,generation):
        from .. import checkpointing as cp
        records = {}
        for i,(name,(identity,history)) in enumerate(sorted(self.rows.items())):
            dest = path.with_name(f"{path.stem}.{generation}.shear{i}.npz")
            history.state.save(dest)
            if self.domain.comm.rank==0:
                records[name] = dict(identity=identity,file=cp.checkpoint_file_record(dest))
        return records

    def read(self,path,records):
        """Read and validate into temporary histories; existing UFL bindings stay live."""
        from .. import checkpointing as cp
        if records and self.domain.comm.size != 1:
            raise ValueError("Shell profile friction recovery requires one MPI rank.")
        pending = ShellContactHistory(self.domain)
        for name,row in records.items():
            identity = row["identity"]
            if name in self.rows and self.rows[name][0]!=identity:
                raise ValueError(f"Friction history on {name!r} has a different identity.")
            history = pending.bind(name,identity)
            history.state.load(cp.validate_checkpoint_record(path.parent,row["file"]))
            if not np.isfinite(history.state.committed["shear"].values).all():
                raise ValueError(f"Nonfinite friction history on {name!r}.")
        return pending

    def restore(self,pending):
        for name,(identity,history) in pending.rows.items():
            self.bind(name,identity).state.restore(history.state.snapshot())
        self.release_except(pending.rows)

    def release_except(self,active):
        for name,(_,history) in self.rows.items():
            if name not in active:
                field = history.state.committed["shear"]
                history.state.restore({"shear":np.zeros(field.point_count)})

class ShellFaceEquilibrium:
    """Bind contact virtual work once, advance shear only at accepted equilibria."""

    def __init__(self,shell,boundaries,test,incrementation):
        self.shell = shell
        domain = shell.section.domain
        contributions = []
        self.time_controls = []
        self.contacts = {}
        self._force_tool = None
        self._friction = {}
        self._previous = None
        self._face_tractions = {}
        self._last_accepted_time = None
        self._prescribed_axes = {}
        for boundary in boundaries:
            if boundary.name in self.contacts:
                raise ValueError("Give each active shell contact a distinct name.")
            if shell._reference_position is not None:
                raise NotImplementedError("Shell profile contact requires a flat reference surface measure.")
            schedule = boundary.body.motion_schedule
            motion = (0.,0.)
            if schedule is not None:
                factor = fem.Constant(domain,float(schedule.factor_at(shell.accepted_time)))
                self.time_controls.append((factor,schedule.factor_at))
                motion = tuple(d*factor for d in schedule.motion.translation)
                length = math.hypot(*schedule.motion.translation)
                if length:
                    axis = tuple(float(d/length) for d in schedule.motion.translation)
                    self._prescribed_axes[boundary.name] = (
                        self._axis_key(boundary,axis),axis,length,schedule)
            control = boundary.force_control
            if control is not None:
                if self._force_tool is not None or domain.comm.size != 1:
                    raise ValueError("Joint tool equilibrium supports one force-controlled tool on one MPI rank.")
                if not isinstance(incrementation,steps.FixedIncrementation):
                    raise ValueError("Use fixed increments for a force-controlled shell tool.")
                travel = fem.Constant(domain,float(control.initial_travel))
                motion = tuple(d*travel for d in control.direction)
            face = shell.face_position(signed_offset=boundary.signed_offset)
            frame = boundary.frame(face,translation=motion)
            pressure = boundary.law.pressure(frame.gap)
            measure = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":4})
            variation = ufl.derivative(face,shell.state,test)
            traction = pressure*frame.normal
            if boundary.friction is not None:
                if domain.comm.size != 1:
                    raise ValueError("Shell profile friction requires one MPI rank.")
                if self._previous is None:
                    self._previous = shell._accepted_state.copy()
                old_face = ufl.replace(face,{shell.state:self._previous})
                i,j = boundary.axes
                # Signed tangent follows the tool; the trial uses relative
                # motion since the last accepted state, including face rotation.
                old_motion = fem.Constant(domain,np.zeros(2))
                delta = [0.,0.,0.]
                delta[i],delta[j] = motion[0]-old_motion[0],motion[1]-old_motion[1]
                key = json.dumps((boundary.axes,boundary.signed_offset,boundary.body.surface.summary(),
                                  boundary.law.summary(),boundary.friction.summary()),sort_keys=True)
                history = shell._contact_history.bind(boundary.name,key)
                traction,_,eval_shear = history.bind(boundary.friction,frame,pressure,
                    face-old_face-ufl.as_vector(delta))
                self._friction[boundary.name] = (history,eval_shear,old_motion,schedule,control)
            accepted_traction = pressure*frame.normal
            if boundary.friction is not None:
                accepted_traction -= history.state.committed["shear"].function*frame.tangent
            self._face_tractions[boundary.name] = (face,accepted_traction,boundary.signed_offset,measure)
            contributions.append(ufl.dot(traction,variation)*measure)
            self.contacts[boundary.name] = (frame,pressure,measure)
            if control is not None:
                i,j = boundary.axes
                axis_force = control.direction[0]*traction[i]+control.direction[1]*traction[j]
                key = self._axis_key(boundary,control.direction)
                self._legacy_axis_key = json.dumps((boundary.body.scientific_identity,boundary.axes,
                                                    control.direction,boundary.signed_offset))
                self._force_tool = (control,travel,axis_force*measure,boundary.name,key)
        self.work = sum(contributions)

    @staticmethod
    def _axis_key(boundary,axis):
        # The location and direction identify travel; switching how it is
        # controlled does not move the tool, or erase its friction history.
        return json.dumps((boundary.body.surface.summary(),boundary.axes,axis,
                           boundary.signed_offset),sort_keys=True)

    @property
    def tool_travel(self):
        """Travel along the force axis. Read in an accepted callback or after solve."""
        return None if self._force_tool is None else float(self._force_tool[1].value)

    def _accepted_face(self,name):
        if self._last_accepted_time!=self.shell.accepted_time:
            raise ValueError("Read face loads from the step that accepted the current state.")
        return self._face_tractions[name]

    def contact_resultant(self,name,*,about=(0.,0.,0.)):
        """Global force and moment on the sheet about a fixed physical point."""
        from ..results.quantities import ForceMomentResultant,integral
        face,traction,_,measure = self._accepted_face(name)
        origin = np.asarray(about,dtype=float)
        if origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError("Expected a finite three-component moment origin.")
        moment = ufl.cross(face-ufl.as_vector(origin.tolist()),traction)
        comm = self.shell.section.domain.comm
        def integrate(expr):
            return integral(expr,measure=measure,comm=comm)
        return ForceMomentResultant(integrate(traction),integrate(moment),origin,
                                    integrate(ufl.as_ufl(1.)),"shell_profile_reference_area")

    def frozen_contact_load(self,name):
        """Snapshot the accepted tool traction for a subsequent tool-removal step."""
        from ..constitutive.quadrature import QuadratureField,_QuadratureExpressionEvaluator
        _,traction,offset,measure = self._accepted_face(name)
        domain = self.shell.section.domain
        field = QuadratureField.create(domain,name="frozen_traction",degree=4,value_shape=(3,))
        evaluator = _QuadratureExpressionEvaluator.create(traction,field,value_shape=(3,))
        field.assign(evaluator.evaluate())
        return loads.shell_face_traction(field.function,signed_offset=offset,domain=domain,
                                         measure=measure,name=f"Release {name}")

    def _solve_tool(self,work,bcs,*,time,dt,options):
        control, travel, reaction, name, key = self._force_tool
        old = self.shell._tool_travels.get(name)
        if old is not None:
            if old["frame"] not in (key,self._legacy_axis_key):
                raise ValueError("Cannot reuse tool travel on a different profile or travel axis.")
            travel.value = old["travel"]
        iterations,_ = self.shell.solve_coupled_tool_increment(work,bcs,travel=travel,
            reaction=reaction,target=control.target(time),bracket=control.travel_bounds,
            force_atol=control.force_atol,time=time,dt=dt,options=options)
        self.shell._tool_travels[name] = {"frame":key,"travel":float(travel.value)}
        return iterations
    def _prepare_shear(self):
        for history,evaluator,*_ in self._friction.values():
            values = evaluator.evaluate()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite shell face friction; increment rejected.")
            history.state.trial["shear"].assign(values)

    def advance(self,work,bcs,*,time,dt,options):
        shell = self.shell
        solve = self._solve_tool if self._force_tool is not None else shell.solve_increment
        if self._friction:
            self._previous.x.array[:] = shell._accepted_state.x.array
            for name,(_,_,old_motion,schedule,control) in self._friction.items():
                prior = shell._tool_travels.get(name,{})
                if "position" in prior:
                    old_motion.value = np.asarray(prior["position"])
                elif schedule is not None:
                    old_motion.value = np.asarray(schedule.motion.translation)*schedule.factor_at(shell.accepted_time)
                elif control is not None:
                    old_motion.value = np.asarray(control.direction)*shell._tool_travels.get(name,{}).get("travel",0.)
            shell._stage_face_history = self._prepare_shear
        try:
            iterations = solve(work,bcs,time=time,dt=dt,options=options)
        finally:
            shell._stage_face_history = None
        for history,*_ in self._friction.values():
            history.state.commit()
        for name,(key,axis,length,schedule) in self._prescribed_axes.items():
            travel = length*schedule.factor_at(time)
            shell._tool_travels[name] = dict(frame=key,travel=travel,position=[d*travel for d in axis])
        if self._force_tool is not None:
            control,travel,_,name,_ = self._force_tool
            shell._tool_travels[name]["position"] = [d*float(travel.value) for d in control.direction]
        shell._contact_history.release_except(self._friction)
        self._last_accepted_time = time
        return iterations
