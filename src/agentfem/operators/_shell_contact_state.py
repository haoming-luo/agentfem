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
        # Lowering a future step can allocate forms before the tool is active.
        # Only accepted, currently active histories belong in a checkpoint.
        self.active = set()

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
        for i,name in enumerate(sorted(self.active)):
            identity,history = self.rows[name]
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
        active = set(active)
        for name in self.active-active:
            _,history = self.rows[name]
            field = history.state.committed["shear"]
            history.state.restore({"shear":np.zeros(field.point_count)})
        self.active = active

def validate_shell_boundaries(boundaries):
    from ..interactions import ShellProfileContact, ShellSurfaceContact
    if any(not isinstance(b, (ShellSurfaceContact, ShellProfileContact)) for b in boundaries):
        raise ValueError("Expected shell reference loads, fixed constraints and supported shell contact.")
    if len({b.name for b in boundaries}) != len(boundaries):
        raise ValueError("Give each active shell contact a distinct name.")
    if boundaries and any(isinstance(b, ShellSurfaceContact) for b in boundaries):
        if not all(isinstance(b, ShellSurfaceContact) for b in boundaries):
            raise ValueError("Use separate stages for planar profiles and spatial shell tools.")


def shell_equilibrium(shell, boundaries, test, incrementation):
    from ..interactions import ShellSurfaceContact
    if boundaries and isinstance(boundaries[0], ShellSurfaceContact):
        from ._spatial_shell import SpatialShellEquilibrium
        return SpatialShellEquilibrium(shell, boundaries, test, incrementation)
    return ShellFaceEquilibrium(shell, boundaries, test, incrementation)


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
        self._revision = None
        self._identities = {}
        self._work_probes = {}
        self._prescribed_axes = {}
        self.profile_faces = {}
        self._frozen = []
        from dolfinx import has_petsc
        for boundary in boundaries:
            if boundary.name in self.contacts:
                raise ValueError("Give each active shell contact a distinct name.")
            if shell._reference_position is not None:
                raise NotImplementedError("Shell profile contact requires a flat reference surface measure.")
            schedule = boundary.body.motion_schedule
            self._identities[boundary.name] = json.dumps((
                boundary.axes,boundary.signed_offset,boundary.body.surface.summary(),
                boundary.law.summary() if callable(getattr(boundary.law,"summary",None)) else None,
                boundary.friction.summary() if boundary.friction else None),sort_keys=True)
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
            if not has_petsc:
                from ._profile_face import ProfileFace
                name = boundary.name
                history = shell._contact_history.bind(name, self._identities[name]) if boundary.friction else None
                item = ProfileFace(shell, boundary, test, history, factor if schedule else None)
                self.profile_faces[name] = self.contacts[name] = item
                self._face_tractions[name] = item
                contributions.append(item.work)
                if history:
                    self._friction[name] = (history, item, None, schedule, control)
                if boundary.track_work:
                    self._work_probes[name] = item
                if control:
                    key = self._axis_key(boundary, control.direction)
                    self._legacy_axis_key = json.dumps((boundary.body.scientific_identity, boundary.axes,
                                                        control.direction, boundary.signed_offset))
                    self._force_tool = (control, item.travel, item.reaction, name, key)
                continue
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
                key = self._identities[boundary.name]
                history = shell._contact_history.bind(boundary.name,key)
                traction,_,eval_shear = history.bind(boundary.friction,frame,pressure,
                    face-old_face-ufl.as_vector(delta))
                self._friction[boundary.name] = (history,eval_shear,old_motion,schedule,control)
            accepted_traction = pressure*frame.normal
            if boundary.friction is not None:
                accepted_traction -= history.state.committed["shear"].function*frame.tangent
            self._face_tractions[boundary.name] = (face,accepted_traction,boundary.signed_offset,measure)
            if boundary.track_work:
                source = factor if schedule is not None else travel if control is not None else None
                probe = _ToolWorkProbe(shell,boundary,measure,traction,accepted_traction,source)
                self._work_probes[boundary.name] = probe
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
        self._bind_checkpoint_pose()

    def _bind_checkpoint_pose(self):
        """Opening the same contact step at a checkpoint needs no dummy increment."""
        saved = self.shell._tool_travels
        if not saved or set(saved)!=set(self.contacts) or any(
                saved[n].get("identity")!=key for n,key in self._identities.items()):
            return
        for name,(_,axis,length,schedule) in self._prescribed_axes.items():
            position = np.asarray(axis)*(length*schedule.factor_at(self.shell.accepted_time))
            if not np.allclose(saved[name]["position"],position,atol=1.e-12,rtol=1.e-12):
                return
        controlled = self._force_tool[3] if self._force_tool else None
        if any(np.any(saved[n]["position"]) for n in saved.keys()-self._prescribed_axes.keys()-{controlled}):
            return
        if self._force_tool is not None:
            _,travel,_,name,key = self._force_tool
            if saved[name]["frame"]!=key:
                return
            travel.value = saved[name]["travel"]
        self._revision = self.shell._revision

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
        if self._revision!=self.shell._revision:
            raise ValueError("Read face loads from the step that accepted the current state.")
        return self._face_tractions[name]


    def frozen_contact_load(self,name):
        """Snapshot the accepted tool traction for a subsequent tool-removal step."""
        from ..constitutive.quadrature import QuadratureField,_QuadratureExpressionEvaluator
        if name in self.profile_faces:
            item = self._accepted_face(name)
            _, force = item.accepted()
            field = QuadratureField.create(self.shell.section.domain, name="frozen_traction", degree=4, value_shape=(3,))
            field.assign(force)
            return loads.shell_face_traction(field.function, signed_offset=item.pair.signed_offset,
                                             domain=self.shell.section.domain, measure=item.measure,
                                             name=f"Release {name}")
        _,traction,offset,measure = self._accepted_face(name)
        domain = self.shell.section.domain
        field = QuadratureField.create(domain,name="frozen_traction",degree=4,value_shape=(3,))
        evaluator = _QuadratureExpressionEvaluator.create(traction,field,value_shape=(3,))
        field.assign(evaluator.evaluate())
        return loads.shell_face_traction(field.function,signed_offset=offset,domain=domain,
                                         measure=measure,name=f"Release {name}")

    def _solve_tool(self,work,bcs,*,time,dt,options,update_faces=None):
        control, travel, reaction, name, key = self._force_tool
        old = self.shell._tool_travels.get(name)
        if old is not None:
            if (old.get("identity",self._identities[name])!=self._identities[name] or
                    old["frame"] not in (key,self._legacy_axis_key,"fixed")):
                raise ValueError("Cannot reuse tool travel on a different profile or travel axis.")
            if control.travel_bounds[0]<=old["travel"]<=control.travel_bounds[1]:
                travel.value = old["travel"]
            else:
                travel.value = float(control.initial_travel)
        iterations,_ = self.shell.solve_coupled_tool_increment(work,bcs,travel=travel,
            reaction=reaction,target=control.target(time),bracket=control.travel_bounds,
            force_atol=control.force_atol,time=time,dt=dt,options=options,profile_update=update_faces)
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
        for face, load, scale in self._frozen:
            face.force.function.x.array[:] = float(scale.value) * load.value.x.array
        for name, item in self.profile_faces.items():
            item.begin(shell._tool_travels.get(name), shell.accepted_time)
        if self._previous is not None:
            self._previous.x.array[:] = shell._accepted_state.x.array
            for name,(_,_,old_motion,schedule,control) in self._friction.items():
                prior = shell._tool_travels.get(name,{})
                if "position" in prior:
                    old_motion.value = np.asarray(prior["position"])
                elif schedule is not None:
                    old_motion.value = np.asarray(schedule.motion.translation)*schedule.factor_at(shell.accepted_time)
                elif control is not None:
                    old_motion.value = np.asarray(control.direction)*shell._tool_travels.get(name,{}).get("travel",0.)
        previous = {n:p.previous(shell._tool_travels.get(n),shell.accepted_time)
                    for n,p in self._work_probes.items()}
        updates = {}
        if self._friction or self._work_probes:
            def prepare():
                self._prepare_shear()
                for n,p in self._work_probes.items():
                    updates[n] = p.advance(previous[n])
            shell._stage_face_history = prepare
        try:
            def refresh():
                for face in self.profile_faces.values():
                    face.refresh()
            kwargs = {"update_faces": refresh} if self.profile_faces else {}
            iterations = solve(work,bcs,time=time,dt=dt,options=options,**kwargs)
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
        moving = self._prescribed_axes.keys() | ({self._force_tool[3]} if self._force_tool else set())
        for name in self.contacts.keys()-moving:
            shell._tool_travels[name] = dict(frame="fixed",position=[0.,0.],travel=0.)
        for name in shell._tool_travels.keys()-self.contacts.keys():
            del shell._tool_travels[name]
        for name,key in self._identities.items():
            shell._tool_travels[name]["identity"] = key
        for name,data in updates.items():
            shell._tool_travels[name].update(data)
        shell._contact_history.release_except(self._friction)
        shell._spatial_states = {}
        self._revision = shell._revision
        return iterations

    def samples(self,name):
        raise ValueError("Use contact_resultant for profile contact.")

    def preflight(self):
        raise ValueError("Contact gap preflight requires spatial tools.")

    def contact_work(self,name):
        self._accepted_face(name)
        if name not in self._work_probes:
            raise ValueError("Select track_work on the contact before solving.")
        record = self.shell._tool_travels[name]
        if "work" not in record:
            raise ValueError("This checkpoint has no recorded work for this tool.")
        return record["work"]


class _ToolWorkProbe:
    """Only two force components and one scalar total per tracked translating profile."""
    def __init__(self,shell,boundary,measure,traction,accepted,source):
        self.domain = shell.section.domain
        self.schedule = boundary.body.motion_schedule
        self.source = source
        self.axis = np.asarray(self.schedule.motion.translation if self.schedule else
            boundary.force_control.direction if boundary.force_control else (0.,0.))
        self.start = fem.Constant(self.domain,0.)
        replacement = {shell.state:shell._accepted_state}
        if source is not None:
            replacement[source] = self.start
        initial_force = ufl.replace(accepted,replacement)
        self.forms = tuple(fem.form(traction[i]*measure) for i in boundary.axes)
        self.initial_forms = tuple(fem.form(initial_force[i]*measure) for i in boundary.axes)

    def _force(self,forms):
        from mpi4py import MPI
        local = np.array([fem.assemble_scalar(form) for form in forms],dtype=float)
        self.domain.comm.Allreduce(MPI.IN_PLACE,local,op=MPI.SUM)
        return local

    def previous(self,record,time):
        if record and "work" in record:
            return record["work"],record["planar_force"],record["position"]
        coordinate = self.schedule.factor_at(time) if self.schedule else 0.
        if record and self.source is not None and self.schedule is None:
            coordinate=record["travel"]
        self.start.value = float(coordinate)
        return 0.,self._force(self.initial_forms),self.axis*coordinate

    def advance(self,previous):
        from ..boundary_models.contact_work import _translation_work
        total,old_force,old_position = previous
        force = self._force(self.forms)
        position = self.axis*(float(self.source.value) if self.source is not None else 0.)
        total += _translation_work(old_force,force,old_position,position)
        if not np.isfinite(total) or not np.isfinite(force).all():
            raise ValueError("Nonfinite tool work; increment rejected.")
        return {"work":total,"planar_force":force.tolist()}
