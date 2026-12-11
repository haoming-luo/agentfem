# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Coarse three-tool seating and optional frictional short-stroke diagnostic.

Pass the frozen full-stroke Standard deck. Units in the solve: N, mm, MPa.
"""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import ufl
from basix.ufl import element
from agentfem import models, operators, studies
from dolfinx import fem
from mpi4py import MPI

from agentfem import mesh
from agentfem.diagnostics import ComputationalFailure
from agentfem.boundary_models._rounded_corner import rounded_corner_gap_form
from agentfem.boundary_models._soft_pressure import exponential_normal_energy, exponential_pressure
from agentfem.constitutive._hill48 import HillPointMaterial


def strip_mesh(stations,width=5.):
    coords = np.array([(x,y,0.) for x in stations for y in (0.,width)])
    cells = np.array([tri for i in range(0,len(coords)-2,2)
                      for tri in ((i,i+2,i+1),(i+1,i+2,i+3))])
    return coords,cells


def path_identity(raw,coords,cells,controls):
    return hashlib.sha256(raw+coords.tobytes()+cells.tobytes()+repr(controls).encode()).hexdigest()


def full_mesh(legacy,raw,controls,reference_pitch=None,checkpoint_identity=None):
    """New comparisons use the deck pitch; a restart may only reuse its original mesh."""
    reference=list(range(176))
    choices=([reference,legacy] if reference_pitch is None else
             [reference] if reference_pitch else [legacy])
    for stations in choices:
        coords,cells=strip_mesh(stations)
        if checkpoint_identity is None or path_identity(raw,coords,cells,controls)==checkpoint_identity:
            return coords,cells
    raise ValueError("No matching full-stroke mesh and controls for this checkpoint; cannot change mesh on restart.")


def run(material_input, *, seat_only=False, slip_stiffness=None, punch_stations=(.3,.65),
        seating_increments=1, holder_increments=1, refine_shoulder=False,
        released_profile=None, full_stroke=False, checkpoint_dir=None, restart=None, timings=False,
        stop_after=None,coupled_holder=False,audit_steps=False,reference_normal=False,
        reference_pitch=None, accepted_frame=None, holder_force=175., stroke_mm=70.,
        thickness=.78, layers=5, unload=True, check_profile=None, model=None):
    raw, strain, sy = material_input
    width = 5. if model is None else model.sheet.width
    seating = .014 if model is None else model.clamp.seating
    law = (HillPointMaterial(young=206000.,poisson=.3,ratios=(1.,1.0402,1.24897,1.07895,1.,1.),
                             plastic_strain=strain,yield_stress=sy) if model is None else model.material)
    if reference_normal:
        law._surface_normal_guess = None  # Original trial column, for paired timing/physics checks.
    stations = [0,20,23,25,26,28,31,33,55,79,81,83,86,175]
    if refine_shoulder:
        stations = sorted(stations + [(a+b)/2 for a,b in zip(stations,stations[1:])
                                      if 20 <= a and b <= 33])
    if model is not None:
        stations=np.linspace(0,model.sheet.length,1+round(model.sheet.length/model.sheet.pitch))
        coords,cells=strip_mesh(stations,width)
        punch_stations=np.linspace(0,stroke_mm,1+round(stroke_mm/model.draw.increment))[1:]
    elif full_stroke:
        if released_profile is None or slip_stiffness != 20. or holder_increments != 16:
            raise ValueError("Full stroke requires a released profile, slip stiffness 20 and 16 holder increments.")
        # Resolve both preregistered flange windows and the material passing
        # over the tools. No measured angle enters either schedule.
        stations = sorted(set(stations) | set(range(0,176,5)))
        prior=None if restart is None else json.loads((restart/"shell.json").read_text())["path_identity"]
        coords,cells=full_mesh(stations,raw,(slip_stiffness,seating_increments,holder_increments),
                               reference_pitch,prior)
        punch_stations = np.arange(1,int(stroke_mm*8)+1,dtype=float)/8.
    else:
        if reference_pitch is not None:
            raise ValueError("Mesh comparison options require the frozen full-stroke case.")
        coords,cells=strip_mesh(stations)
    full_reference_mesh=model is not None or full_stroke and np.array_equal(np.unique(coords[:,0]),np.arange(176))
    if stop_after is not None and (stop_after not in punch_stations or not full_stroke):
        raise ValueError("Select a full-stroke station for the bounded timing probe.")
    domain = mesh.from_arrays(cells=cells,coordinates=coords,
        coordinate_element=ufl.Mesh(element("Lagrange","triangle",1,shape=(3,))),comm=MPI.COMM_SELF)
    structure = models.create(study=studies.static_solid(dimension=3, assumption="shell"),mesh=domain)
    structure.material(law)
    shell = operators.plastic_shell(structure,thickness=thickness,layers=layers,local_gradients=full_reference_mesh)
    q = shell.state
    W = q.function_space
    v = ufl.TestFunction(W)
    if timings:
        batch_update, sheet_solve = law.update_batch, shell.solve_increment
        point_calls = point_seconds = 0
        def timed_batch(request):
            nonlocal point_calls,point_seconds
            start = perf_counter()
            try:
                return batch_update(request)
            finally:
                point_calls += request.point_count
                point_seconds += perf_counter()-start
        def timed_sheet(*args,**kwargs):
            start,calls,seconds = perf_counter(),point_calls,point_seconds
            try:
                return sheet_solve(*args,**kwargs)
            finally:
                print("sheet solve",kwargs["time"],"seconds",perf_counter()-start,
                      "including material seconds",point_seconds-seconds,
                      "point calls",point_calls-calls,flush=True)
        law.update_batch, shell.solve_increment = timed_batch,timed_sheet
    support = mesh.face(domain, axis='x', value=0., name='centreline') if model is None else mesh.face(domain, **model.support_face)
    structure.add_region(support)
    facets = support.facets
    if not len(facets):
        raise ValueError(f'No shell facets on {support.name}.')
    everywhere = lambda x: np.ones(x.shape[1], dtype=bool)
    fixed = []
    for location, names in (
        (everywhere, ("Uy","Rx","Rz") if model is None else model.fixed_everywhere),
        (support, ("Ux","Ry") if model is None else model.fixed_on_support),
    ):
        for prefix, target in (("U",q.sub(0)), ("R",q.sub(1))):
            components = tuple(name[1:] for name in names if name.startswith(prefix))
            if components:
                fixed.extend(structure.fix(target,on=location,components=components).bcs)
        if any(name not in {"Ux","Uy","Uz","Rx","Ry","Rz"} for name in names):
            raise ValueError("Unknown translation or rotation component.")
    # Flatten the registered homogeneous constraints once. The residual,
    # joint equilibrium and released-state audit use exactly the same DOFs.
    constrained = np.unique(np.concatenate([item.dof_indices()[0] for item in fixed])).astype(np.int32)
    bc = fem.dirichletbc(fem.Function(W),constrained)
    h, punch = (fem.Constant(domain,0.) for _ in range(2))
    mid = ufl.variable(ufl.SpatialCoordinate(domain)+ufl.split(q)[0])
    x,z = mid[0],mid[2]
    gaps = (rounded_corner_gap_form(31-x,z+5.39,5.),
            rounded_corner_gap_form(x-20,6-punch-z,5.),
            rounded_corner_gap_form(x-81,5.39-h-z,5.,first_axis_backstop=50.))
    if model is not None:
        gaps=tuple(tool.gap(x,z,d) for tool,d in zip((model.die,model.punch,model.holder),(0.,punch,h)))
    clearance,p0,mu = (.39,5.,.144) if model is None else (model.contact.clearance,model.contact.pressure_at_touch,model.contact.friction)
    dx = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":4})
    normals = [ufl.diff(g,mid) for g in gaps]
    pressures = [exponential_pressure(g,clearance=clearance,pressure_at_touch=p0) for g in gaps]
    forces = [p*n for p,n in zip(pressures,normals)]
    normal_store = fem.form(sum(exponential_normal_energy(g,clearance=clearance,
                                pressure_at_touch=p0) for g in gaps)*dx)
    auxiliary = fem.form(shell.auxiliary_energy)
    slip_store, slip_loss = [], []
    previous, previous_h, previous_p = q.copy(),fem.Constant(domain,0.),fem.Constant(domain,0.)
    memories = []
    if slip_stiffness is not None:
        from agentfem.constitutive.quadrature import QuadratureField
        if not np.isfinite(slip_stiffness) or slip_stiffness <= 0.:
            raise ValueError("Expected positive tangential stiffness in MPa/mm.")
        du = ufl.split(q)[0]-ufl.split(previous)[0]
        for i,(n,p,down) in enumerate(zip(normals,pressures,(0.,punch-previous_p,h-previous_h))):
            t = ufl.as_vector((n[2],0.,-n[0]))
            history = QuadratureField.create(domain,name=f"shear_{i}",degree=4)
            trial = history.function + slip_stiffness*ufl.dot(t,du+ufl.as_vector((0.,0.,down)))
            limit = mu*p
            shear = ufl.max_value(-limit,ufl.min_value(trial,limit))
            forces[i] = forces[i]-shear*t
            slip_store.append(fem.form(.5*shear**2/slip_stiffness*dx))
            slip_loss.append(fem.form(shear*(trial-shear)/slip_stiffness*dx))
            memories.append((history,fem.Expression(shear,history.points)))

    def accept_tools():
        # No updates inside the Newton iteration or the holder-force search.
        indices = np.arange(len(cells),dtype=np.int32)  # serial diagnostic
        values = [expr.eval(domain,indices).ravel() for _,expr in memories]
        for (history,_),vnew in zip(memories,values):
            history.assign(vnew)
        previous.x.array[:] = q.x.array
        previous_h.value, previous_p.value = float(h.value),float(punch.value)
    work = sum(ufl.dot(f,ufl.split(v)[0])*dx for f in forces)
    forms = [[fem.form(expr*dx) for expr in (f[0],f[2],z*f[0]-x*f[2])] for f in forces]
    residual = fem.form(shell.residual-work)
    # Rigid virtual motions, evaluated only on restrained DOFs: independent
    # support wrench from the unmodified equilibrium residual. Plane bending
    # only (all axial rotations are about y).
    ux,uz,ry = [np.ravel(W.sub(f).sub(c).collapse()[1]) for f,c in ((0,0),(0,2),(1,1))]
    X = W.sub(0).sub(2).collapse()[0].tabulate_dof_coordinates()
    xref = X[:,0]
    if released_profile is not None:
        # The scalar-to-mixed map may be returned as a one-item list
        # in DOLFINx. Use the flattened maps already used for reactions.
        np.testing.assert_array_equal(W.sub(0).sub(0).collapse()[0].tabulate_dof_coordinates(),X)
        assert ux.size == uz.size == len(X)
        ends = np.isclose(xref,0.) & (np.isclose(X[:,1],0.) | np.isclose(X[:,1],5.))
        if model is not None:
            ends=np.logical_or.reduce([np.isclose(xref,px) & np.isclose(X[:,1],py) for px,py in model.release.hold_z_at])
        anchors = np.sort(uz[ends]).astype(np.int32)
        assert len(anchors) == 2
    import basix
    points,_ = basix.make_quadrature(domain.basix_cell(),4)
    die_locations = fem.Expression(ufl.as_vector((x,z,pressures[0])),points)
    cell_ids = np.arange(len(cells),dtype=np.int32)
    flat_ids = set()
    last_load = np.zeros(3)
    last_down = np.zeros(3)
    tool_work = np.zeros(3)
    friction_loss = 0.
    section_weights = shell.section.reference_field.owned_physical_weights().ravel()
    layer_weights = .5*thickness*np.polynomial.legendre.leggauss(layers)[1]

    def material_work():
        F = shell.section.transaction.committed["F"].values
        total = 0.
        for j,(layer,w) in enumerate(zip(shell.section.layers,layer_weights)):
            state = layer.committed_state_vectors()
            fp,eq = state[:,:9].reshape(-1,3,3),state[:,9]
            e = np.log(np.linalg.svd(F[:,j] @ np.linalg.inv(fp),compute_uv=False))
            elastic = (law.young/(2*(1+law.poisson))*np.sum((e-e.mean(axis=1)[:,None])**2,axis=1)
                       + law.young/(6*(1-2*law.poisson))*e.sum(axis=1)**2)
            plastic = law.plastic_work_density(eq)
            total += w*np.dot(section_weights,elastic+plastic)
        return total

    def record(name):
        nonlocal friction_loss
        rows = np.array([[fem.assemble_scalar(f) for f in row] for row in forms])
        reactions = np.zeros_like(q.x.array)
        reactions[constrained] = fem.assemble_vector(residual).array[constrained]
        support = np.array([sum(reactions[ux]),sum(reactions[uz]),
                            reactions[ux]@q.x.array[uz]-reactions[uz]@(xref+q.x.array[ux])+sum(reactions[ry])])
        imbalance = rows.sum(axis=0)+support
        locations = die_locations.eval(domain,cell_ids).reshape(-1,3)
        xx,zz,pr = locations.T
        active = pr > 1e-8
        cx,cz=(31.,-5.39) if model is None else model.die.center_xz
        sx,sz=(-1,1) if model is None else model.die.outward_xz
        arc=set(np.flatnonzero(active & (sx*(xx-cx)>0) & (sz*(zz-cz)>0)))
        down = np.array([0.,float(punch.value),float(h.value)])
        tool_work[:] -= .5*(last_load+rows[:,1])*(down-last_down)
        friction_loss += sum(fem.assemble_scalar(form) for form in slip_loss)
        internal = (material_work()+fem.assemble_scalar(auxiliary)+fem.assemble_scalar(normal_store)
                    +sum(fem.assemble_scalar(form) for form in slip_store)+friction_loss)
        last_load[:], last_down[:] = rows[:,1],down
        print(name, "holder travel",float(h.value),"die/punch/holder [Fx,Fz,My]",rows.tolist(),
              "support + tools [N,N,N mm]",imbalance.tolist(),
              "tool work [N mm]",tool_work.tolist(),"stored + dissipated [N mm]",internal,
              "loaded flat-to-arc points",len(flat_ids & arc),flush=True)
        np.testing.assert_allclose(imbalance[:2],0.,atol=1e-5,err_msg="Tool/support force imbalance (N)")
        np.testing.assert_allclose(imbalance[2],0.,atol=1e-3,err_msg="Tool/support moment imbalance (N mm)")
        flat_ids.clear()
        flat_ids.update(np.flatnonzero(active & (sx*(xx-cx)<=0)))
        return rows

    assert np.max(np.abs(record("unloaded"))) < 1e-8
    if min(seating_increments,holder_increments) < 1:
        raise ValueError("Expected positive seating and holder increment counts.")
    # Free vertical rigid mode at exact first touch: seed both contact
    # interfaces inside their active branch, without pinning the blank.
    q.x.array[W.sub(0).sub(2).collapse()[1]] = -.5*seating/seating_increments
    opts = dict(snes_atol=1e-7,snes_rtol=1e-10,snes_max_it=25,ksp_type="preonly",
                pc_type="lu",pc_factor_mat_solver_type="mumps")
    identity=path_identity(raw,coords,cells,(slip_stiffness,seating_increments,holder_increments))
    for step in (range(1,seating_increments+1) if restart is None else ()):
        h.value = seating*step/seating_increments
        # At first touch almost the entire sheet has zero normal stiffness.
        # Fine meshes take more Newton iterations to settle; keep precisely
        # the same residual criterion, path and all subsequent solve options.
        shell.solve_increment(work,[bc],time=step/seating_increments,dt=1./seating_increments,
                              options={**opts,"snes_max_it":80})
        rows = record("displacement seating")
        assert abs(sum(rows[:,1])) < 1e-5 and rows[2,1] < 0.
        accept_tools()
    if seat_only:
        return
    if not np.isfinite(punch_stations).all() or np.any(np.diff((0.,*punch_stations))<=0.):
        raise ValueError("Expected increasing positive punch stations in mm.")
    if restart is None:
        ramp = [(0.,target) for target in np.linspace(-rows[2,1],holder_force,holder_increments+1)[1:]]
    else:
        shell.load(restart/"shell.json",path_identity=identity)
        with np.load(restart/"tools.npz",allow_pickle=False) as saved:
            if float(saved["time"]) != shell.accepted_time:
                raise ValueError("Shell and tool checkpoint times differ.")
            last_load[:],last_down[:],tool_work[:] = saved["last_load"],saved["last_down"],saved["work"]
            friction_loss = float(saved["friction_loss"])
            flat_ids.update(saved["flat_ids"].tolist())
            for (history,_),values in zip(memories,saved["shear"],strict=True):
                history.assign(values)
        previous.x.array[:] = q.x.array
        _,p,h0 = last_down
        punch.value = previous_p.value = float(p)
        h.value = previous_h.value = float(h0)
        if p not in punch_stations or shell.accepted_time != 2+holder_increments+list(punch_stations).index(p):
            raise ValueError("Checkpoint does not match the requested punch schedule.")
        punch_stations = [s for s in punch_stations if s > p]
        ramp = []
    prior_motion = None
    if accepted_frame is not None:
        accepted_frame(shell,q)
    holder_balance = -forces[2][2]*dx
    holder_reaction = fem.form(holder_balance)
    for i,(travel,target) in enumerate(ramp+[(s,holder_force) for s in punch_stations],int(shell.accepted_time)+1):
        punch.value = travel
        # After clamping, follow the loaded equilibrium branch. Probing the
        # original near-unloaded position at each stroke changes the contact
        # set drastically even when the actual holder travels only microns.
        center = float(h.value)
        pred = None
        advance = travel-float(previous_p.value)
        if advance > 0 and prior_motion is not None:
            dq,dh,ds = prior_motion
            q.x.array[:] += dq*(advance/ds)
            pred = center+dh*(advance/ds)
        bracket = (center-.01,center+.01) if travel > 0 else (seating,clearance)
        start = perf_counter()
        # The reference-pitch strip has already been seated. For its
        # force ramp start at that equilibrium, not at the far bracket
        # endpoint (which would transiently press an unclamped strip).
        if coupled_holder and (prior_motion is not None or audit_steps and advance>0
                               or full_reference_mesh and travel==0):
            from agentfem.operators._coupled_shell_tool import coupled_tool_increment
            from contextlib import ExitStack
            times = {} if timings else None
            if timings:
                from unittest.mock import patch
                from ffcx.codegeneration import jit
                compile_objects = jit._compile_objects
                jit_seconds = 0.
                def measured_compile(*args,_compile=compile_objects,**kwargs):
                    nonlocal jit_seconds
                    t = perf_counter()
                    try:
                        return _compile(*args,**kwargs)
                    finally:
                        jit_seconds += perf_counter()-t
                compile_timer = patch.object(jit,"_compile_objects",measured_compile)
                points0,seconds0 = point_calls,point_seconds
            with ExitStack() as probes:
                if timings:
                    probes.enter_context(compile_timer)
                    from agentfem.constitutive import _hill48_points as kernels
                    from scipy import optimize
                    from agentfem.constitutive import _hill48
                    for obj,name in ((kernels,"_plastic_return"),(kernels,"_plastic_tangent"),
                                     (law,"update"),(optimize,"least_squares"),(_hill48,"_hill_partials")):
                        times[name] = 0.
                        def measured(*args,_fn=getattr(obj,name),_key=name,_times=times,**kwargs):
                            t = perf_counter()
                            try:
                                return _fn(*args,**kwargs)
                            finally:
                                key = "scalar_tangent" if kwargs.get("with_stress") else _key
                                _times[key] = _times.get(key,0.)+perf_counter()-t
                        probes.enter_context(patch.object(obj,name,measured))
                try:
                    iterations,evaluations = coupled_tool_increment(shell,work,[bc],travel=h,
                        reaction=holder_balance,target=target,bracket=bracket,predictor=pred,
                        force_atol=1e-5,sheet_atol=opts["snes_atol"],time=float(i),dt=1.,
                        max_iterations=opts["snes_max_it"],timers=times)
                except ComputationalFailure as exc:
                    if exc.diagnostic["code"] not in {"AF-TOOL-LINE-SEARCH","AF-TOOL-ITERATION-LIMIT"}:
                        raise
                    # Joint solver has rolled the trial back. Try the same
                    # load using the existing force-controlled sheet solve;
                    # require absolute equilibrium, not a relative exit.
                    print("retry same station by independent holder equilibrium",travel,str(exc),flush=True)
                    shell.solve_force_controlled_increment(work,[bc],travel=h,reaction=holder_reaction,
                        target=target,bracket=bracket,force_atol=1e-5,time=float(i),dt=1.,
                        options={**opts,"snes_rtol":0.,"snes_stol":0.},local_search=True)
                    iterations=evaluations=None
            if timings:
                print("joint timing",dict(times,jit=jit_seconds,provider=point_seconds-seconds0,
                                          points=point_calls-points0),flush=True)
                print("joint Newton iterations",iterations,"material refreshes",evaluations,flush=True)
        else:
            shell.solve_force_controlled_increment(work,[bc],travel=h,reaction=holder_reaction,
                target=target,bracket=bracket,force_atol=1e-5,time=float(i),dt=1.,options=opts,
                local_search=travel > 0,predicted_travel=pred)
        if timings:
            print("holder search",travel,"mm seconds",perf_counter()-start,flush=True)
        rows = record(f"punch {travel:g} mm")
        assert abs(rows[2,1]+target) < 1e-5 and abs(sum(rows[:,1])) < 1e-5
        if advance > 0:
            prior_motion = q.x.array-previous.x.array,float(h.value)-center,advance
        accept_tools()
        if checkpoint_dir is not None and travel > 0 and (audit_steps or float(travel).is_integer() or travel in (3.375,stop_after)):
            # Publish shell layers and accepted friction/work together. Keep
            # earlier checkpoints readable if this generation is interrupted.
            from tempfile import mkdtemp
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            stage = Path(mkdtemp(prefix=".pending-",dir=checkpoint_dir))
            shell.save(stage/"shell.json",path_identity=identity)
            np.savez(stage/"tools.npz",last_load=last_load,last_down=last_down,work=tool_work,
                     friction_loss=friction_loss,flat_ids=np.asarray(sorted(flat_ids),dtype=int),
                     shear=np.array([history.values for history,_ in memories]),time=shell.accepted_time)
            stage.rename(checkpoint_dir/f"stroke-{travel:g}")
        if accepted_frame is not None and travel>0 and (float(travel).is_integer() or travel==stop_after):
            accepted_frame(shell,q)
        if travel == stop_after:
            return  # No release or final profile is implied by a timing probe.

    if released_profile is not None and unload:
        # In the source deck only centerline end nodes 1 and 1001 hold
        # their vertical positions during release, not the whole strip.
        at_release = q.copy()
        hold = fem.dirichletbc(at_release,anchors)
        # Remove contact; ramp the *frozen last traction* down to zero.
        # The removed tools no longer follow the blank or evolve friction.
        factor = fem.Constant(domain,1.)
        removal = sum(factor*ufl.dot(ufl.replace(f,{q:at_release}),ufl.split(v)[0])*dx for f in forces)
        t0 = shell.accepted_time
        # Do not jump back to a 10% step immediately after a cutback.
        # Follow the last converged direction; all state still comes from
        # the accepted increment. No measured shape enters this predictor.
        fraction,increment,last_change,last_size=0.,.1,None,None
        while fraction<1.:
            end=min(1.,fraction+increment)
            if 1.-end<1e-12:
                end=1.
            old=q.x.array.copy()
            if last_change is not None:
                q.x.array[:]=old+last_change*((end-fraction)/last_size)
                q.x.scatter_forward()
            factor.value = 1.-end
            time = t0+end
            dt = time-shell.accepted_time
            try:
                iterations=shell.solve_increment(removal,[bc,hold],time=time,dt=dt,options=opts)
            except ComputationalFailure as exc:
                # The shell restores the last accepted sheet and all five layers.
                # Subdivide only nonlinear nonconvergence, not material/IO errors.
                if exc.diagnostic["code"] != "AF-SHELL-NONLINEAR-DIVERGENCE" or dt < .1/128:
                    raise
                increment=(end-fraction)/2
                print("release cutback",end,"step",dt,str(exc),flush=True)
                continue
            last_change,last_size=q.x.array-old,end-fraction
            fraction=end
            if accepted_frame is not None:
                accepted_frame(shell,q)
            increment=min(.1,max(.1/128,last_size*(1.4 if iterations<=6 else .7 if iterations>=15 else 1.)))
            print("accepted release fraction",end,"iterations",iterations,flush=True)
        np.testing.assert_allclose(q.x.array[anchors],at_release.x.array[anchors],atol=1e-10,rtol=0)
        # No tools remain. Reassemble the shell residual, rather than
        # counting the zero removal factor as evidence of equilibrium.
        r = fem.assemble_vector(fem.form(shell.residual)).array.copy()
        held = np.union1d(constrained,anchors)
        free = np.ones(r.size,dtype=bool)
        free[held] = False
        support = r.copy()
        support[free] = 0.
        wrench = [support[ux].sum(),support[uz].sum(),
                  support[ux]@q.x.array[uz]-support[uz]@(xref+q.x.array[ux])+support[ry].sum()]
        np.testing.assert_allclose(wrench[:2],0.,atol=1e-5)
        np.testing.assert_allclose(wrench[2],0.,atol=1e-3)
        free_norm=float(np.linalg.norm(r[free]))
        if not np.isfinite(free_norm) or free_norm>opts["snes_atol"]:
            raise RuntimeError(f"Released free residual {free_norm:g} exceeds the absolute equilibrium tolerance.")
        print("released support [N,N,N mm]",wrench,"free residual norm",free_norm,flush=True)
        # Both width edges, full mid-surface profile, ordered by material x.
        edge = np.flatnonzero(np.isclose(X[:,1],0.) | np.isclose(X[:,1],width))
        edge = edge[np.lexsort((X[edge,0],np.isclose(X[edge,1],width)))]
        np.savetxt(released_profile,np.column_stack((X[edge,:2],X[edge,0]+q.x.array[ux[edge]],
                   X[edge,2]+q.x.array[uz[edge]])),delimiter=",",header="reference_x,reference_y,x,z",
                   comments="")
        if full_stroke and check_profile is not None:
            return check_profile(released_profile)
