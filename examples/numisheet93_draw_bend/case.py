"""NUMISHEET ’93: seat a blank, draw it 70 mm, release the tools and measure the edges.

N, mm, MPa. X along the strip, Y across it, Z up. The horizontal coordinate
of the output history counts load increments; it is not experimental time.
"""
import argparse
from pathlib import Path

import numpy as np
from mpi4py import MPI

from agentfem import amplitudes, boundary_models as bm, constitutive, constraints, mesh
from agentfem import models, operators, project, provenance, results, solvers, steps, studies


def steel(table):
    strain, stress = np.loadtxt(table, delimiter=",", skiprows=1).T
    return constitutive.Hill48Plasticity(young=206000., poisson=.30,
        plastic_strain=strain, yield_stress=stress, ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.))


def simulate(run, directory, *, until_mm=None, resume=None):
    # Blank: a symmetric half strip, 1 mm pitch and five through-thickness points.
    length, width, thickness, pitch, layers = 175., 5., .78, 1., 5
    stroke, increment, holder_force = 70., .125, 175.
    seating_travel, clamp_increments = .014, 16
    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Use one MPI process for this frictional force-controlled project.")
    stations = np.linspace(0., length, 1+round(length/pitch))
    vertices = np.array([(x,y,0.) for x in stations for y in (0.,width)])
    domain = mesh.from_arrays(coordinates=vertices, cell_type="triangle", comm=MPI.COMM_WORLD,
        cells=mesh.triangle_grid_connectivity((len(stations),2), diagonal="10-01"))
    model = models.create(study=studies.static_solid(dimension=3,assumption="shell"),mesh=domain)
    model.material(steel(directory/"steel.csv"))
    shell = operators.plastic_shell(model,thickness=thickness,layers=layers,local_gradients=True)

    # Plane bending and centreline symmetry; vertical displacement is free during forming.
    u, rotation = shell.state.sub(0), shell.state.sub(1)
    all_nodes = lambda x: np.ones(x.shape[1],dtype=bool)
    centre = mesh.face(domain,axis="x",value=0.,name="centreline")
    model.fix(u,on=all_nodes,component="y")
    model.fix(rotation,on=all_nodes,components=("x","z"))
    model.fix(u,on=centre,component="x")
    model.fix(rotation,on=centre,component="y")

    # Each rigid profile consists of two faces joined by a circular corner.
    # The normal law already uses half the thickness as clearance: apply it at the midsurface.
    die = bm.RoundedCorner((31.,-5.39),((-1,0),(0,1)),5.,name="die")
    punch = bm.RoundedCorner((20.,6.),((1,0),(0,-1)),5.,name="punch")
    holder = bm.RoundedCorner((81.,5.39),((1,0),(0,-1)),5.,backstop=50.,name="holder")
    normal = bm.ExponentialPressureOverclosure(clearance=thickness/2,pressure_at_touch=5.)
    friction = bm.penalty_coulomb_friction_law(coefficient=.144,tangential_penalty=20.)
    def face(tool, *, motion=None, force=None):
        return bm.ShellProfileContact(body=bm.rigid_body(tool,motion_schedule=motion),
            law=normal,axes=(0,2),signed_offset=0.,name=tool.name,force_control=force,friction=friction,
            track_work=True)
    def down(mm,start,end):
        return bm.PrescribedRigidMotionSchedule(bm.prescribed_rigid_motion(translation=(0.,-mm)),start,end)

    draw_start = 1+clamp_increments
    draw_steps = round(stroke/increment)
    model.add_boundary_model(face(die))
    model.add_boundary_model(face(punch,motion=down(stroke,draw_start,draw_start+draw_steps)))
    def equilibrium(stage, increments, duration, *, amplitude=None, max_it=25):
        return model.step(kind="nonlinear_static",target=shell,configuration=stage,name=stage.name,
            duration=duration,incrementation=increments,amplitude=amplitude or amplitudes.constant(1.),
            solver_options=solvers.NonlinearSolverOptions(atol=1.e-7,rtol=1.e-10,max_it=max_it,
                                                          factor_solver_type="mumps"))

    # A moved but unchanged project can resume; changed source or steel needs a fresh path.
    identity = provenance.scientific_input_manifest([directory/"case.py", directory/"steel.csv"])["fingerprint"]
    stop = stroke if until_mm is None else float(until_mm)
    if not 0.<stop<=stroke or not np.isclose(stop/increment,round(stop/increment),atol=1e-10,rtol=0.):
        raise ValueError(f"Choose a stop on the {increment:g} mm grid up to {stroke:g} mm.")
    if resume is None:
        # 1. Seat the holder. The initial Newton guess puts the free sheet between the closing faces.
        seating = model.stage("Seat the holder")
        seating.activate_boundary(face(holder,motion=down(seating_travel,0.,1.)))
        u.sub(2).interpolate(lambda x:np.full(x.shape[1],-seating_travel/2))
        seated = equilibrium(seating,steps.fixed(1),1.,max_it=80)
        seated.solve()
        seating_force = -seated.contact_resultant("holder").force[2]

        # 2. Increase compression to 175 N while the punch stays at its starting position.
        clamping = model.stage("Apply the holder force")
        force = amplitudes.tabular([1.,draw_start],[seating_force,holder_force])
        clamping.activate_boundary(face(holder,force=bm.ForceControlledTranslation(
            (0.,-1.),force,(seating_travel,normal.clearance),seating_travel,1.e-5)))
        equilibrium(clamping,steps.fixed(clamp_increments),clamp_increments).solve()
    else:
        checkpoint = Path(resume)
        shell.load(checkpoint/"shell.json" if checkpoint.is_dir() else checkpoint,path_identity=identity)
    start_index = round(shell.accepted_time-draw_start)
    stop_index = round(stop/increment)
    if (start_index<0 or start_index>stop_index or (until_mm is not None and start_index==stop_index)
            or not np.isclose(shell.accepted_time,draw_start+start_index,rtol=0.,atol=1e-10)):
        raise ValueError("Resume a forming checkpoint before the requested stop (or at peak for unloading).")

    # 3. The punch moves down; the holder floats under constant force. Write accepted states only.
    forming = model.stage("Draw over the die")
    forming.activate_boundary(face(holder,force=bm.ForceControlledTranslation(
        (0.,-1.),holder_force,(0.,.45),seating_travel,1.e-5)))
    remaining = stop_index-start_index
    drawing = equilibrium(forming,steps.fixed(max(1,remaining)),max(1,remaining))
    result = results.SimulationResult("Steel strip forming and springback")
    layer_info = {}
    with results.UnifiedXDMFTimeSeries(run.artifact("results.xdmf"),primary_name="U",
                                       primary_semantic_name="Displacement") as writer:
        def frame():
            layer_info.update(shell.write_accepted_fields(writer.write_fields,
                section_fields={"equivalent_plastic_strain":range(1,layers+1)}))
        def save_station(s,_):
            mm = round(s.accepted_time-draw_start)*increment
            if mm.is_integer() or mm==stop:
                frame()
                s.save(run.artifact(f"forming/states/stroke-{mm:g}/shell.json"),path_identity=identity)
        frame()
        if remaining:
            drawing.solve(accepted=save_station)
        for name in ("die","punch","holder"):
            result.metadata.setdefault("forming_tool_resultants",{})[name] = drawing.contact_resultant(name).as_dict()
            result.add_quantity(f"{name}_work",drawing.contact_work(name),unit="N mm")
        if until_mm is None:
            # 4. Remove the tools and ramp their last tractions to zero. Retain only the
            # current vertical positions at the centreline's two ends to remove rigid motion.
            release = model.stage("Unload",inherit_model_boundaries=False)
            for name in ("die","punch","holder"):
                release.activate_load(drawing.frozen_contact_load(name))
            anchor = constraints.hold_current(u,components="z",
                on=lambda x:np.isclose(x[0],0.) & (np.isclose(x[1],0.) | np.isclose(x[1],width)))
            release.activate_constraint(anchor,name="vertical anchors")
            policy = steps.automatic(initial=.1,maximum=.1,minimum=.1/128,cutback_factor=.5,
                growth_factor=1.4,fast_iterations=6,slow_iterations=15,max_increments=1280,max_cutbacks=7)
            unloading = equilibrium(release,policy,1.,amplitude=amplitudes.ramp(1.,0.),max_it=80)
            unloading.solve(accepted=lambda *_:frame())
            xs = np.linspace(0.,length,2*(len(stations)-1)+1)
            edges = np.array([(x,y,0.) for y in (0.,width) for x in xs])
            current = edges + results.sample_points(u.collapse(),edges)
            profile = run.artifact("forming/released-profile.csv")
            np.savetxt(profile,np.column_stack((edges[:,:2],current[:,[0,2]])),delimiter=",",
                       header="reference_x,reference_y,x,z",comments="")
            result.add_artifact("released-profile",profile)
    writer.attach_to(result,units={"U":"mm","UMAG":"mm","UR_CELL":"rad",**dict.fromkeys(layer_info,"1")},
                     processing=layer_info)
    result.add_quantity("punch_stroke",stop,unit="mm")
    result.metadata.update(stage="released" if until_mm is None else "formed",
                           frame_coordinate="accepted load-path coordinate (not seconds)")
    return result


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until",type=float,metavar="MM",help="Stop at this punch travel without unloading.")
    parser.add_argument("--resume",type=Path,metavar="CHECKPOINT")
    args = parser.parse_args()
    run = project.current_run(project_root=directory)
    result = simulate(run,directory,until_mm=args.until,resume=args.resume)
    run.publish(result)
    return result


if __name__=="__main__":
    main()
