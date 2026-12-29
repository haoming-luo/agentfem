# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Off-centre forming and elastic recovery of a clamped blank. mm, N, MPa."""
import numpy as np
from agentfem import (amplitudes, boundary_models as bm, constitutive, interactions,
                      mesh, models, operators, project, results, solvers, steps, studies)


LAYERS = 5


def punch_surface(e, subdivisions, frame):
    # Lower cap of an ellipsoid. Reverse the winding with the mirror.
    axis = np.linspace(-10.,10.,subdivisions+1)
    x,y = np.meshgrid(axis,axis,indexing="ij")
    z = 20.55 - 20.*np.sqrt(1.-(x/25.)**2-(y/18.)**2)
    triangles = mesh.triangle_grid_connectivity(x.shape)
    if e >= 0:
        triangles = triangles[:,::-1]
    vertices = np.stack((x,e+np.sign(e or 1)*y,z),axis=-1).reshape(-1,3)
    return bm.triangulated_rigid_surface(vertices=vertices@frame.T,triangles=triangles,name="punch")


def build(*, eccentricity=8., subdivisions=40, friction=.12, stiffness=100000.,
          stroke=4., refinement=1, quarter_turn=False, punch_control=None):
    frame = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]) if quarter_turn else np.eye(3)
    x = [-60,-45,-36,-34,-20,-8,-3,0,3,8,20,34,36,45,60]
    y = [-40,-24,-16,-10,-6,0,6,10,16,24,40]
    axes = [np.interp(np.linspace(0,len(a)-1,(len(a)-1)*refinement+1),
                      np.arange(len(a)),a) for a in (x,y)]
    domain = mesh.mapped_grid(axes=axes,cell_type="quadrilateral",
                              mapping=lambda p: frame @ np.vstack((p,0.*p[0])))
    model = models.create(study=studies.static_solid(dimension=3,assumption="shell"),mesh=domain)
    model.material(constitutive.Hill48Plasticity(young=210000.,poisson=.3,
        plastic_strain=(0.,.2),yield_stress=(250.,450.),ratios=(1.,)*6))
    shell = operators.plastic_shell(model,thickness=1.,layers=LAYERS)
    axis = "y" if quarter_turn else "x"
    ends = mesh.plane(axis,-60.) | mesh.plane(axis,60.)
    model.fix(shell.displacement,on=ends,components=("x","y","z"))
    model.fix(shell.rotation,on=ends,components=("x","y","z"))

    law = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(stiffness),
        friction=bm.penalty_coulomb_friction_law(friction,500.) if friction else None)
    zero=amplitudes.constant(0.)
    # Quasi-static path: 0→1 press with support fixed; 1→2 retract both tools.
    if punch_control is None:
        punch_z=amplitudes.tabular([0.,1.,2.],[0.,-stroke,0.])
        drive=dict(translation=(zero,zero,punch_z))
    else:
        drive=dict(force_control=punch_control)
    support_z=amplitudes.tabular([0.,1.,2.],[0.,0.,-2.])
    model.add_boundary_model(law.shell_surface(punch_surface(eccentricity,subdivisions,frame),
        side="top",rim="leave",name="punch",**drive))
    for x0,name in [(-35.,"left"),(35.,"right")]:
        roller = bm.rigid_cylinder(frame@(x0,0.,-6.52),frame@(0.,1.,0.),6.,name=name)
        model.add_boundary_model(law.shell_surface(roller,side="bottom",name=name,translation=(zero,zero,support_z)))
    return model,shell


def controls(increment):
    options = solvers.NonlinearSolverOptions(atol=1.e-7,rtol=1.e-10,max_it=35,factor_solver_type="mumps")
    policy = steps.automatic(initial=increment,minimum=increment/1024,maximum=increment,
                             max_cutbacks=32,max_increments=2000)
    return options,policy


def forming_step(model,shell,increment=.025):
    options,policy=controls(increment)
    return model.step(kind="nonlinear_static",target=shell,amplitude=amplitudes.constant(1.),
                      duration=1.,incrementation=policy,solver_options=options)


def main():
    from pathlib import Path
    run=project.current_run(project_root=Path(__file__).parent)
    model,shell=build()
    draw=forming_step(model,shell)
    result=results.SimulationResult("Off-centre draw and springback")
    result.metadata["initial_contact"]=draw.contact_preflight()
    with results.AcceptedFields.shell_series(result,run.artifact("results.xdmf"),
            length_unit="mm",section_fields={"equivalent_plastic_strain":range(1,LAYERS+1)}) as frames:
        record=frames.with_tools(draw,run.artifact("tools"),result=result)
        record(shell)
        draw.solve(accepted=record)
        results.record_contact(result,draw,draw.contacts,work_unit="N mm")
        results.export_accepted_contact_points(draw,run.artifact("peak"),result=result,
            units={"length":"mm","force":"N","pressure":"MPa"},vtk_view=True)
        peak=run.artifact("restart/peak.json")
        shell.save(peak,path_identity="offset-press")
        result.add_artifact("peak_checkpoint",peak)
        # Advance the same physical clock from 1 to 2. Retract the tools.
        draw.solve(accepted=record)
        result.metadata["released_forces"]={name:draw.contact_resultant(name).as_dict() for name in draw.contacts}
    paths=run.artifact("unloaded.csv")
    results.export_deformed_paths(shell.displacement,paths,count=61,
        paths=[((-60.,y,0.),(60.,y,0.)) for y in (-16.,0.,16.)],
        reference_axes="xy",current_axes="xyz")
    result.add_artifact("unloaded_paths",paths)
    run.publish(result)
    return result


if __name__=="__main__":
    main()
