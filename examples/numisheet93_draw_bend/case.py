"""NUMISHEET ’93 · Steel strip forming and springback. N, mm, MPa. X along strip, Z up."""
from dataclasses import replace

import numpy as np
from mpi4py import MPI

from agentfem import amplitudes, boundary_models as bm, constitutive, constraints, interactions, materials, mesh
from agentfem import models, operators, procedures, project, results, solvers, steps, studies
from agentfem.benchmarks.numisheet93 import report_released_profile


def steel(table):
    strain, stress = materials.read_table(table, "plastic_strain", "yield_stress_MPa")
    return constitutive.Hill48Plasticity(
        young=206000., poisson=0.30, plastic_strain=strain, yield_stress=stress,
        ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.))


def simulate(run, directory, *, until_mm=None, resume=None):
    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Use one MPI process for frictional force control.")

    # Half strip. Change this pair to "quadrilateral", 350 for the 0.5 mm mesh.
    cell_type, nx = "triangle", 175
    length, width, thickness, layers = 175., 5., .78, 5
    seating_travel, clamp_increments, holder_force = .014, 16, 175.
    travel = amplitudes.UniformPath(start=1 + clamp_increments, extent=70., increment=.125)
    stop = travel.extent if until_mm is None else float(until_mm)
    if travel.index(stop) == 0:
        raise ValueError("Choose a positive punch travel.")
    if cell_type == "triangle":
        domain = mesh.rectangular_surface((0., 0., 0.), (length, width, 0.), (nx, 1), diagonal="10-01")
    elif cell_type == "quadrilateral":
        domain = mesh.mapped_grid(axes=(np.linspace(0., length, nx+1), [0., width]),
                                  mapping=lambda xy: np.vstack((xy, 0*xy[0])), cell_type=cell_type)
    else:
        raise ValueError("Choose triangle or quadrilateral for the sheet.")
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(steel(directory / "steel.csv"))
    shell = operators.plastic_shell(model, thickness=thickness, layers=layers, local_gradients=True)

    # Plane bending and centreline symmetry. Vertical motion remains free.
    centre = mesh.face(domain, axis="x", value=0., name="centreline")
    model.fix(shell.displacement, on=mesh.everywhere(), component="y")
    model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "z"))
    model.fix(shell.displacement, on=centre, component="x")
    model.fix(shell.rotation, on=centre, component="y")

    # Rigid profiles in XZ. Account for half the thickness once, in the gap law.
    die = bm.RoundedCorner((31., -5.39), ((-1, 0), (0, 1)), 5., name="die")
    punch = bm.RoundedCorner((20., 6.), ((1, 0), (0, -1)), 5., name="punch")
    holder = bm.RoundedCorner((81., 5.39), ((1, 0), (0, -1)), 5., backstop=50., name="holder")
    normal = bm.ExponentialPressureOverclosure(clearance=thickness / 2, pressure_at_touch=5.)
    friction = bm.penalty_coulomb_friction_law(coefficient=.144, tangential_penalty=20.)
    steel_tool = interactions.ContactProperty(normal=normal, friction=friction)
    contact = interactions.ShellContact(property=steel_tool, plane="xz", signed_offset=0., track_work=True)
    compression = interactions.ForceControlledTranslation(
        direction=(0., -1.), target=holder_force, travel_bounds=(0., .45),
        initial_travel=seating_travel, force_atol=1.e-5)
    translate = bm.PrescribedRigidMotionSchedule.translation
    model.add_boundary_model(contact.tool(die))
    motion = translate((0., -travel.extent), start_time=travel.start, end_time=travel.end)
    model.add_boundary_model(contact.tool(punch, motion=motion))

    # One path tick per fixed increment; unloading has its own adaptive control.
    newton = solvers.NonlinearSolverOptions(atol=1.e-7, rtol=1.e-10, max_it=25, factor_solver_type="mumps")
    equilibrium = procedures.NonlinearStaticPlan(model, shell, newton, amplitude=amplitudes.constant(1.))

    states = project.StationCheckpoints(run, inputs=[directory / "case.py", directory / "steel.csv"],
                                        directory="forming/states", coordinate="stroke", filename="shell.json")
    if resume is not None:
        states.load(shell, resume)
    else:
        # 1. Seat the holder. Start Newton midway between the closing faces.
        seat = model.stage("Seat the holder")
        seat.activate_boundary(contact.tool(holder, motion=translate((0., -seating_travel), end_time=1.)))
        shell.guess_translation(component="z", value=-seating_travel / 2)
        seated = equilibrium.step(seat, steps.fixed(1), duration=1., max_it=80)
        seated.solve()

        # 2. Ramp from the actual seating reaction to the prescribed compression.
        clamp = model.stage("Apply the holder force")
        preload = -seated.contact_resultant(holder.name).force_component("z")
        force = amplitudes.tabular([1., travel.start], [preload, holder_force])
        ramp = replace(compression, target=force, travel_bounds=(seating_travel, normal.clearance))
        clamp.activate_boundary(contact.tool(holder, force_control=ramp))
        equilibrium.step(clamp, steps.fixed(clamp_increments), duration=clamp_increments).solve()

    # 3. Draw under constant holder force. A peak restart only binds the tool reactions.
    forming = model.stage("Draw over the die")
    forming.activate_boundary(contact.tool(holder, force_control=compression))
    tools = (die.name, punch.name, holder.name)
    result = results.SimulationResult("Steel strip forming and springback")
    section = {"equivalent_plastic_strain": range(1, layers + 1)}
    with results.AcceptedFields.shell_series(result, run.artifact("results.xdmf"),
                                             length_unit="mm", section_fields=section) as frames:
        frames(shell)
        record = frames.on_path(travel, every=1., until=stop, checkpoint=states.save)
        drawing = equilibrium.advance_uniform(forming, travel, until=until_mm, accepted=record)
        results.record_contact(result, drawing, tools, work_unit="N mm", key="forming_tool_resultants")

        # 4. Remove tools, ramp their last tractions to zero and suppress rigid translation.
        if until_mm is None:
            release = model.stage("Unload", inherit_model_boundaries=False)
            for name in tools:
                release.activate_load(drawing.frozen_contact_load(name))
            ends = mesh.plane("x", 0.) & (mesh.plane("y", 0.) | mesh.plane("y", width))
            anchor = constraints.hold_current(shell.displacement, components="z", on=ends)
            release.activate_constraint(anchor, name="vertical anchors")
            policy = steps.automatic(initial=.1, maximum=.1, minimum=.1/128, cutback_factor=.5,
                growth_factor=1.4, fast_iterations=6, slow_iterations=15, max_increments=1280, max_cutbacks=7)
            unload = equilibrium.step(release, policy, duration=1., amplitude=amplitudes.ramp(1., 0.), max_it=80)
            unload.solve(accepted=frames)

    result.add_quantity("punch_stroke", stop, unit="mm")
    result.metadata.update(stage="released" if until_mm is None else "formed",
                           sheet_mesh={"cell_type": cell_type, "length_divisions": nx,
                                       "pitch_mm": length/nx, "layers": layers},
                           frame_coordinate="accepted load-path coordinate (not seconds)")
    if until_mm is None:
        edges = [((0., y, 0.), (length, y, 0.)) for y in (0., width)]
        profile = results.export_deformed_paths(shell.displacement, run.artifact("forming/released-profile.csv"),
            paths=edges, count=351, reference_axes="xy", current_axes="xz")
        report_released_profile(result, profile, length=length, width=width, stroke=stop)
    return result


def main():
    run, stop, resume = project.station_run(
        __file__, unit="mm", description=__doc__, until_help="Stop at this travel without unloading.")
    result = simulate(run, run.project_root, until_mm=stop, resume=resume)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
