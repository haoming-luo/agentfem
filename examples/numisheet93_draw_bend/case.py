"""NUMISHEET ’93: seat a blank, draw it 70 mm, release the tools and measure the edges.

N, mm, MPa. X along the strip, Y across it, Z up. The horizontal coordinate
of the output history counts load increments; it is not experimental time.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from mpi4py import MPI

from agentfem import amplitudes, boundary_models as bm, constitutive, constraints, mesh
from agentfem import models, operators, project, provenance, results, solvers, steps, studies
from agentfem.benchmarks.numisheet93 import measure_released_profile


def steel(table):
    strain, stress = np.loadtxt(table, delimiter=",", skiprows=1).T
    return constitutive.Hill48Plasticity(
        young=206000., poisson=0.30, plastic_strain=strain, yield_stress=stress,
        ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.))


def simulate(run, directory, *, until_mm=None, resume=None):
    # Blank: a symmetric half strip, 1 mm pitch and five through-thickness points.
    length, width, thickness, pitch, layers = 175.0, 5.0, 0.78, 1.0, 5
    stroke, increment, holder_force = 70.0, 0.125, 175.0
    seating_travel, clamp_increments = 0.014, 16
    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Use one MPI process for this frictional force-controlled project.")
    travel = amplitudes.UniformPath(start=1 + clamp_increments, extent=stroke, increment=increment)
    stop = stroke if until_mm is None else float(until_mm)
    if travel.index(stop) == 0:
        raise ValueError("Choose a positive punch travel.")
    nx = round(length / pitch)
    domain = mesh.rectangular_surface((0.0, 0.0, 0.0), (length, width, 0.0), (nx, 1), diagonal="10-01")
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(steel(directory / "steel.csv"))
    shell = operators.plastic_shell(model, thickness=thickness, layers=layers, local_gradients=True)

    # Plane bending and centreline symmetry; vertical displacement is free during forming.
    u, rotation = shell.displacement, shell.rotation
    all_nodes = mesh.everywhere()
    centre = mesh.face(domain, axis="x", value=0.0, name="centreline")
    model.fix(u, on=all_nodes, component="y")
    model.fix(rotation, on=all_nodes, components=("x", "z"))
    model.fix(u, on=centre, component="x")
    model.fix(rotation, on=centre, component="y")

    # Each rigid profile consists of two faces joined by a circular corner.
    # The normal law already uses half the thickness as clearance: apply it at the midsurface.
    die = bm.RoundedCorner((31.0, -5.39), ((-1, 0), (0, 1)), 5.0, name="die")
    punch = bm.RoundedCorner((20.0, 6.0), ((1, 0), (0, -1)), 5.0, name="punch")
    holder = bm.RoundedCorner((81.0, 5.39), ((1, 0), (0, -1)), 5.0, backstop=50.0, name="holder")
    normal = bm.ExponentialPressureOverclosure(clearance=thickness / 2, pressure_at_touch=5.0)
    friction = bm.penalty_coulomb_friction_law(coefficient=0.144, tangential_penalty=20.0)
    holder_control = partial(bm.ForceControlledTranslation, direction=(0., -1.),
                             initial_travel=seating_travel, force_atol=1.e-5)
    contact = partial(bm.ShellProfileContact.from_profile, axes=(0, 2), law=normal,
                      signed_offset=0., friction=friction, track_work=True)
    translate = bm.PrescribedRigidMotionSchedule.translation
    model.add_boundary_model(contact(die))
    punch_motion = translate((0.0, -stroke), start_time=travel.start, end_time=travel.end)
    model.add_boundary_model(contact(punch, motion=punch_motion))

    # Common Newton tolerances. The stage owns its loads, constraints and increment policy.
    def equilibrium(stage, increments, duration, *, amplitude=None, max_it=25):
        options = solvers.NonlinearSolverOptions(
            atol=1.e-7, rtol=1.e-10, max_it=max_it, factor_solver_type="mumps")
        return model.step(kind="nonlinear_static", target=shell, configuration=stage, name=stage.name,
                          duration=duration, incrementation=increments, solver_options=options,
                          amplitude=amplitude or amplitudes.constant(1.))

    inputs = provenance.scientific_input_manifest([directory / "case.py", directory / "steel.csv"])
    identity = inputs["fingerprint"]
    if resume is None:
        # 1. Seat the holder. The initial Newton guess puts the free sheet between the closing faces.
        seating = model.stage("Seat the holder")
        seating.activate_boundary(contact(holder, motion=translate((0.0, -seating_travel), end_time=1.0)))
        shell.guess_translation(component="z", value=-seating_travel / 2)
        seated = equilibrium(seating, steps.fixed(1), 1.0, max_it=80)
        seated.solve()
        seating_force = -seated.contact_resultant("holder").force[2]

        # 2. Increase compression to 175 N while the punch stays at its starting position.
        clamping = model.stage("Apply the holder force")
        force = amplitudes.tabular([1.0, travel.start], [seating_force, holder_force])
        ramp = holder_control(target=force, travel_bounds=(seating_travel, normal.clearance))
        clamping.activate_boundary(contact(holder, force_control=ramp))
        equilibrium(clamping, steps.fixed(clamp_increments), clamp_increments).solve()
    else:
        source = Path(resume)
        shell.load(source / "shell.json" if source.is_dir() else source, path_identity=identity)
    remaining = travel.remaining(shell.accepted_time, until=until_mm)

    # 3. The punch moves down; the holder floats under constant force. Write accepted states only.
    forming = model.stage("Draw over the die")
    constant = holder_control(target=holder_force, travel_bounds=(0., 0.45))
    forming.activate_boundary(contact(holder, force_control=constant))
    # At peak on restart, bind contact reactions without taking an extra increment.
    count = max(1, remaining)
    drawing = equilibrium(forming, steps.fixed(count), count)
    result = results.SimulationResult("Steel strip forming and springback")

    def checkpoint(state, mm):
        state.save(run.artifact(f"forming/states/stroke-{mm:g}/shell.json"), path_identity=identity)

    with results.UnifiedXDMFTimeSeries(
        run.artifact("results.xdmf"), primary_name="U", primary_semantic_name="Displacement"
    ) as writer:
        frames = results.AcceptedFields(
            writer.write_fields, section_fields={"equivalent_plastic_strain": range(1, layers + 1)}
        )
        frames(shell)
        if remaining:
            drawing.solve(accepted=frames.on_path(travel, every=1.0, until=stop, checkpoint=checkpoint))
        tools = (die.name, punch.name, holder.name)
        result.metadata["forming_tool_resultants"] = {
            name: drawing.contact_resultant(name).as_dict() for name in tools}
        for name in tools:
            result.add_quantity(f"{name}_work", drawing.contact_work(name), unit="N mm")

        if until_mm is None:
            # 4. Remove the tools and ramp their last tractions to zero. Retain only the
            # current vertical positions at the centreline's two ends to remove rigid motion.
            release = model.stage("Unload", inherit_model_boundaries=False)
            for name in tools:
                release.activate_load(drawing.frozen_contact_load(name))
            ends = mesh.plane("x", 0.) & (mesh.plane("y", 0.) | mesh.plane("y", width))
            anchor = constraints.hold_current(u, components="z", on=ends)
            release.activate_constraint(anchor, name="vertical anchors")
            policy = steps.automatic(
                initial=.1, maximum=.1, minimum=.1/128, cutback_factor=.5, growth_factor=1.4,
                fast_iterations=6, slow_iterations=15, max_increments=1280, max_cutbacks=7)
            unloading = equilibrium(release, policy, 1.0, amplitude=amplitudes.ramp(1.0, 0.0), max_it=80)
            unloading.solve(accepted=frames)
    writer.attach_to(
        result,
        units={"U": "mm", "UMAG": "mm", "UR_CELL": "rad", **dict.fromkeys(frames.processing, "1")},
        processing=frames.processing,
    )
    if until_mm is None:
        measure_edges(run, result, u.collapse(), length, width, nx, stroke)
    result.add_quantity("punch_stroke", stop, unit="mm")
    result.metadata.update(
        stage="released" if until_mm is None else "formed",
        frame_coordinate="accepted load-path coordinate (not seconds)",
    )
    return result


def measure_edges(run, result, displacement, length, width, nx, stroke):
    """Sample both material edges after release. Angles are signed in the XZ plane."""
    rows = []
    for y in (0.0, width):
        edge = results.sample_path(displacement, start=(0.0, y, 0.0), end=(length, y, 0.0), count=2 * nx + 1)
        current = edge.coordinates + edge.values
        rows.append(np.column_stack((edge.coordinates[:, :2], current[:, [0, 2]])))
    profile = run.artifact("forming/released-profile.csv")
    np.savetxt(profile, np.vstack(rows), delimiter=",", header="reference_x,reference_y,x,z", comments="")
    result.add_artifact("released-profile", profile)
    if (length, width, stroke) != (175.0, 5.0, 70.0):
        result.metadata["released_profile"] = {"not_evaluated": "Outside reference dimensions or stroke."}
        return
    try:
        measurement = measure_released_profile(profile)
    except ValueError as error:
        result.metadata["released_profile"] = {"not_evaluated": str(error)}
        return
    result.metadata["released_profile"] = measurement
    for edge, values in measurement["edges"].items():
        result.add_quantity(f"{edge}_flange_angle", values["outer_flange_deg"], unit="deg")
        result.add_quantity(f"{edge}_wall_angle", values["theta1_deg"], unit="deg")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--until", type=float, metavar="MM", help="Stop at this punch travel without unloading."
    )
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    run = project.current_run(project_root=directory)
    result = simulate(run, directory, until_mm=args.until, resume=args.resume)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
