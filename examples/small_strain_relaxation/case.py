"""Ramp, hold, then unload a small-strain solid over two physical seconds."""

import argparse
from agentfem import amplitudes, fields, mesh, models, project, results, steps, studies, units
from material import StandardLinearSolid


def main(*, relaxation_time=1.):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restart", help="Accepted .checkpoint.json from this same project."
    )
    parser.add_argument(
        "--material-point",
        action="store_true",
        help="Record one accepted integration-point history.",
    )
    args = parser.parse_args()
    run = project.current_run()
    domain = mesh.cuboid((0.0, 0.0, 0.0), (1.0, 0.2, 0.2), (4, 2, 2))
    model = models.create(
        study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain,
        units=units.si(),
    )
    u = model.field(fields.displacement(domain))
    # Moduli in Pa; relaxation time in s. Ramp 0–0.5 s, hold to 1.5 s, unload to 2 s.
    model.material(StandardLinearSolid(
        bulk=1000., equilibrium_shear=100., branch_shear=200., relaxation_time=relaxation_time,
    ))
    for axis, component, length in (("x", 0, 1.0), ("y", 1, 0.2), ("z", 2, 0.2)):
        for location in (0.0, length):
            model.fix(
                u,
                on=mesh.face(domain, axis=axis, value=location),
                component=component,
                value=0.002 if axis == "x" and location == 1.0 else 0.0,
            )
    step = model.step(
        target=u,
        duration=2.0,
        time_unit="s",
        material_points=(results.material_point("sample", cell=0),)
        if args.material_point
        else (),
        incrementation=steps.fixed(16),
        amplitude=amplitudes.tabular([0.0, 0.25, 0.75, 1.0], [0.0, 1.0, 1.0, 0.0]),
    )
    if args.restart:
        step.load_checkpoint(args.restart)
    # This checkpoint is a real mid-path restart point, not another solver loop.
    if step.accepted_load_factor < 0.5:
        step.solve(until=0.5)
        step.save_checkpoint(run.artifact("midpoint"))
    result = step.solve_result(output=run.artifact("results.xdmf"))
    step.save_checkpoint(run.artifact("final"))
    for checkpoint in step.checkpoints:
        result.add_checkpoint(checkpoint)
    result.metadata["scientific_scope"] = (
        "Synthetic isothermal small-strain relaxation; not calibrated service-life data."
    )
    run.publish(result)


if __name__ == "__main__":
    main()
