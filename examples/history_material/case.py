"""One structural workflow, two replaceable local history laws."""

import argparse

from agentfem import (
    amplitudes,
    checkpointing,
    constitutive,
    fields,
    histories,
    mesh,
    models,
    project,
    results,
    steps,
    studies,
)
from material import HistoryMaterial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--material", choices=("viscoelastic", "damage"), default="viscoelastic"
    )
    parser.add_argument("--restart", default=None)
    parser.add_argument("--temperature-cycle", action="store_true",
                        help="Apply the synthetic uniform heating/cooling history (kelvin).")
    parser.add_argument("--material-point", action="store_true",
                        help="Record raw accepted tensors and state at original cell 0, quadrature point 0.")
    parser.add_argument(
        "--output-every", type=int, default=1,
        help="Save fields every N accepted increments; also save segment endpoints.",
    )
    parser.add_argument(
        "--until",
        type=float,
        default=1.0,
        help="Stop at this normalized path coordinate (0 < value <= 1).",
    )
    parser.add_argument(
        "--assumption", choices=("plane_strain", "plane_stress"), default="plane_strain"
    )
    args = parser.parse_args()
    run = project.current_run()
    domain = mesh.rectangle((0.0, 0.0), (1.0, 1.0), (8, 8))
    model = models.create(
        study=studies.static_solid(
            dimension=2, assumption=args.assumption, nonlinear=True
        ),
        mesh=domain,
        name="history_material_plate",
    )
    u = model.field(fields.displacement(domain))
    # Synthetic parameters in a common stress unit. Only the selected law
    # evolves: a relaxing branch (time in s) or irreversible scalar damage.
    mechanism = (dict(branch=30., relaxation_time=.4) if args.material == "viscoelastic"
                 else dict(damage_rate=2.))
    model.material(HistoryMaterial(
        mechanism=args.material, lame=100., shear=50., **mechanism,
        thermal_expansion=1.e-4 if args.temperature_cycle else 0., reference_temperature=300.,
    ))
    model.clamp(u, on=mesh.face(domain, axis="x", value=0.0))
    model.fix(u, on=mesh.face(domain, axis="x", value=1.0), component=0, value=0.12)
    # Fractional times scale with duration; the temperature history uses seconds.
    duration = 2.0
    cycle = amplitudes.tabular((0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 1.0, 1.0, -0.2, 0.0))
    temperature = None
    if args.temperature_cycle:
        temperature = histories.temperature(300.0)
        for time, kelvin in ((0., 300.), (.3*duration, 360.), (.7*duration, 360.), (duration, 300.)):
            temperature.record(time, kelvin)
    step = model.step(
        target=u,
        duration=duration,
        time_unit="s",
        temperature=temperature,
        material_points=(results.material_point("sample", cell=0),) if args.material_point else (),
        amplitude=cycle,
        incrementation=steps.fixed(16),
        output=run.artifact("results.xdmf"),
        output_every=args.output_every,
        checkpoint=checkpointing.every(
            4, directory=run.artifact("checkpoints"), keep_last=2
        ),
        plane_stress=(
            constitutive.PlaneStressReduction(symmetry="reflection_symmetric")
            if args.assumption == "plane_stress"
            else None
        ),
    )
    if args.restart:
        step.load_checkpoint(args.restart)
    result = step.solve_result(until=args.until)
    checkpoint = step.save_checkpoint(
        run.artifact("final.npz" if result.status == "completed" else "accepted.npz")
    )
    result.add_checkpoint(step.checkpoints[-1])
    result.add_artifact("restart", checkpoint)
    result.metadata["scientific_scope"] = (
        f"Educational finite-strain {args.assumption}; unit reference thickness; synthetic material, not hydrogel calibration or general energy closure."
    )
    run.publish(result)


if __name__ == "__main__":
    main()
