# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Press and release a trapezoidal blank between two offset spherical tools.

Run on one JIT-enabled rank. Consistent units: mm, N, s, tonne.
One short dynamics example, not a quasi-static springback prediction.
"""
from pathlib import Path

import numpy as np
from agentfem import (
    amplitudes, boundary_models as bm, constitutive, interactions, mesh,
    models, operators, project, results, studies, units,
)


LAYERS = 5


def build(*, n=4, steps=400, thickness=.1, friction=.15, duration=4.e-6,
          contact_degree=4, thickness_mode="fixed_nominal"):
    domain = mesh.mapped_grid(
        axes=(np.linspace(0., 1., n+1), np.linspace(0., .6, n//2+1)),
        mapping=lambda p: np.vstack((p[0], p[1]*(1.-.2*p[0]), 0*p[0])),
        cell_type="quadrilateral")
    model = models.create(mesh=domain, units=units.n_mm_mpa(), study=studies.dynamic_solid(
        dimension=3, assumption="shell", method="explicit"))
    model.material(constitutive.Hill48Plasticity(
        young=100000., poisson=.3, plastic_strain=(0., 1.),
        yield_stress=(400., 20400.), ratios=(1.,)*6))
    sheet = operators.plastic_shell(model, thickness=thickness, layers=LAYERS)
    clamp = mesh.where(lambda x: np.isclose(x[0], 0.), name="clamp")
    for field in (sheet.displacement, sheet.rotation):
        model.fix(field, on=clamp, components=("x", "y", "z"))

    law = interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(1.e5),
        friction=bm.penalty_coulomb_friction_law(friction, 2.e4))
    punch = bm.rigid_sphere((.78, .19, .81), .75)
    die = bm.rigid_sphere((.47, .31, -.61), .55)
    # Press, slide at full depth, then lift. The die stays fixed.
    t = np.array([0., .45, .65, 1.])*duration
    motion = (amplitudes.tabular(t, [0., .04, -.02, -.02]), amplitudes.constant(0.),
              amplitudes.tabular(t, [0., -.09, -.09, 0.]))
    model.add_boundary_model(law.shell_surface(
        punch, name="punch", side="top", translation=motion,
        quadrature_degree=contact_degree, thickness_mode=thickness_mode))
    model.add_boundary_model(law.shell_surface(
        die, name="die", side="bottom", quadrature_degree=contact_degree, thickness_mode=thickness_mode))
    return model.step(target=sheet, density=1.e-8, dt=duration/steps, steps=steps)


def main():
    run, stop, resume = project.station_run(
        __file__, unit="INCREMENT", description=__doc__,
        until_help="Save after the indicated increment (default: complete the press and release).")
    step = build()
    sheet = step.shell
    if resume:
        step.load(resume, path_identity="press-v1")
    end = step.steps if stop is None else int(stop)
    if stop is not None and (end != stop or not 0 < end <= step.steps):
        raise ValueError(f"Choose an integer stop from 1 to {step.steps}.")
    if end <= sheet.accepted_increment:
        raise ValueError("Stop must follow the saved increment.")

    result = results.SimulationResult("Dynamic press and release")
    times, forces = [], []
    with results.AcceptedFields.shell_series(
        result, run.artifact("sheet.xdmf"), length_unit="mm",
        section_fields={"equivalent_plastic_strain": range(1, LAYERS+1)},
    ) as frames:
        record = frames.with_tools(step, run.artifact("tools"), result=result)
        record(sheet)

        def observe(state, fraction):
            # Forces act on the sheet. Preserve sign and the physical clock.
            times.append(state.accepted_time)
            forces.append([step.contact_resultant(k).force[2] for k in ("punch", "die")])
            if state.accepted_increment % 20 == 0 or state.accepted_increment == end:
                record(state, fraction)

        step.solve(until=end, accepted=observe)

    for name, values in zip(("punch_Fz", "die_Fz"), np.asarray(forces).T, strict=True):
        result.add_history(name, times, values, unit="N", abscissa_unit="s")
    if end < step.steps:
        path = run.artifact("restart/press.json")
        step.save(path, path_identity="press-v1")
        result.add_artifact("press_checkpoint", path)
    result.metadata["dynamics"] = step.summary()
    result.add_quantity("accepted_increment", end, unit="1")
    result.add_quantity("internal_work", step.energy["internal_work"], unit="N mm")
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
