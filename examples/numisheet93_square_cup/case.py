# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""NUMISHEET '93 square cup. Quarter symmetry, N, mm, MPa. X is rolling direction."""
from pathlib import Path

import numpy as np

from agentfem import amplitudes, boundary_models as bm, constitutive, interactions, mesh
from agentfem import models, operators, project, results, solvers, steps, studies


YIELD_MODEL = "Hill48"


def build(n=28, *, normal=12000., tangential=2400.):
    axis = np.linspace(0., 75., n + 1)
    grid = mesh.mapped_grid(axes=(axis, axis), cell_type="quadrilateral",
                            mapping=lambda p: np.vstack((p, 0.*p[0])))
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid)
    ep = np.r_[0., np.geomspace(.0001, 1., 110)]
    steel = dict(young=206000., poisson=.3, plastic_strain=tuple(ep),
                 yield_stress=tuple(565.32*(.007117+ep)**.2589))
    ratios = dict(r0=1.79, r45=1.51, r90=2.27)
    if YIELD_MODEL == "Hill48":
        hill = constitutive.Hill48Plasticity
        model.material(hill(**steel, ratios=hill.ratios_from_lankford(**ratios)))
    elif YIELD_MODEL == "Barlat89":
        model.material(constitutive.BarlatLianPlasticity(**steel, **ratios, exponent=6))
    else:
        raise ValueError("Choose Hill48 or Barlat89.")
    shell = operators.plastic_shell(model, thickness=.78, layers=5)
    for axis, other in [("x", "y"), ("y", "x")]:
        edge = mesh.plane(axis, 0.)
        model.fix(shell.displacement, on=edge, component=axis)
        model.fix(shell.rotation, on=edge, components=(other, "z"))

    punch = bm.RoundedPrism(center=(0, 0, .39), size=(70, 70), corner_radius=10,
                            edge_radius=8, normal_z=-1, name="punch")
    die = bm.RoundedPrism(center=(0, 0, -.39), size=(74, 74), corner_radius=12,
                          edge_radius=5, normal_z=1, aperture=True, name="die")
    holder = bm.RoundedPrism(center=(0, 0, .39), size=(84, 84), corner_radius=17,
                             edge_radius=0, normal_z=-1, aperture=True, name="holder")
    contact = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(normal),
                                           friction=bm.penalty_coulomb_friction_law(.144, tangential))

    # Seat to one quarter of 16.6 kN, then hold that force while drawing 40 mm.
    zero = amplitudes.constant(0.)
    drive = amplitudes.tabular([0., 1., 41.], [0., 0., -40.])
    force = amplitudes.tabular([0., 1., 41.], [0., 4150., 4150.])
    # Initial Newton guess only. Two penalty interfaces, about 3900 mm² per side.
    closure = 2.*4150./(3900.*normal)
    control = interactions.ForceControlledTranslation((0., 0., -1.), force, (-5., .1), closure, .01)
    shell.guess_translation(component="z", value=-closure/2)
    # Nearly incompressible sheet. Both faces follow the changing gauge.
    mode = "isochoric"
    model.add_boundary_model(contact.shell_surface(
        punch, name="punch", side="top", thickness_mode=mode, translation=(zero, zero, drive)))
    model.add_boundary_model(contact.shell_surface(
        holder, name="holder", side="top", thickness_mode=mode, force_control=control))
    model.add_boundary_model(contact.shell_surface(die, name="die", side="bottom", thickness_mode=mode))
    return model, shell


def main():
    run, stop, resume = project.station_run(__file__, unit="mm", description=__doc__,
                                             until_help="Stop at 15 mm to checkpoint or draw to 40 mm.")
    if stop not in (None, 15., 40.) or (resume and stop == 15.):
        raise ValueError("Choose 15 or 40 mm. A 15 mm restart continues to 40 mm.")
    model, shell = build()
    stages = [("seat", 1., 1., 1.), ("draw15", 15., .02, .18), ("draw40", 25., .08, .18)]
    if resume:
        shell.load(resume, path_identity="square-cup")
        if shell.accepted_time != 16.:
            raise ValueError("Resume from the 15 mm station.")
        stages = stages[2:]
    elif stop == 15.:
        stages = stages[:2]
    result = results.SimulationResult("Square cup drawing")
    result.add_scientific_inputs(case=Path(__file__))
    layers = {"equivalent_plastic_strain": range(1, 6)}
    solver = solvers.NonlinearSolverOptions(atol=1.e-5, rtol=1.e-10, max_it=32)
    with results.AcceptedFields.shell_series(result, run.artifact("results.xdmf"),
                                             length_unit="mm", section_fields=layers) as frames:
        for name, duration, initial, maximum in stages:
            policy = steps.automatic(initial=initial/duration, maximum=maximum/duration,
                                     minimum=1.e-7, max_cutbacks=18, max_increments=5000,
                                     slow_iterations=19, fast_iterations=10)
            step = model.step(kind="nonlinear_static", target=shell, amplitude=amplitudes.constant(1.),
                              duration=duration, incrementation=policy, solver_options=solver)
            record = frames.with_tools(step, run.artifact(name), result=result, prefix=name+"_")
            if name == "seat":
                record(shell)
            step.solve(accepted=record)
            if name == "draw15":
                checkpoint = run.artifact("restart/draw15.json")
                shell.save(checkpoint, path_identity="square-cup")
                result.add_artifact("restart_draw15", checkpoint)

    # Inward displacement of two edge midpoints and projection of the corner on the diagonal.
    points = np.array([[75., 0., 0.], [0., 75., 0.], [75., 75., 0.]])
    x, y, corner = results.sample_points(shell.displacement.collapse(), points)
    result.add_quantity("stroke", shell.accepted_time - 1., unit="mm")
    result.add_quantity("Dx", -x[0], unit="mm")
    result.add_quantity("Dy", -y[1], unit="mm")
    result.add_quantity("Dd", -sum(corner[:2])/np.sqrt(2.), unit="mm")
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
