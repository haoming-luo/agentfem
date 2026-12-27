# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Press and release a trapezoidal blank between two offset spherical tools.

Run on one JIT-enabled rank. Consistent units: mm, N, s, tonne.
One short dynamics example, not a quasi-static springback prediction.
"""
import numpy as np
from agentfem import (
    amplitudes, boundary_models as bm, constitutive, interactions, mesh,
    models, operators, studies,
)


def build(*, n=4, steps=400):
    domain = mesh.mapped_grid(
        axes=(np.linspace(0., 1., n+1), np.linspace(0., .6, n//2+1)),
        mapping=lambda p: np.vstack((p[0], p[1]*(1.-.2*p[0]), 0*p[0])),
        cell_type="quadrilateral")
    model = models.create(mesh=domain, study=studies.dynamic_solid(
        dimension=3, assumption="shell", method="explicit"))
    model.material(constitutive.Hill48Plasticity(
        young=100000., poisson=.3, plastic_strain=(0., 1.),
        yield_stress=(400., 20400.), ratios=(1.,)*6))
    sheet = operators.plastic_shell(model, thickness=.1, layers=5)
    clamp = mesh.where(lambda x: np.isclose(x[0], 0.), name="clamp")
    for field in (sheet.displacement, sheet.rotation):
        model.fix(field, on=clamp, components=("x", "y", "z"))

    law = interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(1.e5),
        friction=bm.penalty_coulomb_friction_law(.15, 2.e4))
    punch = bm.rigid_sphere((.78, .19, .81), .75)
    die = bm.rigid_sphere((.47, .31, -.61), .55)
    duration = 4.e-6
    t = np.array([0., .45, .65, 1.])*duration
    motion = (amplitudes.tabular(t, [0., .04, -.02, -.02]), amplitudes.constant(0.),
              amplitudes.tabular(t, [0., -.09, -.09, 0.]))
    model.add_boundary_model(law.shell_surface(punch, name="punch", side="top", translation=motion))
    model.add_boundary_model(law.shell_surface(die, name="die", side="bottom"))
    return model.step(target=sheet, density=1.e-8, dt=duration/steps, steps=steps)


if __name__ == "__main__":
    step = build()
    print("Initial gaps:", step.contact_preflight())

    def observe(sheet, fraction):
        if sheet.accepted_increment % 20 == 0:
            print("s:", sheet.accepted_time, "tool forces on sheet (N):",
                  {name: step.contact_resultant(name).force for name in step.contacts})

    step.solve(accepted=observe)
    print("Energy (N mm):", step.summary()["energy"])
