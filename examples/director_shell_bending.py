# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""First bending period of a clamped strip. Requires the native Q4 extension.

Run on one rank: python director_shell_bending.py --output bending
Open bending/fields.xdmf for the motion and simulation-result.json for the check.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from dolfinx import fem
from agentfem import constitutive, mesh, models, operators, results, studies, units, verification


def run(output):
    # mm, N, s, tonne. Zero Poisson ratio isolates cylindrical bending.
    length, width, thickness = 100., 10., 2.
    young, density = 100_000., 8.e-9
    panel = mesh.mapped_grid(
        axes=(np.linspace(0., length, 21), [0., width]), cell_type="quadrilateral",
        mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))))
    study = studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")
    model = models.create(study=study, mesh=panel, units=units.n_mm_mpa())
    model.material(constitutive.Hill48Plasticity(
        young=young, poisson=0., ratios=(1.,)*6,  # isotropic J2
        plastic_strain=(0., .1), yield_stress=(200., 250.)))
    sheet = operators.director_shell(model, thickness=thickness, layers=7,
                                     hourglass=.05, shear_factor=5./6)
    root = mesh.face(panel, axis="x", value=0., name="root")
    model.fix(sheet.displacement, on=root)
    model.fix(sheet.rotation, on=root)

    # Start flat. Give the tip +10 mm/s with a smooth cantilever profile;
    # rotation about y is minus the transverse slope. No subsequent load.
    speed = 10.
    velocity = fem.Function(sheet.space)

    def initial_rates(x):
        s = x[0]/length
        vz = speed*s**2*(3.-s)/2
        wy = -speed/length*(3.*s-1.5*s**2)
        return np.vstack((0.*s, 0.*s, vz)), np.vstack((0.*s, wy, 0.*s))

    velocity.sub(0).interpolate(lambda x: initial_rates(x)[0])
    velocity.sub(1).interpolate(lambda x: initial_rates(x)[1])
    step = model.step(target=sheet, density=density, initial_velocity=velocity,
                      dt=1.e-7, steps=100_000)  # 10 ms, no mass scaling

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = results.SimulationResult("Free bending of a cantilever strip")
    tip, trace = [[length, width/2, 0.]], []
    with results.AcceptedFields.shell_series(result, output/"fields.xdmf", length_unit="mm") as frames:
        def observe(state, fraction=None):
            frames(state)
            trace.append(float(results.sample_points(state.displacement, tip)[0, 2]))

        observe(step)
        step.solve(accepted=observe, every=500)
    result.add_history("tip_z", frames.times, trace, unit="mm", abscissa_unit="s")

    # First upward return through zero. The reference is the slender, elastic
    # Euler–Bernoulli limit; the Q4 model retains shear and rotary inertia.
    crossings = [i for i in range(1, len(trace)) if trace[i-1] < 0. <= trace[i]]
    if len(crossings) != 1 or step.state.energy["plastic_work"] != 0.:
        raise RuntimeError("Expected one full elastic bending cycle in the observation window.")
    i = crossings[0]
    period = float(np.interp(0., trace[i-1:i+1], frames.times[i-1:i+1]))
    omega = (1.8751040687/length)**2 * np.sqrt(young*thickness**2/(12*density))
    reference = 2*np.pi/omega
    claim = verification.VerificationClaim.compare(
        name="first_bending_period", observable="period_s", actual=period,
        expected=reference, relative_tolerance=.01,
        reference="Euler-Bernoulli cantilever, first root of cosh(b) cos(b) = -1.")
    result.add_verification(verification.report(claim))
    result.add_quantity("period", period, unit="s")
    result.write_manifest(output/"simulation-result.json", include_histories=True)
    if claim.status != "passed":
        raise RuntimeError("First period differs from the slender-beam limit by more than 1%.")
    return dict(period_s=period, reference_s=reference, relative_error=abs(period/reference-1.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("bending"))
    print(json.dumps(run(parser.parse_args().output)))
