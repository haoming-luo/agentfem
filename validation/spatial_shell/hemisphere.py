# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Quarter-sheet stretch. Use the unmodified public SAX1 input as data (SI -> mm, MPa)."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from agentfem import (
    amplitudes,
    boundary_models as bm,
    constitutive,
    interactions,
    mesh,
    models,
    operators,
    results,
    solvers,
    steps,
    studies,
)

SHA = "a4409ee758ac4d6b5e232999a7abfcb3d02523605050fc34c60ec7334a3399c4"
# Approximate readings of Standard triangle markers in Figures 5–7.
# Four nominal strain samples at 10,20,30,40 mm, in percent.
REFERENCE = np.array(
    [
        [[8.6, 10.0, 5.5, 3.1], [6.5, 5.2, 2.3, 0.9]],
        [[15.0, 21.8, 21.0, 9.0], [11.4, 11.3, 8.4, 3.4]],
        [[17.8, 28.0, 38.0, 14.5], [13.5, 14.1, 13.8, 6.5]],
    ]
)


def sheet(a):
    x, y = a
    return 59.18 * np.stack(
        [x * np.sqrt(1.0 - 0.5 * y * y), y * np.sqrt(1.0 - 0.5 * x * x), np.zeros_like(x)]
    )


def build(path, n, penalty):
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected 2025 thinsheetstretching_sax1.inp")
    table = path.read_text().split("*PLASTIC")[1].split("*")[0]
    stress, strain = np.loadtxt(table.splitlines(), delimiter=",").T
    axis = np.linspace(0.0, 1.0, n + 1)
    grid = mesh.mapped_grid(axes=(axis, axis), cell_type="quadrilateral", mapping=sheet)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid)
    model.material(
        constitutive.Hill48Plasticity(
            young=206800.0,
            poisson=0.3,
            plastic_strain=tuple(strain),
            yield_stress=tuple(stress / 1e6),
            ratios=(1.0,) * 6,
        )
    )
    shell = operators.plastic_shell(model, thickness=0.85, layers=9)
    # SAX1 deck fixes outer translation, leaves edge rotation free.
    rim = mesh.where(lambda x: np.isclose(np.hypot(x[0], x[1]), 59.18), name="rim")
    model.fix(shell.displacement, on=rim, components=("x", "y", "z"))
    for axis, other in [("x", "y"), ("y", "x")]:
        symmetry = mesh.plane(axis, 0.0)
        model.fix(shell.displacement, on=symmetry, component=axis)
        model.fix(shell.rotation, on=symmetry, components=(other, "z"))
    prop = interactions.ContactProperty(
        normal=bm.frictionless_penalty_contact_law(penalty),
        friction=bm.penalty_coulomb_friction_law(0.275, 500.0),
    )
    punch = bm.rigid_sphere((0.0, 0.0, 51.225), 50.8)
    die = bm.rigid_torus((0.0, 0.0, -6.775), (0.0, 0.0, 1.0), 59.18, 6.35)
    motion = bm.PrescribedRigidMotionSchedule.translation((0.0, 0.0, -34.5), end_time=34.5)
    model.add_boundary_model(prop.shell_surface(punch, name="cap", side="top", motion=motion))
    model.add_boundary_model(prop.shell_surface(die, name="die", side="bottom"))
    return model, shell


def membrane(shell, n):
    # Nominal midsurface strains along a material radius. Average the two
    # symmetry axes. Report the gauge spacing with each comparison.
    r = np.linspace(0.0, 59.18, n + 1)
    values = []
    for axis in (0, 1):
        p = np.zeros((len(r), 3))
        p[:, axis] = r
        dx = results.sample_points(shell.displacement.collapse(), p)
        radial = np.linalg.norm(np.diff(p + dx, axis=0), axis=1) / np.diff(r) - 1.0
        hoop = dx[1:, axis] / r[1:]
        grid = [10, 20, 30, 40]
        values.append([np.interp(grid, (r[1:] + r[:-1]) / 2, radial), np.interp(grid, r[1:], hoop)])
    return 100 * np.mean(values, axis=0)


def run(path, n=16, penalty=200000.0, *, qualify=True, accepted=None):
    model, shell = build(path, n, penalty)
    reports = []
    for i, d in enumerate([18.6, 28.5, 34.5]):
        length = d - shell.accepted_time
        opts = solvers.NonlinearSolverOptions(
            atol=1.0e-6, rtol=1.0e-10, max_it=30, factor_solver_type="mumps"
        )
        policy = steps.automatic(
            initial=0.05 / length,
            maximum=0.25 / length,
            minimum=1.0e-5 / length,
            max_increments=2500,
            max_cutbacks=64,
        )
        step = model.step(
            kind="nonlinear_static",
            target=shell,
            amplitude=amplitudes.constant(1.0),
            duration=length,
            incrementation=policy,
            solver_options=opts,
        )
        if i == 0 and accepted is not None:
            accepted(shell, step)
        penetrations = []

        def log(s, f, step=step, penetrations=penetrations):
            penetrations.append(
                max(0.0, *(-step.contact_samples(name)["gap"].min() for name in step.contacts))
            )
            if accepted is not None:
                accepted(s,step)
            print(s.accepted_time, step.contact_resultant("cap").force[2], flush=True)

        step.solve(accepted=log)
        values = membrane(shell, n)
        report = dict(
            n=n,
            stroke=d,
            penalty=penalty,
            nominal_percent=values.tolist(),
            max_penetration=float(max(penetrations)),
            max_error_pp=float(abs(values - REFERENCE[i]).max()),
            rmse_pp=np.sqrt(np.mean((values - REFERENCE[i]) ** 2)),
        )
        reports.append(report)
        print(json.dumps(report), flush=True)
    if qualify:
        for row in reports:
            if row["rmse_pp"] > 1.5 or row["max_error_pp"] > 3.0 or row["max_penetration"] > 0.0085:
                raise RuntimeError(f"Unqualified hemisphere comparison at {row['stroke']} mm.")
    return reports


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
