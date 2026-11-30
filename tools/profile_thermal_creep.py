# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded attribution probe; instrumented time is not a speedup measurement."""

import argparse
import cProfile
import hashlib
import inspect
import json
from pathlib import Path
import pstats
import time

import numpy as np
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, units


def make_step(cells=4, increments=8, *, factor_solver=None):
    domain = mesh.cuboid((0.,0.,0.), (1.,1.,1.), (cells,cells,cells), cell_type="hexahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain, value=400.))
    elastic = constitutive.thermoelastic(young=2.e11, poisson=.3, density=4000.,
        thermal_expansion=1.e-5, conductivity=10., specific_heat=1000., reference_temperature=400.)
    model.material(constitutive.isotropic_arrhenius_power_law(elastic=elastic,
        coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.,
        reference_temperature=400., activation_energy=60000.))
    for component, axis in enumerate(("x","y","z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1), component=component)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.0005)
    u.value.interpolate(lambda x: np.asarray((.0005*x[0], -.00015*x[1], -.00015*x[2])))
    return model.step(target=u, temperature=temperature, duration=2., heat_fraction=.9,
        coupling_options={"heat_capacity_basis":"constant_stress"},
        incrementation=steps.fixed(increments), progress=False,
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-6,
            linear_solver=solvers.direct_solver(package=factor_solver)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--increments", type=int, default=8)
    parser.add_argument("--factor-solver", help="Explicit direct backend; omitted preserves PETSc selection.")
    args = parser.parse_args()
    started = time.perf_counter()
    step = make_step(args.cells, args.increments, factor_solver=args.factor_solver)
    construction = time.perf_counter()-started
    profile = cProfile.Profile()
    started = time.perf_counter()
    profile.runcall(step.solve)
    elapsed = time.perf_counter()-started
    profile.dump_stats(str(args.output.with_suffix(".pstats")))
    pstats.Stats(profile).sort_stats("cumulative").print_stats(30)
    from agentfem.constitutive.creep import IsotropicCreepMaterial
    kernel = Path(inspect.getfile(IsotropicCreepMaterial))
    report = {
        "scope":"instrumented 3D restrained Arrhenius creep with reversible heat",
        "cells":args.cells**3, "increments":len(step.accepted_increments),
        "accepted_time":step.accepted_time, "construction_seconds":construction,
        "instrumented_solve_seconds":elapsed,
        "material_kernel_sha256":hashlib.sha256(kernel.read_bytes()).hexdigest(),
        "requested_factor_solver":args.factor_solver,
        "maximum_temperature":float(np.max(step.temperature.value.x.array)),
        "total_outer_iterations":sum(row["outer_iterations"] for row in step._heat_coupling.history),
        "heat_balance_max":max(row["heat_balance_relative"] for row in step._heat_coupling.history),
        "note":"Attribution only; do not compare profiled time with ordinary wall time."
    }
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
