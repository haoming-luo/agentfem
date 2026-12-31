# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Monotone +Z extension of a three-brick bar: test the true tensile curve with Hencky J2 (SI)."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from agentfem import (
    constitutive,
    fields,
    mesh,
    models,
    project,
    results,
    solvers,
    steps,
    studies,
    units,
    verification,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--travel", type=float, default=0.6, help="Top displacement in m")
parser.add_argument(
    "--engineering", action="store_true", help="Negative control: omit conversion"
)
args = parser.parse_args()
if not 0 < args.travel <= 0.6:
    parser.error("Use a positive travel within the supplied curve (at most 0.6 m).")
run = project.current_run()

# Convert engineering points to log strain and true stress before fitting.
# --engineering changes only the material, never the comparison curve.
strain = np.array([0.0, 0.002, 0.2])
stress = np.array([0.0, 420.0e6, 420.0e6 + (0.2 - 0.002) * 1.0e9])
true_strain, true_stress = np.log1p(strain), stress * (1 + strain)
eps, sig = (strain, stress) if args.engineering else (true_strain, true_stress)
nu = 0.3
young = sig[1] / eps[1]
hardening = (sig[2] - sig[1]) / (eps[2] - sig[2] / young)
material = constitutive.finite_strain_j2_logarithmic(
    young=young, poisson=nu, yield_stress=sig[1], hardening_modulus=hardening
)

length, axial_cells = 3.0, 3
increments, final_factor = 100, 0.2
domain = mesh.cuboid(
    (0.0, 0.0, 0.0), (1.0, 1.0, length), (1, 1, axial_cells), cell_type="hexahedron"
)
model = models.create(
    study=studies.static_solid(dimension=3, nonlinear=True),
    mesh=domain,
    units=units.si(),
)
u = model.field(fields.displacement(domain))
model.material(material)
base = mesh.face(domain, axis="z", value=0.0, tag=1)
top = mesh.face(domain, axis="z", value=length, tag=2)
model.fix(u, on=base, component=2)
model.fix(u, location=lambda x: np.all(np.isclose(x, 0.0), axis=0), component=0)
model.fix(
    u, location=lambda x: np.isclose(x[1], 0.0) & np.isclose(x[2], 0.0), component=1
)
model.fix(u, on=top, component=2, value=args.travel)
step = model.step(
    target=u,
    incrementation=steps.fixed(increments),
    quadrature_degree=2,
    progress=False,
    solver_options=solvers.newton(
        relative_tolerance=1e-10, absolute_tolerance=1e-6, maximum_iterations=25
    ),
)

# The deck stops at load factor 0.2, not 0.2 s. Its nominal top travel
# is 3 m × 0.2 = 0.6 m. --travel changes the stroke, not this axis.
clock = np.arange(increments + 1) * (final_factor / increments)
curves = np.zeros((len(clock), 6))
# Save Cauchy stress, PEEQ and deformation gradient at all 24 Gauss
# points (2 × 2 × 2 per Hex8), including the undeformed initial state.
point_count = axial_cells * 8
points = {
    "S": [np.zeros((point_count, 3, 3))],
    "PEEQ": [np.zeros(point_count)],
    "F": [np.tile(np.eye(3), (point_count, 1, 1))],
}
for n in range(1, increments + 1):
    step.solve(until=n / increments)
    if len(step.accepted_increments) != n:
        raise RuntimeError("The accepted path does not match the requested increments.")
    frame = step.snapshots[-1].fields
    for key, history in points.items():
        history.append(frame[key].values.reshape(history[0].shape).copy())
    s = points["S"][-1]
    p = points["PEEQ"][-1]
    e = (s[:, 2, 2] - nu * (s[:, 0, 0] + s[:, 1, 1])) / young
    # The first three columns are independent spatial maxima. The last
    # three are corner travel and signed +Z reactions on the two end faces.
    curves[n] = (
        np.max(abs(p + e)),
        np.max(frame["MISES"].values),
        np.max(p),
        results.sample_cell_vertices(u.value[2], at=(0.0, 0.0, length)),
        results.reaction_resultant(step, on=top, component=2),
        results.reaction_resultant(step, on=base, component=2),
    )
# Compare at PEEQ plus recovered elastic axial strain, not at the load
# factor. Normalize stress by the sampled peak, area by the full input curve.
eeq, mises = curves.T[:2]
reference = np.interp(eeq, true_strain, true_stress)
delta = reference - mises
errors = {
    "stress": np.max(abs(delta)) / np.max(reference),
    "area": abs(trapezoid(delta, eeq)) / trapezoid(true_stress, true_strain),
}
result = results.SimulationResult("Uniaxial extension")
result.add_scientific_inputs(
    model=Path(__file__), travel=args.travel, engineering=args.engineering
)
channels = {
    "eeq": "1",
    "mises": "Pa",
    "peak_PEEQ": "1",
    "uz": "m",
    "top_force": "N",
    "base_force": "N",
}
result.add_histories(
    clock,
    dict(zip(channels, curves.T, strict=True)) | points,
    units=channels | {"S": "Pa", "PEEQ": "1", "F": "1"},
    abscissa_name="load_factor",
    abscissa_unit="1",
)
claims = []
for name, error in errors.items():
    result.add_quantity(name, float(error), unit="1")
    claims.append(
        verification.VerificationClaim.compare(
            name=name,
            observable=name,
            actual=float(error),
            expected=0.0,
            absolute_tolerance=0.01,
            reference="gdep5.dgibi, rational tensile curve",
        )
    )
result.add_verification(verification.report(*claims))
run.publish(result)
