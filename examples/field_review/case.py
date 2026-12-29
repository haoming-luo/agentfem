"""Insulated 1 m × 0.2 m slab with 300 K at the left end.

Right end: 450 K by default (300 < T ≤ 600 K). Compare five midline probes
at x = 0.1, 0.3, 0.5, 0.7 and 0.9 m with the independent linear profile.
"""

import argparse
import numpy as np
from agentfem import (
    constitutive,
    fields,
    mesh,
    models,
    project,
    results,
    studies,
    verification,
    units,
)
from problem import DEFAULT_HOT, exact, request, signature, stations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hot", default=DEFAULT_HOT, type=float)
    hot = parser.parse_args().hot
    identity = signature.request_id(request(hot))
    run = project.current_run()
    domain = mesh.rectangle((0.0, 0.0), (1.0, 0.2), (20, 4), cell_type="quadrilateral")
    heat = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain, units=units.si())
    temperature = heat.field(fields.temperature(domain, value=300.0))
    heat.material(
        constitutive.thermoelastic(
            young=200.0e9,
            poisson=0.3,
            density=7800.0,
            thermal_expansion=1.0e-5,
            conductivity=32.0,
            specific_heat=560.0,
            reference_temperature=300.0,
        )
    )
    for i, value in enumerate((300.0, hot)):
        heat.prescribed_temperature(
            temperature,
            on=mesh.face(domain, axis="x", value=float(i), tag=i + 1),
            value=value,
        )
    simulation = heat.step(target=temperature).solve_result(
        output=run.artifact("temperature.xdmf"), strict_output=True
    )
    points = np.column_stack([stations, np.full_like(stations, 0.1)])
    observed = results.sample_points(temperature.value, points).ravel()
    residual = float(np.max(np.abs(observed - exact(hot))))
    simulation.metadata["field_request_id"] = identity
    simulation.add_quantity("maximum_probe_error", residual, unit="K")
    for i, t in enumerate(observed):
        simulation.add_quantity(f"T_{i}", float(t), unit="K")
    claim = verification.VerificationClaim.compare(
        name="slab_temperature",
        observable="maximum_probe_error",
        actual=residual,
        expected=0.0,
        absolute_tolerance=1.0e-7,
        reference="Steady homogeneous insulated slab, T=300+(T_right-300)x/L.",
    )
    simulation.add_verification(verification.report(claim))
    run.publish(simulation)


if __name__ == "__main__":
    main()
