# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two restrained bars: thermal dilation switches the receiving face to 500 °C."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.special import erf

from agentfem import (
    constitutive,
    eigenstrains,
    elements,
    fields,
    mesh,
    models,
    project,
    results,
    studies,
    units,
    verification,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-expansion", action="store_true")
parser.add_argument("--young", type=float, default=2.0e11, help="Young's modulus in Pa")
args = parser.parse_args()
run = project.current_run()

# SI. The bars exchange no force. The hot boundary switches on while
# clearance remains; this is not a gap-closure or contact-pressure solve.
length, height, gap = 0.1, 0.01, 0.0002
switch_clearance = 0.0001  # m of remaining separation
reference_x = 0.12  # m, analytical P9 coordinate in the deck
cold, hot = 293.15, 773.15
alpha = 0.0 if args.no_expansion else 1.0e-5
steel = constitutive.thermoelastic(
    young=args.young,
    poisson=1.0e-5,
    thermal_expansion=alpha,
    reference_temperature=cold,
    conductivity=14.6,
    density=7800.0,
    specific_heat=460.0,
)
# Sample after each backward Euler increment (seconds). No interpolation
# between samples: a crossing at station i heats the next interval i → i+1.
stations = np.r_[0:81:5, 81:100, 100:151:5]


def loading(start, fixed_x, heated_x, switch):
    """March one bar from its uniform initial temperature over the given clock."""
    domain = mesh.rectangle(
        (start, 0.0), (start + length, height), (10, 1), cell_type="quadrilateral"
    )
    wall = mesh.face(domain, axis="x", value=fixed_x, tag=1)
    end = mesh.face(domain, axis="x", value=heated_x, tag=2)
    q8 = elements.quad8_displacement_element()

    heat = models.create(
        study=studies.transient_heat_transfer(dimension=2),
        mesh=domain,
        units=units.si(),
    )
    T = heat.field(
        fields.temperature(domain, element=elements.quad8_scalar_element(), value=cold)
    )
    heat.material(steel)
    heat.prescribed_temperature(T, cold, on=wall)

    solid = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        mesh=domain,
        units=units.si(),
    )
    u = solid.field(fields.displacement(domain, element=q8))
    solid.material(steel)
    solid.fix(u, on=wall, component="x")
    solid.fix(u, location=lambda x: np.ones(len(x[0]), dtype=bool), component="y")
    # THET uses the mean of adjacent corner temperatures on QUA8 midsides.
    T_linear = fields.temperature(domain, degree=1, value=cold)
    solid.eigenstrain(eigenstrains.thermal(T_linear))
    expansion = solid.step(target=u)

    # Two elements from the heated end: P9 on the right is the mesh
    # vertex at x = 0.1202 m, not the analytical location x = 0.12 m.
    probe = (0.8 * heated_x + 0.2 * fixed_x, 0.0)
    values = [(0.0, cold)]
    for (dt, turn_on), block in groupby(
        range(len(stations) - 1),
        key=lambda k: (stations[k + 1] - stations[k], k == switch),
    ):
        if turn_on:
            heat.prescribed_temperature(T, hot, on=end)
        size = len(list(block))
        step = heat.step(target=T, dt=float(dt), steps=size, progress=False)
        try:
            for index in range(1, size + 1):
                step.run(until_step=index)
                T_linear.value.interpolate(T.value)
                expansion.solve()
                tip = results.sample_cell_vertices(u.value[0], at=(heated_x, 0.0))
                temperature = results.sample_cell_vertices(
                    T.value, at=probe, reduction="mean"
                )
                values.append((tip, temperature))
        finally:
            step.close()
    return np.asarray(values).T


# Before the switch the right bar is cold and stationary. Only positive
# left-tip travel reduces the gap; the threshold is strict, not inclusive.
left_u, left_T = loading(0.0, 0.0, length, 0)
crossings = np.flatnonzero(left_u > gap - switch_clearance)
i = int(crossings[0]) if len(crossings) else None
right_u, P9 = loading(length + gap, 2 * length + gap, length + gap, i)

result = results.SimulationResult("thermal gap")
result.add_scientific_inputs(model=Path(__file__), young=args.young, alpha=alpha)
result.add_histories(
    stations,
    {
        "left_tip": left_u,
        "right_tip": right_u,
        "left_T": left_T - 273.15,
        "P9": P9 - 273.15,
    },
    units={"left_tip": "m", "right_tip": "m", "left_T": "degC", "P9": "degC"},
    abscissa_unit="s",
)
# The historical "closure" claim requires a thermal trigger and at least
# one later sample. A no-expansion control has no P9 score or event time.
observable_event = int(i is not None and i + 1 < len(stations))
result.add_quantity("triggered", observable_event, unit="1")
compare = verification.VerificationClaim.compare
claims = [
    compare(
        name="closure",
        observable="triggered",
        actual=observable_event,
        expected=1,
        reference="Nominal schedule requires closure and post-switch samples.",
    )
]
if observable_event:
    after = stations[i + 1 :] - stations[i]
    scale = 2 * np.sqrt(14.6 / (7800.0 * 460.0) * after)
    reference = 500.0 - 480.0 * erf((reference_x - length - gap) / scale) / erf(length / scale)
    error = float(100.0 * np.mean(abs((P9[i + 1 :] - 273.15 - reference) / reference)))
    result.add_quantity("event", float(stations[i]), unit="s")
    result.add_quantity("post_event_error", error, unit="%")
    claims.append(
        compare(
            name="post_event",
            observable="post_event_error",
            actual=error,
            expected=0.0,
            absolute_tolerance=5.0,
            reference="thme3.dgibi: mean relative error in Celsius",
        )
    )
result.add_verification(verification.report(*claims))
run.publish(result)
