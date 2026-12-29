# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""THME3: when does free axial expansion turn on heating across an air gap?

Two plane-strain bars, no force transfer. Compare P9 after the switch with
the deck's temperature profile. Publish both tip displacements and both
temperature histories, not full fields. SI inputs; report temperatures in °C.
"""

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

# The inner ends face one another across the gap. Keep 0 < switch_clearance
# < gap: heat starts with clearance remaining, not at mechanical contact.
length, height, gap = 0.1, 0.01, 0.0002  # m
switch_clearance = 0.0001  # m
cells_along, cells_high = 10, 1  # QUA8 for heat and mechanics
probe_depth = 0.02  # m from each inner end; must coincide with a mesh vertex

cold, hot = 293.15, 773.15  # K, initial/wall and imposed inner-face temperatures
young, poisson = 2.0e11, 1.0e-5  # Pa, dimensionless
expansion_coefficient = 1.0e-5  # 1/K
conductivity, density, specific_heat = 14.6, 7800.0, 460.0  # W/(m K), kg/m³, J/(kg K)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-expansion", action="store_true", help="Disable the thermal trigger by setting α=0")
parser.add_argument("--young", type=float, default=young, help="Young's modulus in Pa")
parser.add_argument(
    "--switch-clearance", type=float, default=switch_clearance,
    help="Start heating when the remaining gap falls strictly below this distance in m.",
)
args = parser.parse_args()
switch_clearance = args.switch_clearance
run = project.current_run()

if not (0 < probe_depth < length and height > 0 and cells_along > 0 and cells_high > 0):
    raise ValueError("Use positive bar dimensions, cell counts and an interior probe.")
index = probe_depth * cells_along / length
if abs(index - round(index)) > 1.e-10:
    raise ValueError("Place the probe on a vertex: probe_depth must span whole axial cells.")
if not 0 < switch_clearance < gap:
    raise ValueError("The thermal switch requires a positive clearance below the initial gap.")
alpha = 0.0 if args.no_expansion else expansion_coefficient
steel = constitutive.thermoelastic(
    young=args.young,
    poisson=poisson,
    thermal_expansion=alpha,
    reference_temperature=cold,
    conductivity=conductivity,
    density=density,
    specific_heat=specific_heat,
)
# Sample after each backward Euler increment (seconds). No interpolation
# between samples: a crossing at station i heats the next interval i → i+1.
stations = np.r_[0:81:5, 81:100, 100:151:5]


def bar_history(*, fixed_x, heated_x, switch):
    """Cold, axially fixed outer wall; traction-free inner tip; insulated elsewhere."""
    start = min(fixed_x, heated_x)
    domain = mesh.rectangle(
        (start, 0.0), (start + length, height), (cells_along, cells_high),
        cell_type="quadrilateral",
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

    # Positive x points to the right for both bars; positive tip travel on
    # the left and negative on the right. P9 is at x = 0.1202 m by default.
    probe = (heated_x + np.sign(fixed_x - heated_x) * probe_depth, 0.0)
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
left_u, left_T = bar_history(fixed_x=0.0, heated_x=length, switch=0)
crossings = np.flatnonzero(left_u > gap - switch_clearance)
trigger = int(crossings[0]) if len(crossings) else None
right_u, P9 = bar_history(fixed_x=2 * length + gap, heated_x=length + gap, switch=trigger)

result = results.SimulationResult("thermal gap")
result.add_scientific_inputs(
    model=Path(__file__), young=args.young, alpha=alpha,
    gap=gap, switch_clearance=switch_clearance,
)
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
observable_event = int(trigger is not None and trigger + 1 < len(stations))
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
    # THME3 evaluates x=0.12 m, not the FE vertex x=0.1202 m. Keep that
    # offset only for the original thermal problem. After edits, evaluate
    # the same error-function profile at the actual probe using the new data.
    deck_profile = (
        (length, gap, probe_depth) == (0.1, 0.0002, 0.02)
        and (cold, hot, conductivity, density, specific_heat)
        == (293.15, 773.15, 14.6, 7800.0, 460.0)
    )
    depth = 0.12 - length - gap if deck_profile else probe_depth
    after = stations[trigger + 1 :] - stations[trigger]
    diffusivity = conductivity / (density * specific_heat)
    scale = 2 * np.sqrt(diffusivity * after)
    reference = (hot - 273.15) - (hot - cold) * erf(depth / scale) / erf(length / scale)
    if np.any(reference == 0):
        raise ValueError("THME3 relative error in °C is undefined at zero reference temperature.")
    observed = P9[trigger + 1 :] - 273.15
    error = float(100.0 * np.mean(abs((observed - reference) / reference)))
    result.add_quantity("event", float(stations[trigger]), unit="s")
    result.add_quantity("post_event_error", error, unit="%")
    claims.append(
        compare(
            name="post_event",
            observable="post_event_error",
            actual=error,
            expected=0.0,
            absolute_tolerance=5.0,
            reference=("thme3.dgibi: mean relative error in Celsius" if deck_profile
                       else "Edited problem: error-function profile at the FE probe depth, Celsius"),
        )
    )
result.add_verification(verification.report(*claims))
run.publish(result)
