# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""NAFEMS T3: sinusoidal temperature on a bar with insulated long sides."""
import argparse

import numpy as np

from agentfem import (
    amplitudes, constitutive, elements, fields, mesh, models, operators, project,
    results, studies, units, verification,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--deck", choices=["tran10", "tran12", "tran13", "tran14"], default="tran10")
parser.add_argument("--peak", type=float, default=100., help="Temperature swing in K")
parser.add_argument("--omit-capacity", action="store_true", help="Negative control: omit 200 J/(kg K)")
args = parser.parse_args()
if not np.isfinite(args.peak) or args.peak <= 0:
    parser.error("Use a finite positive temperature amplitude.")
run = project.current_run()
# Same bar and loading; only the element, mesh and operator split vary.
cells, nx, interpolation = {
    "tran10": ("quadrilateral", 10, {}),
    "tran12": ("triangle", 10, {}),
    "tran13": ("quadrilateral", 20, {"element": elements.quad8_scalar_element()}),
    "tran14": ("triangle", 10, {"degree": 2}),
}[args.deck]
split = args.deck != "tran10"
length, base_K = .1, 273.15  # m, K
domain = mesh.rectangle((0., 0.), (length, .01), (nx, 1), cell_type=cells)
model = models.create(study=studies.transient_heat_transfer(dimension=2),
                      mesh=domain, units=units.si())
T = model.field(fields.temperature(domain, value=base_K, **interpolation))
# Either route gives k = 35 W/(m K) and volumetric capacity rho * 440.5 J/(m³ K).
# The material takes specific heat; the added capacity operator takes rho * cp.
rho = 7200.  # kg/m³
model.material(constitutive.thermoelastic(
    young=1.e9, poisson=.3, thermal_expansion=0., reference_temperature=base_K,
    conductivity=20. if split else 35., density=rho,
    specific_heat=240.5 if split or args.omit_capacity else 440.5))
C, K = model.heat_capacity(T), model.conduction(T)
if split:
    K = operators.combine(K, operators.heat_conduction_operator(T, 15.), name="conductivity")
    if not args.omit_capacity:
        C = operators.combine(C, operators.heat_capacity_operator(T, rho*200.), name="capacity")

# Positive half-wave tabulated over 0–40 s; T3 measures the rise at 32 s.
time = np.arange(41.)
wave = amplitudes.tabular(time, base_K + args.peak*np.sin(np.pi*time/40))
cold = model.prescribed_temperature(T, base_K, on=mesh.face(domain, axis="x", value=0.))
hot = model.prescribed_temperature(T, wave, on=mesh.face(domain, axis="x", value=length))
step = model.step(target=T, dt=1., steps=32, C=C, K=K, save_every=1, progress=False)
result = step.solve_result(output=run.artifact("bar.xdmf"), history=[
    results.probe_history("probe", at=(.08, 0.), unit="K"),
    results.heat_reaction_history("left", on=cold, unit="W/m"),
    results.heat_reaction_history("right", on=hot, unit="W/m"),
])
result.metadata["deck"] = args.deck
h = result.histories
end = float(h["probe"].latest - base_K)
clock = h["probe"].abscissa
np.testing.assert_array_equal(clock, np.arange(33))
storage_rate = np.diff(h["thermal_content"].values) / np.diff(clock)
residual = storage_rate - h["left"].values[1:] - h["right"].values[1:]
error = float(np.max(np.abs(residual)))
result.add_quantity("T_C", end, unit="degC")
result.add_quantity("imbalance", error, unit="W/m")
check = verification.VerificationClaim.compare
result.add_verification(verification.report(
    check(name="temperature", observable="T_C", actual=end, expected=36.6*args.peak/100.,
          absolute_tolerance=.05*36.6*abs(args.peak)/100.,
          reference="T3 at 80 mm and 32 s; linear scaling for changed amplitude"),
    check(name="rate_balance", observable="imbalance", actual=error, expected=0.,
          absolute_tolerance=1.e-6, reference="Storage rate equals signed support powers"),
))
run.publish(result)
