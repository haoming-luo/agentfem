# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Cast3M tran9 / tran11: forced cooling of a clad cylindrical wall."""
import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import ufl
from dolfinx import fem

from agentfem import (
    fields, materials, mesh, operators, problems, project, results, solvers, studies, verification,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--deck", type=Path, required=True, help="Path to the unmodified .dgibi input")
parser.add_argument("--full", action="store_true",
                    help="92 × 25 s to 2300 s, TRIO mean error <1%% (default: 14 × 50 s to 700 s, <1.5%%)")
control = parser.add_mutually_exclusive_group()
control.add_argument("--half-swing", action="store_true", help="Halve fluid excursions from 287 °C")
control.add_argument("--insulated", action="store_true", help="Negative control: remove convection")
args = parser.parse_args()
digest = hashlib.sha256(args.deck.read_bytes()).hexdigest()
pinned = {
    "tran9": "f9495e2209356e3eba15f91dd877f6446cf5b3fe9dc90d7565efff38db2b1cbf",
    "tran11": "f158b401b8eab3d1db95f6ae1de2912726da41baaa1da37003f8518040d41df1",
}
deck = args.deck.stem
if args.deck.suffix != ".dgibi" or digest != pinned.get(deck):
    parser.error("Use tran9.dgibi or tran11.dgibi at Cast3M 66c53ced, without line-ending changes.")
source = args.deck.read_text(encoding="latin-1")


def table(name):
    """Only read numeric PROG lists from the identified input. Never execute it."""
    data = re.search(rf"\b{name}=PROG([^;]+);", source)[1]
    return np.array(data.split(), dtype=float)


run = project.current_run()
dt, steps, limit = (25., 92, .01) if args.full else (50., 14, .015)
# SI, one axial layer. The deck gives radial widths in mm: REVET (OBJ1
# and OBJ2) has one 1.5 mm cell and six 1 mm cells; MBASE starts there.
height = .005
clad_mm = np.repeat([1.5, 1.], [1, 6])
base_mm = np.repeat([1., 2., 3., 5., 10.], [12, 1, 2, 2, 17])
widths_mm = np.r_[clad_mm, base_mm]
radii = 1.994 + np.r_[0., widths_mm.cumsum()] / 1000
interface_index = len(clad_mm)
interface_radius = radii[interface_index]
np.testing.assert_allclose(
    [interface_radius - radii[0], radii[-1] - interface_radius],
    [7.5e-3, 200.e-3], rtol=0., atol=1.e-12,
    err_msg="The cladding and base metal must span 7.5 mm and 200 mm.",
)
domain = mesh.mapped_grid(axes=(radii, [0., height]), cell_type="quadrilateral")
inner = mesh.face(domain, axis="x", value=radii[0])
r = ufl.SpatialCoordinate(domain)[0]
knots = table("LTEMP") + 273.15
capacity = [table(f"LCAPA{i}") * 1.e6 for i in (1, 2)]  # J/(m³ K), already includes density
conductivity = [table(f"LCOND{i}") * 10. for i in (1, 2)]  # W/(m K)
time = table("LINST")
film = table("LCECH") * (0. if args.insulated else 1000.)  # W/(m² K)
initial = 287. + 273.15
fluid = initial + (.5 if args.half_swing else 1.) * (table("LTEXT") - 287.)

T = fields.temperature(domain, value=initial)
now, v = T.value, T.test
old, older = now.copy(), now.copy()
h, ambient, dupont = (fem.Constant(domain, 0.) for _ in range(3))


def load(t):
    # tran11 = backward Euler. tran9 starts with the same implicit step;
    # then DUPONT2 uses midpoint loads and extrapolated material properties.
    midpoint = deck == "tran9" and t > dt
    stage = t - .5 * dt if midpoint else t
    dupont.value = float(midpoint)
    h.value = np.interp(stage, time, film)
    ambient.value = np.interp(stage, time, fluid)


# For a trial T[n+1], old = T[n] and older = T[n−1]. After its Euler
# start, tran9 extrapolates properties from both accepted states but
# evaluates conduction and film fluxes at 0.75 T[n+1] + 0.25 T[n−1].
material_T = (1 - dupont)*now + dupont*(1.5*old - .5*older)
flux_T = now + .25*dupont*(older - now)


def across_wall(data):
    clad, base = (materials.TemperaturePropertyTable(
        knots, values, extrapolation="constant").ufl_value(material_T) for values in data)
    return ufl.conditional(ufl.lt(r, interface_radius), clad, base)


storage = across_wall(capacity) * (now - old) / dt
conduction = across_wall(conductivity) * ufl.dot(ufl.grad(flux_T), ufl.grad(v))
outflow = h * (flux_T - ambient)
area = 2 * np.pi * r
balance = ((storage*v + conduction)*area*ufl.dx(metadata={"quadrature_degree": 3})
           + outflow*v*area*inner.measure)  # all other faces insulated


class WallHistory:
    """Only accepted steps advance the two-step thermal history."""

    def __init__(self):
        self.last = now.x.array.copy()
        self.profiles = []
        self.points = np.column_stack((radii, np.full_like(radii, height)))

    def evaluate(self, state):
        # The step has already advanced old. Save the prior accepted field
        # into the live coefficient older before replacing our snapshot.
        older.x.array[:] = self.last
        self.last[:] = state.x.array
        self.profiles.append(results.sample_points(state, self.points).ravel())
        return {}


history = WallHistory()
step = problems.nonlinear_first_order_transient_run(
    residual=operators.from_ufl(balance, name="axisymmetric_heat", role="residual"),
    current=now, previous=old, dt=dt, steps=steps, update_load=load,
    study=studies.transient_heat_transfer(dimension=2), history_monitor=history,
    solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-8),
    progress=False, save_every=1,
)
result = step.solve_result(output=run.artifact("temperature.xdmf"))
temperatures = np.stack(history.profiles)
clock = dt*np.arange(steps+1)
np.testing.assert_equal(temperatures.shape, (steps+1, radii.size))
result.metadata.update(deck=deck, source_sha256=digest, full=args.full,
                       half_swing=args.half_swing, insulated=args.insulated)
result.add_history("radial_profile", clock, temperatures, unit="K")
result.add_quantity("radii", radii, unit="m")

# Independent radial integration (2-point Gauss in every Q1 interval).
# The input uses staged capacity times delta T, not an enthalpy difference.
xi = .5 + .5*np.polynomial.legendre.leggauss(2)[0]


def gauss(values):
    return values[..., :-1, None]*(1-xi) + values[..., 1:, None]*xi


times = clock[1:].copy()
material = temperatures[1:].copy()
wall = temperatures[1:, 0].copy()
if deck == "tran9":
    times[1:] -= dt/2
    material[1:] = 1.5*temperatures[1:-1] - .5*temperatures[:-2]
    wall[1:] = .75*temperatures[2:, 0] + .25*temperatures[:-2, 0]
if material.min() < knots[0] or material.max() > knots[-1]:
    raise ValueError("Material temperature left its tabulated range.")
C = np.where(gauss(radii) < interface_radius, *[np.interp(gauss(material), knots, c) for c in capacity])
volume = np.pi*height*gauss(radii)*np.diff(radii)[:, None]
stored = np.sum(volume*C*gauss(np.diff(temperatures, axis=0)), axis=(1, 2))
heat_in = (dt*2*np.pi*radii[0]*height*np.interp(times, time, film)
           * (np.interp(times, time, fluid) - wall))
result.add_history("heat_in", clock[1:], heat_in, unit="J")
result.add_history("storage", clock[1:], stored, unit="J")
check = verification.VerificationClaim.compare
error = float(np.max(np.abs(heat_in-stored)))
result.add_quantity("imbalance", error, unit="J")
claims = [check(name="energy", observable="imbalance", expected=0., actual=error,
                absolute_tolerance=1.e-7*max(1., np.max(abs(heat_in))),
                reference="Signed film heat equals discrete storage on every step")]
# Only --full reaches the two late TRIO profiles. In either run compare
# the signed temperatures in °C, not ratios of absolute temperatures in K.
for i, t in enumerate((300, 700, 1100, 2300), 1):
    if t > clock[-1]:
        continue
    values = temperatures[int(t/dt)] - 273.15
    result.add_quantity(f"inner_{t}", values[0], unit="degC")
    if args.half_swing:
        continue  # The TRIO reference is not for this altered coolant history.
    reference = np.r_[table(f"TRI{i}A"), table(f"TRI{i}B")]
    np.testing.assert_equal(reference.shape, values.shape)
    relative = np.abs((values - reference) / reference)
    result.add_quantity(f"mean_{t}", relative.mean(), unit="1")
    result.add_quantity(f"max_{t}", relative.max(), unit="1")
    claims.append(check(name=f"profile_{t}", observable=f"mean_{t}", expected=0.,
                        actual=relative.mean(), absolute_tolerance=limit, strict=True,
                        reference=f"{deck} TRIO, 42 points at {t} s, relative errors in degC"))
result.add_verification(verification.report(*claims))
run.publish(result)
