# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Homogeneous Mooney–Rivlin paths. SI. Compare full stress histories, not the last frame."""
import argparse

import numpy as np
import ufl

from agentfem import (
    constitutive, elements, fields, mesh, models, project, results, solvers, studies, units, verification,
)
from agentfem.constitutive import hyperelasticity

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--load", choices=("tension", "biaxial", "shear", "solid"), default="tension")
parser.add_argument("--scale", type=float, default=1., help="Relative travel, e.g. 0.5 for a control")
parser.add_argument("--first-only", action="store_true", help="Negative control: drop the second invariant")
args = parser.parse_args()
run = project.current_run()
mode, scale = args.load, args.scale
if not 0 < scale <= 1:
    parser.error("Choose a positive travel fraction up to 1.")
c1, c2 = 183000., 3400.
material = dict(shear_modulus=2*(c1+c2),
                first_invariant_fraction=1. if args.first_only else c1/(c1+c2))
# Lateral surfaces of the solid are free; on the sheet sigma_zz vanishes.
if mode == "solid":
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 2, 2), cell_type="hexahedron")
    study = studies.static_solid(dimension=3, nonlinear=True)
    law = constitutive.mooney_rivlin(**material, bulk_modulus=2.e6 / 1.e-4)
    u = fields.displacement(domain)
else:
    width, height, cells, shape, fe = {
        "tension": (1., 1., (2, 2), "triangle", {"degree": 2}),
        "biaxial": (1., .5, (3, 1), "quadrilateral", {"element": elements.quad8_displacement_element()}),
        "shear": (1.8, 1., (5, 2), "quadrilateral", {}),
    }[mode]
    domain = mesh.rectangle((0., 0.), (width, height), cells, cell_type=shape)
    study = studies.static_solid(dimension=2, assumption="plane_stress", nonlinear=True)
    law = constitutive.mooney_rivlin_plane_stress(**material)
    u = fields.displacement(domain, **fe)
model = models.create(study=study, mesh=domain, units=units.si())
model.field(u)
model.material(law)


def plane(axis, value):
    return mesh.face(domain, axis=axis, value=value)


if mode == "solid":
    model.fix(u, on=plane("z", 0.), component="z")
    model.fix(u, on=plane("z", 1.), component="z", value=3*scale)
    model.fix(u, component="x", location=lambda x: np.isclose(x[0], 0.) & np.isclose(x[2], 0.))
    model.fix(u, component="y", location=lambda x: np.isclose(x[1], 0.) & np.isclose(x[2], 0.))
elif mode == "shear":
    # Ramp the perimeter to ux = gamma*y, uy = 0; interior nodes are free.
    perimeter = (
        mesh.plane("x", 0.) | mesh.plane("x", width)
        | mesh.plane("y", 0.) | mesh.plane("y", height)
    )
    model.prescribe(u, location=perimeter, component="x", profile=lambda x: 3*scale*x[1])
    model.fix(u, location=perimeter, component="y")
else:
    model.fix(u, on=plane("y", 0.), component="y")
    if mode == "tension":
        model.fix(u, on=plane("y", height), component="y", value=3*scale*height)
        model.fix(u, location=lambda x: np.isclose(x[0], 0.) & np.isclose(x[1], 0.), component="x")
    else:
        model.fix(u, on=plane("y", height), component="y", value=2*scale*height)
        model.fix(u, on=plane("x", 0.), component="x")
        model.fix(u, on=plane("x", width), component="x", value=10*scale*width)

n = 20 if mode == "shear" else 100
step = model.step(target=u, increments=n, progress=False,
                  solver_options=solvers.newton(relative_tolerance=1.e-11,
                                                absolute_tolerance=1.e-6, line_search=None))
F = hyperelasticity.deformation_gradient(u.value)
sigma = hyperelasticity.cauchy_stress(u.value, law)
# Average Cauchy stress over current volume (J dV0) for the compressible
# brick. For plane-stress sheets use reference area, not the in-plane
# Jacobian: the incompressible thickness stretch cancels the area change.
J = ufl.det(F) if mode == "solid" else 1.
pairs = [(0, 0), (1, 1), (0, 1)]
if mode == "solid":
    pairs += [(2, 2), (0, 2), (1, 2)]


times = np.linspace(0., 10., 21)
observed = []
with results.UnifiedXDMFTimeSeries(run.artifact("motion.xdmf")) as series:
    for t in times:
        if t:
            step.solve(until=t/10.)
        measure = float(results.integral(J, comm=domain.comm)) if mode == "solid" else width*height
        observed.append([float(results.integral(J*sigma[i, j], comm=domain.comm))/measure for i, j in pairs])
        series.write_fields(t, u.value)
observed = np.asarray(observed)
result = step.solve_result()
series.attach_to(result)
names = ["S"+"xyz"[i]+"xyz"[j] for i, j in pairs]
result.add_histories(times, dict(zip(names, observed.T)), units={k: "Pa" for k in names},
                     abscissa_name="load_time", abscissa_unit="1")

# Independent incompressible principal stresses. The reference always retains C2.
s = scale*times/10.
exact = np.zeros_like(observed)
if mode in ("tension", "solid"):
    stretch = 1.+3*s
    axis = 1 if mode == "tension" else 3
    exact[:, axis] = 2*(stretch**2-1/stretch)*(c1+c2/stretch)
elif mode == "biaxial":
    x, y = 1.+10*s, 1.+2*s
    z2 = 1/(x*y)**2
    exact[:, 0] = 2*(x*x-z2)*(c1+c2*y*y)
    exact[:, 1] = 2*(y*y-z2)*(c1+c2*x*x)
else:
    gamma = 3*s
    exact[:, 0] = 2*c1*gamma**2
    exact[:, 1] = -2*c2*gamma**2
    exact[:, 2] = 2*(c1+c2)*gamma
# Component maxima span all 21 stations. Both uniaxial tests normalize
# every component by the peak exact axial stress. Biaxial and shear use
# the absolute limit of 0.001 Pa, even for a zero reference component.
errors = np.max(np.abs(observed-exact), axis=0)
unit = "Pa"
if mode in ("tension", "solid"):
    errors /= np.max(exact[:, axis])
    unit = "1"
claims = []
for name, err in zip(names, errors):
    key = "max_error_"+name
    result.add_quantity(key, float(err), unit=unit)
    claims.append(verification.VerificationClaim.compare(
        name=key, observable=key, actual=float(err), expected=0., absolute_tolerance=.001,
        strict=True, reference=f"Cast3M Mooney {mode}: maximum component error [{unit}]",
    ))
result.add_verification(verification.report(*claims))
run.publish(result)
