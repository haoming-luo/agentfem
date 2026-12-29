# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""NAFEMS T4 / ther8. Plate heated below, cooled at the right and top."""
import argparse
import math

from agentfem import elements, fields, materials, mesh, models, project, results, studies, units

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rise", type=float, default=100., help="Bottom temperature above ambient, K")
parser.add_argument("--omit-side", action="store_true", help="Negative control: insulate the right side")
args = parser.parse_args()
if not math.isfinite(args.rise) or args.rise <= 0:
    parser.error("Use a finite positive temperature rise.")
run = project.current_run()
# Dimensions in m. The left edge is insulated; the right and top exchange
# heat with air at 273.15 K. The T4 reference is specific to this geometry.
width, height = .6, 1.
station = (width, .2)
domain = mesh.rectangle((0., 0.), (width, height), (3, 5), cell_type="quadrilateral")
model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain, units=units.si())
T = model.field(fields.temperature(domain, element=elements.quad8_scalar_element()))
ambient = 273.15
model.material(materials.ThermalConductivity(52.))  # W/(m K)
model.prescribed_temperature(T, ambient + args.rise, on=mesh.face(domain, axis="y", value=0.))
top = mesh.face(domain, axis="y", value=height, tag=2)
right = mesh.face(domain, axis="x", value=width, tag=3)
for surface in ([top] if args.omit_side else [top, right]):
    model.convection(on=surface, coefficient=750., ambient_temperature=ambient)  # W/(m² K)

result = model.step(target=T).solve_result(output=run.artifact("plate.xdmf"), strict_output=True)
rise = float(results.probe(T.value, at=station) - ambient)
result.add_quantity("temperature_rise", rise, unit="K")
result.check_quantity(
    "temperature_rise", name="T4", expected=18.3*args.rise/100.,
    absolute_tolerance=.05*18.3*abs(args.rise)/100.,
    reference="ther8.dgibi: (0.6,0.2) m; linear temperature scaling for changed input")
run.publish(result)
