# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""THER4M: three separate steady heat loads on a 1 × 4 × 6 m block.

The base stays at 10 °C. Heat enters by convection, imposed top flux or
generation in the upper layer. All other exposed faces are insulated.
Check temperatures at C4/D4 and the heat removed at the base."""

import argparse
from pathlib import Path

import numpy as np
from agentfem import operators, problems, project, results
from geometry import specimen

# x is the thin direction, y spans two columns and z the three layers.
depth, width = 1.0, 4.0  # m
levels = (0.0, 2.0, 4.0, 6.0)  # m, base to top
interface_z = levels[-2]  # source starts at the bottom of the upper layer
top_area = depth * width
C4, D4 = (depth, width, levels[-1]), (0.0, width, levels[-1])

# Each load acts alone. Positive flux or generation adds heat.
conductivity = 100.0  # W/(m K)
base_temperature = 10.0  # °C
film, ambient = 15.0, 200.0  # W/(m² K), °C
inward_flux = 20.0  # W/m²
density = 100.0  # W/m³, interpolated on the entire body by default

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--flux", type=float, default=inward_flux, help="Inward flux, W/m²")
control = parser.add_mutually_exclusive_group()
control.add_argument(
    "--omit-interface", action="store_true", help="Omit the shared source nodes"
)
control.add_argument(
    "--cell-source",
    action="store_true",
    help="Restrict heat generation to whole upper cells",
)
args = parser.parse_args()
run = project.current_run()
# 16 PY13, 2 CU20, 2 PR15 and 4 TE10 cells; two equal Q8 top faces.
xyz, body, top = specimen(depth=depth, width=width, levels=levels)
base = {int(i): base_temperature for i in np.flatnonzero(xyz[:, 2] == levels[0])}
# Six pyramids and one brick lie entirely above the cut. Only their
# 41 nodes carry the source, including shared nodes. Not every node
# at z = 4 belongs to one of those cells.
upper = {kind: (xyz[cells, 2] >= interface_z).all(axis=1) for kind, cells in body.items()}
source = np.zeros(len(xyz))
for kind, cells in body.items():
    source[cells[upper[kind]]] = density
if args.omit_interface:
    source[xyz[:, 2] == interface_z] = 0.0

flux_patch = operators.scalar_nodal_block("quad8", top["quad8"], coordinates=xyz, source=args.flux)


def solve(load):
    block = operators.scalar_nodal_block
    terms = []
    for kind, cells in body.items():
        if load == "source" and args.cell_source:
            selected = upper[kind]
            for subset, heat in ((cells[selected], density), (cells[~selected], 0.0)):
                if len(subset):
                    terms.append(
                        block(
                            kind, subset, coordinates=xyz, conductivity=conductivity, source=heat
                        )
                    )
        else:
            heat = source if load == "source" else 0.0
            terms.append(
                block(kind, cells, coordinates=xyz, conductivity=conductivity, source=heat)
            )
    if load == "convection":
        terms.append(
            block(
                "quad8",
                top["quad8"],
                coordinates=xyz,
                reaction=film,
                source=film * ambient,
            )
        )
    elif load == "flux":
        terms.append(flux_patch)
    # Two quad faces meet pairs of triangles. Reproduce only shared nodal ties.
    return problems.solve_nodal_blocks(
        terms, coordinates=xyz, prescribed=base, interface="shared_nodes"
    )


result = results.SimulationResult("ther4m", metadata={"interface": "shared_nodes"})
result.add_scientific_inputs(
    model=Path(__file__), geometry=Path(__file__).with_name("geometry.py"), **vars(args)
)
for load in ("convection", "flux", "source"):
    T, reactions, residual = solve(load)
    result.metadata[load] = {
        "converged": True,
        "relative_residual": float(residual),
        "tolerance": 1e-9,
    }
    result.add_table(
        load, run.artifact(load + ".csv"), np.c_[xyz, T, reactions],
        columns="x,y,z,T_C,reaction_W", required=True,
    )

    # The original deck reports C4 for convection, D4 otherwise.
    probe = C4 if load == "convection" else D4
    value = float(T[(xyz == probe).all(axis=1)].item())
    result.add_quantity(load + "_top", value, unit="degC")
    if load == "source":
        result.check_quantity(
            "source_top", expected=20.4, relative_tolerance=0.05,
            reference="ther4m.dgibi: D4 in Celsius",
        )

    # Integrate top convection independently with the exact Q8 face averages.
    skin = T[top["quad8"]]
    mean = np.mean(-skin[:, :4].sum(axis=1) / 12 + skin[:, 4:].sum(axis=1) / 3)
    expected = {
        "convection": top_area * film * (ambient - mean),
        "flux": top_area * args.flux,
        # Fixed to original mesh and source: 800 W above + 90 W from shared
        # nodes below z=4 m. The cell-only control still passes D4, not power.
        "source": 890.0,
    }[load]
    power = -float(np.sum(reactions))
    key = load + "_power"
    result.add_quantity(key, power, unit="W")
    result.check_quantity(
        key, expected=float(expected), absolute_tolerance=1e-9, relative_tolerance=1e-9,
        reference="Net input vs support heat removal",
    )

# Check the assembled flux, independently of the resulting temperature.
# Equal power can act at the wrong point; equal moments can hide redistribution.
watts = np.zeros(len(xyz))
watts[flux_patch.nodes] = flux_patch.assemble_vector()
for i, axis, span in ((0, "x", depth), (1, "y", width)):
    key = f"flux_{axis}_moment"
    result.add_quantity(key, float(watts @ xyz[:, i]), unit="W*m")
    result.check_quantity(
        key, expected=args.flux * top_area * span / 2,
        absolute_tolerance=1e-9 * span / 2, relative_tolerance=1e-9,
        reference="Uniform top flux: signed power times half the " + ("depth" if i == 0 else "width"),
    )

# Exact integrated Q8 shape functions on each of the two equal rectangles:
# four corners carry -1/12 each, four edge midpoints carry +1/3 each.
uniform = np.zeros(len(xyz))
face_power = args.flux * top_area / len(top["quad8"])
for face in top["quad8"]:
    uniform[face] += face_power * np.repeat((-1 / 12, 1 / 3), 4)
result.add_quantity("flux_nodal_error", float(np.max(abs(watts - uniform))), unit="W")
result.check_quantity(
    "flux_nodal_error", expected=0., absolute_tolerance=1e-9,
    reference="Uniform flux on two affine Q8 faces, including the shared edge",
)
run.publish(result)
