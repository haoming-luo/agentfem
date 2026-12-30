# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Steady conduction: ther1 unit-depth plate, ther3 mixed solid, ther4 regular Q2 control.

Hold the base at 10 °C and insulate the sides. Compare three separate loads:
top convection, inward top flux and heat generation in the upper layer.
Report the top temperature and the heat removed at the base (SI, °C).
"""
import argparse
from pathlib import Path

import numpy as np
import ufl

from agentfem import fields, materials, mesh, models, operators, problems, project, results, studies
from agentfem.verification import VerificationClaim

# Three equal layers along y (plate) or z (solid). The source starts at
# the last layer. D2 = plate top centre; F4 = top centreline at x=0.
HEIGHT = 6.0  # m
LEVELS = (0., HEIGHT / 3, 2 * HEIGHT / 3, HEIGHT)
INTERFACE = LEVELS[-2]
WIDTH = 3.0  # m, ther1 and ther3
Q2_WIDTH = 4.0  # m, ther4 control
DEPTH = 1.0  # m, x span in both solids; plate has unit depth

# Isotropic Fourier law. Top flux is positive into the body.
K = 100.0  # W/(m K)
BASE, AMBIENT = 10.0, 200.0  # °C
FILM = 15.0  # W/(m² K)
INWARD_FLUX = 20.0  # W/m²
SOURCE_DENSITY = {"ther1": 10., "ther3": 2., "ther4": 2.}  # W/m³

# Independent reference data for the original meshes and loads. Do not
# rescale these integrals when changing the source, dimensions or mesh.
TOP_RTOL = {"ther1": .05, "ther3": .012, "ther4": .015}
NODAL_POWER = {"ther1": 90., "ther3": 17.25, "ther4": 56./3.}  # W
FIRST_MOMENT = {"ther1": 400., "ther3": 77.75, "ther4": 80. + 32./3.}  # W m


def plate():
    # A1,A2,A3, B1,...,D3. Basix orders a quad by tensor-product indices.
    xy = [[x, y] for y in LEVELS for x in (0., WIDTH / 2, WIDTH)]
    body = {
        "quadrilateral": [[0, 1, 3, 4], [1, 2, 4, 5], [6, 7, 9, 10], [7, 8, 10, 11]],
        "triangle": [[3, 4, 7], [4, 5, 7], [3, 7, 6], [5, 8, 7]],
    }
    return np.array(xy), body, {"interval": [[9, 10], [10, 11]]}, 10


def solid(split):
    # Four horizontal layers (A B F E D C); I1,J2,I3,J3 are interior nodes.
    xyz = [[x, y, z] for z in LEVELS for y in (0., WIDTH / 2, WIDTH) for x in (0., DEPTH)]
    for layer, fraction in ((0, .25), (1, .75), (2, .25), (2, .75)):
        centre = (LEVELS[layer] + LEVELS[layer + 1]) / 2
        xyz.append([DEPTH / 2, WIDTH * fraction, centre])
    pyramids = []
    for start, apex in [(0, 24), (8, 25), (12, 26)]:
        a, b, c, d, e, f, g, h = (start+i for i in (0, 1, 2, 3, 6, 7, 8, 9))
        for face in [(a,b,c,d), (e,g,f,h), (a,e,b,f), (c,d,g,h), (a,c,e,g), (b,f,d,h)]:
            pyramids.append([*face, apex])
    # Split the right upper brick into twelve tetrahedra about J3.
    triangles = [(15,16,14), (15,16,17), (17,22,16), (17,22,23),
                 (23,20,21), (23,20,22), (15,20,21), (15,20,14),
                 (15,23,17), (15,23,21), (14,22,16), (14,22,20)]
    body = {
        "pyramid": pyramids,
        "prism": [[3,4,2,9,10,8], [3,5,4,9,11,10]],
        "hexahedron": [[6,7,8,9,12,13,14,15]],
        "tetrahedron": [[*face, 27] for face in triangles],
    }
    if split:
        # Diagnostic only: triangulate three pyramid bases on the interface
        # diagonal already used by the adjoining prisms or tetrahedra.
        neighbours = {6: [(9, 10, 8), (9, 11, 10)], 7: triangles[:2], 15: triangles[6:8]}
        for index in sorted(neighbours, reverse=True):
            apex = pyramids.pop(index)[-1]
            body["tetrahedron"].extend([*face, apex] for face in neighbours[index])
    top = {"quadrilateral": [[18,19,20,21]], "triangle": triangles[4:6]}
    return np.array(xyz), body, top, 20


def nodal_power(T, density):
    # SOURCE on the full model: selected nodes also load adjacent cells.
    q = T.value.copy()
    z = T.space.mesh.geometry.dim - 1
    # A mapped interpolation point on the interface can lie a few ulps below it.
    eps = 64 * np.spacing(HEIGHT)
    q.interpolate(lambda x: density * (x[z] >= INTERFACE - eps))
    return q


def mixed(input_name, load, flux, density, nodal, split, *, affine=False):
    points, volumes, surface, probe = plate() if input_name == "ther1" else solid(split)
    blocks = []
    axis = points.shape[1]-1
    for kind, cells in volumes.items():
        domain = mesh.from_arrays(coordinates=points, cells=cells, cell_type=kind)
        T = fields.temperature(domain)
        power = None
        if load == "source" and nodal:
            power = operators.heat_source_vector(nodal_power(T, density), T)
        elif load == "source" and (points[cells, axis] >= INTERFACE).all(axis=1).any():
            upper = mesh.cells(domain, name="heated", where=lambda x: x[axis] >= INTERFACE)
            power = operators.heat_source_vector(density, T, measure=upper.measure)
        blocks.append((T, operators.conduction_operator(T, K), power))
    if load != "source":
        for kind, cells in surface.items():
            skin = mesh.from_arrays(coordinates=points, cells=cells, cell_type=kind)
            T = fields.temperature(skin)
            if load == "convection":
                exchange = operators.robin_operator(T, FILM, measure=ufl.dx)
                power = operators.robin_source_vector(T, FILM, AMBIENT, measure=ufl.dx)
            else:
                exchange, power = None, operators.source_vector(flux, T)
            blocks.append((T, exchange, power))
    base = {i: BASE for i in np.flatnonzero(points[:, -1] == 0.)}
    tol = 1.e-9
    # Original ther3 shares vertices but not face traces. Its power and
    # profile discrepancies are real. The controls change the mesh (--split)
    # or impose continuity on the original faces (--affine), never both.
    interface = "matching"
    if input_name == "ther3" and not split:
        interface = "affine" if affine else "vertices_only"
    values, reactions, residual = problems.solve_nodal_blocks(
        blocks, coordinates=points, prescribed=base, residual_tolerance=tol, interface=interface)
    return (points, values, float(values[probe]), -float(reactions.sum()),
            {"converged": residual <= tol, "relative_residual": residual, "tolerance": tol})


def quadratic_control(load, flux, density, nodal):
    # Same dimensions and heated layer as ther4; regular Q2 hexahedra only.
    domain = mesh.cuboid((0., 0., 0.), (DEPTH, Q2_WIDTH, HEIGHT), (1, 2, 3))
    model = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain)
    T = model.field(fields.temperature(domain, degree=2))
    model.material(materials.ThermalConductivity(K))
    model.prescribed_temperature(T, BASE + 273.15, on=mesh.face(domain, axis="z", value=0., tag=1))
    top = mesh.face(domain, axis="z", value=HEIGHT, tag=2)
    if load == "convection":
        model.convection(on=top, coefficient=FILM, ambient_temperature=AMBIENT + 273.15)
    elif load == "flux":
        model.heat_flux(flux, on=top)
    elif nodal:
        model.heat_source(nodal_power(T, density), target=T)
    else:
        upper = mesh.cells(domain, name="heated", where=lambda x: x[2] >= INTERFACE)
        model.heat_source(density, target=T, measure=upper.measure)
    step = model.step(target=T)
    solved = step.solve_result()
    probe = results.sample_points(T.value, [[0., Q2_WIDTH / 2, HEIGHT]]).item() - 273.15
    points, temperatures = results.nodal_values(T)
    _, reactions = results.nodal_values(step.reaction_field())
    return points, temperatures[:, 0] - 273.15, probe, -float(reactions.sum()), solved.metadata["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", choices=("ther1", "ther3", "ther4"), default="ther1")
    parser.add_argument("--flux", type=float, default=INWARD_FLUX, help="Inward heat flux in W/m²")
    parser.add_argument("--omit-source", action="store_true", help="Remove heat generation only, keeping its targets")
    parser.add_argument("--source", choices=("nodes", "cells"), default="nodes",
                        help="Full-model SOURCE interpolation or a cell-restricted control")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--split", action="store_true", help="Match three ther3 face diagonals")
    control.add_argument("--affine", action="store_true", help="Enforce common affine traces on ther3")
    args = parser.parse_args()
    if (args.split or args.affine) and args.input != "ther3":
        parser.error("Interface controls only apply to the mixed solid")
    nodal = args.source == "nodes"
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    area = {"ther1": WIDTH, "ther3": DEPTH * WIDTH, "ther4": DEPTH * Q2_WIDTH}[args.input]
    density = SOURCE_DENSITY[args.input]
    applied_density = 0. if args.omit_source else density
    result = results.SimulationResult(args.input, metadata={
        "mesh": {"ther1": "matching mixed linear plate",
                 "ther3": ("split interface control" if args.split else
                           "affine trace control" if args.affine else "nonmatching quad/triangle traces"),
                 "ther4": "regular Q2 control"}[args.input],
    })
    result.add_scientific_inputs(case_file=Path(__file__), **vars(args))
    claims = []

    def check(key, value, unit, reference, expected, *, rtol=0., atol=0.):
        result.add_quantity(key, value, unit=unit)
        claims.append(VerificationClaim.compare(
            name=key, observable=key, actual=value, expected=expected,
            reference=reference, relative_tolerance=rtol, absolute_tolerance=atol))

    for load in ("convection", "flux", "source"):
        if args.input == "ther4":
            points, values, top, power, solve = quadratic_control(
                load, flux=args.flux, density=applied_density, nodal=nodal)
        else:
            points, values, top, power, solve = mixed(
                args.input, load, flux=args.flux, density=applied_density, nodal=nodal,
                split=args.split, affine=args.affine)
        result.metadata[load] = solve
        columns = "x,y,T_C" if points.shape[1] == 2 else "x,y,z,T_C"
        result.add_table(load, run.artifact(load + ".csv"), np.c_[points, values],
                         columns=columns, required=True)

        # Independent through-thickness balance with insulation on the lateral faces.
        influx = {"convection": (AMBIENT-BASE)/(1/FILM + HEIGHT/K),
                  "flux": args.flux, "source": density*(HEIGHT-INTERFACE)}[load]
        z = points[:, -1]
        profile = BASE + influx*z/K
        target = BASE + influx*HEIGHT/K
        if load == "source":
            profile -= density*np.maximum(z-INTERFACE, 0.)**2/(2*K)
            target -= density*(HEIGHT-INTERFACE)**2/(2*K)
            if args.input != "ther1":
                # Keep the script's full-height reference despite its restricted source.
                target = BASE + density*HEIGHT**2/(2*K)
        check(load+"_top", top, "degC", args.input+".dgibi: top midpoint", target,
              rtol=TOP_RTOL[args.input])
        expected_power = area*influx
        if load == "source" and nodal:
            expected_power = NODAL_POWER[args.input]
            check("source_power", power, "W", "integral of nodal source", expected_power, rtol=1.e-9)
            # Test with z/k: top mean rise = integral(z*q)/(area*k)
            # for matching traces, independent of the interior temperature.
            if args.input == "ther1":
                mean = values[[9, 10, 11]] @ [.25, .5, .25]
            elif args.split or args.affine:
                # Half quadrilateral, half two equal triangles.
                quad_mean = values[[18, 19, 20, 21]].mean()
                triangle_mean = values[[23, 20, 21, 23, 20, 22]].mean()
                mean = quad_mean / 2 + triangle_mean / 2
            elif args.input == "ther4":
                mean = top  # laterally uniform Q2 control
            else:
                continue
            check("source_mean_rise", mean-BASE, "K", "first moment of volumetric power",
                  FIRST_MOMENT[args.input]/(area*K), atol=1.e-9)
            continue
        check(load+"_power", power, "W", "signed base heat removal", expected_power, rtol=1.e-9)
        error = float(np.max(np.abs(profile-values)))
        if load == "source" and args.input == "ther3":
            result.add_quantity("source_profile_error", error, unit="K")
        else:
            check(load+"_profile_error", error, "K", "1D insulated-side solution", 0., atol=1.e-9)
    result.verify("release", claims=claims, required_artifacts=result.artifacts)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
