# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Steady conduction on a distorted, rotated unit cube: Cast3M equ_chaleur3Dtet.

With no volumetric source, P1 tetrahedra (LINE) should reproduce the
affine temperature and P2 (QUAF) the same field plus sqrt(7) xy. Both
are harmonic: the mixed term has zero Laplacian in the body frame.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agentfem import constraints, fields, materials, mesh, models, project, results, solvers, studies
from agentfem.verification import VerificationClaim


def solve_patch(run, result, label, degree, eta, delta, omit_xy):
    # Dimensionless data. Distort only interior vertices, in x and y before rotation.
    domain = mesh.cuboid((0.,) * 3, (1.,) * 3, (3,) * 3, cell_type="tetrahedron")
    if domain.comm.size != 1:
        raise ValueError("This nodal reference uses one serial mesh.")
    vertices = domain.geometry.x
    interior = np.all((vertices > 0.) & (vertices < 1.), axis=1)
    cells = domain.topology.index_map(3).size_global
    sigma = .02 * (1. / cells) ** (1. / 3.)
    vertices[interior, :2] += np.random.default_rng(20000530).normal(
        0., sigma, (interior.sum(), 2)
    )
    model = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain)
    model.material(materials.ThermalConductivity(1.))
    temperature = model.field(fields.temperature(domain, degree=degree))

    # Analytic reference at every interpolation node in the original body frame.
    body, _ = results.nodal_values(temperature)
    x, y, z = body.T
    reference = np.sqrt(2.) * x + np.sqrt(3.) * y + np.sqrt(5.) * z + eta * x * y + delta
    axis = np.array([-.5, .5, .5])
    rotation = Rotation.from_rotvec(np.deg2rad(np.sqrt(360.)) * axis / np.linalg.norm(axis))
    shift = np.array([np.sqrt(2.), -np.sqrt(3.), np.sqrt(5.)])
    vertices[:] = rotation.apply(vertices) + shift

    # Dirichlet trace on all six faces. The unknown starts at zero.
    # Omitting xy alters only the QUAF trace, never its analytical target.
    def surface_temperature(points):
        local = rotation.apply(points.T - shift, inverse=True)
        linear = local @ np.sqrt([2., 3., 5.]) + delta
        return linear if omit_xy else linear + eta * local[:, 0] * local[:, 1]

    trace = temperature.value.copy()
    trace.interpolate(surface_temperature)
    surface = mesh.exterior_boundary(domain)
    model.constraint(constraints.hold_current(trace, on=surface, name="surface_temperature"))
    step = model.step(target=temperature, name=label, solver_options=solvers.direct_solver())
    solved = step.solve_result(output=run.artifact(f"{label}.xdmf"), strict_output=True)
    result.metadata[label] = solved.metadata["step"]
    result.add_field(f"T_{label}", temperature.value, unit="1")
    for key, path in solved.artifacts.items():
        result.add_artifact(f"{label}_{key}", path, required=True)

    # CALCERR2 is an unweighted nodal RMS, not a volume-integrated L2 norm.
    _, solved_nodes = results.nodal_values(temperature)
    values = solved_nodes[:, 0]  # includes the edge nodes of each P2 tetrahedron
    error = values - reference
    rms = np.sqrt(np.mean(error**2))
    result.add_quantity(f"{label}_nodes", values.size)
    result.add_quantity(f"{label}_mean", float(values.mean()), unit="1")
    result.add_quantity(f"{label}_max_error", float(np.max(np.abs(error))), unit="1")
    result.add_quantity(f"{label}_rms", float(rms), unit="1")
    return VerificationClaim.compare(
        name=f"{label}_nodal_rms", observable=f"{label}_rms",
        reference="equ_chaleur3Dtet.dgibi: harmonic polynomial, CALCERR2",
        actual=rms, expected=0., absolute_tolerance=1.e-14, strict=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=float, default=np.sqrt(1.5), help="Constant temperature offset")
    parser.add_argument("--omit-xy", action="store_true", help="Negative control: drop xy on the boundary")
    args = parser.parse_args()
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    result = results.SimulationResult("equ_chaleur3Dtet")
    result.add_scientific_inputs(source=Path(__file__), delta=args.delta, omit_xy=args.omit_xy)
    claims = [
        solve_patch(run, result, label, degree, eta, args.delta, args.omit_xy)
        for label, degree, eta in (("LINE", 1, 0.), ("QUAF", 2, np.sqrt(7.)))
    ]
    result.verify("release", claims=claims, required_artifacts=result.artifacts)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
