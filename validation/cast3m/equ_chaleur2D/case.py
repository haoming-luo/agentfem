# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-free steady conduction on a distorted unit square (dimensionless).

Cast3M equ_chaleur2D, FE subset. Can each element recover the prescribed
harmonic temperature after rigid motion? Independently, does each iterative
solve satisfy the assembled equations to the deck's residual tolerance?
"""

import argparse
from pathlib import Path

import numpy as np

from agentfem import constraints, fields, materials, mesh, models, project, results, solvers, studies
from agentfem.verification import VerificationClaim

# Geometry and boundary data in the *body* frame. No source or interior
# constraint: the harmonic extension of the four edge traces is unique.
SIDE = 1.0
DIVISIONS = (4, 5, 6, 7)  # bottom, right, top, left
DISTORTION = 0.1  # Gaussian standard deviation in shortest-edge intervals
SEED = 19990209
ANGLE_DEG = np.sqrt(360.)
SHIFT = np.array([np.sqrt(2.), -np.sqrt(3.)])

# Dimensionless T = a x + b y + γ x y + δ. LAPN takes alpha, not the
# unused mu from the deck's introduction. Only QUAF has a mixed term.
CONDUCTIVITY = np.sqrt(2.)
SLOPES = np.sqrt([2., 3.])
QUADRATIC_XY = np.sqrt(5.)
OFFSET = np.sqrt(1.5)


def square_patches():
    """One perturbed quadrilateral mesh and its four-way MACR subdivision."""
    gmsh = mesh.require_gmsh()
    if gmsh.isInitialized():
        raise RuntimeError("Run in a fresh process to avoid modifying an existing Gmsh model.")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("square")
        geo, grid = gmsh.model.geo, gmsh.model.mesh
        corners = ((0., 0.), (SIDE, 0.), (SIDE, SIDE), (0., SIDE))
        points = [geo.addPoint(x, y, 0.) for x, y in corners]
        edges = [geo.addLine(p, q) for p, q in zip(points, points[1:] + points[:1])]
        surface = geo.addPlaneSurface([geo.addCurveLoop(edges)])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface])
        for edge, count in zip(edges, DIVISIONS, strict=True):
            grid.setTransfiniteCurve(edge, count + 1)
        grid.setRecombine(2, surface)
        grid.setAlgorithm(2, surface, 8)
        grid.generate(2)
        counts = tuple(len(grid.getElements(1, e)[1][0]) for e in edges)
        if counts != DIVISIONS or list(grid.getElementTypes(2)) != [3]:
            raise ValueError(f"Expected a QUA4 patch with edge intervals {DIVISIONS}.")
        nodes, xyz, _ = grid.getNodes(2, surface, includeBoundary=False)
        coords = xyz.reshape(-1, 3)
        coords[:, :2] += np.random.default_rng(SEED).normal(
            0., DISTORTION * SIDE / max(DIVISIONS), (len(nodes), 2)
        )
        for node, point in zip(nodes, coords):
            grid.setNode(node, point, [])
        elements = grid.getElements(2, surface)[1][0]
        if not np.all(grid.getElementQualities(elements, "minDetJac") > 0.):
            raise ValueError("The perturbed patch contains an invalid quadrilateral.")
        base = mesh.import_gmsh_model(gmsh.model, gdim=2).domain
        grid.refine()
        macro = mesh.import_gmsh_model(gmsh.model, gdim=2).domain
        return base, macro
    finally:
        gmsh.finalize()


def true_relative_residual(prepared, temperature):
    """KRES CALRES=0: recompute ||A T − b||₂ / ||b||₂, not a KSP estimate."""
    rhs = prepared.ksp.getRhs()
    defect = rhs.duplicate()
    try:
        prepared.matrix.mult(temperature.value.x.petsc_vec, defect)
        defect.axpy(-1., rhs)
        return defect.norm() / rhs.norm()
    finally:
        defect.destroy()


def solve_patch(run, result, domain, label, *, degree, gamma, delta, omit_xy, rtol):
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    model.material(materials.ThermalConductivity(CONDUCTIVITY))
    temperature = model.field(fields.temperature(domain, degree=degree))
    # LINE and MACR reproduce an affine field; QUAF adds the harmonic xy term.
    # Freeze the reference in body coordinates before moving the mesh.
    body, _ = results.nodal_values(temperature)
    x, y = body.T
    reference = SLOPES[0] * x + SLOPES[1] * y + gamma * x * y + delta
    angle = np.deg2rad(ANGLE_DEG)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    vertices = domain.geometry.x[:, :2]
    vertices[:] = vertices @ rotation.T + SHIFT

    def prescribed(points):
        # Undo the rigid motion *only* to evaluate the prescribed trace.
        local = (points[:2].T - SHIFT) @ rotation
        linear = local @ SLOPES + delta
        return linear if omit_xy else linear + gamma * local[:, 0] * local[:, 1]

    trace = temperature.value.copy()
    trace.interpolate(prescribed)
    model.constraint(constraints.hold_current(trace, on=mesh.exterior_boundary(domain),
                                              name="edge_temperature"))
    result.add_quantity(f"{label}_nodes", len(body))
    return compare_solvers(run, result, model, temperature, label, reference, rtol)


def compare_solvers(run, result, model, temperature, label, reference, rtol):
    """Compare the same boundary problem ten ways, without reusing the solution."""
    claims = []
    # Start every solve at zero. Save the final (LU) field on each mesh.
    for method, preconditioners in (("cg", ("none", "jacobi", "icc")),
                                    ("bcgs", ("none", "jacobi", "ilu")),
                                    ("gmres", ("none", "jacobi", "ilu")),
                                    ("direct", ("lu",))):
        for pc in preconditioners:
            name = f"{label}_{method}_{pc}"
            direct = method == "direct"
            options = solvers.direct_solver() if direct else solvers.LinearSolverOptions(
                ksp_type=method, pc_type=pc, rtol=rtol, max_it=1000
            )
            fields.assign(temperature, 0.)
            step = model.step(target=temperature, name=name, solver_options=options)
            if direct:
                solved = step.solve_result(output=run.artifact(f"{label}.xdmf"), strict_output=True)
                result.add_field(f"T_{label}", temperature.value, unit="1")
                for key, path in solved.artifacts.items():
                    result.add_artifact(f"{label}_{key}", path, required=True)
            else:
                with step.problem.prepare() as prepared:
                    if method == "gmres":
                        prepared.ksp.setGMRESRestart(50)
                    step.solve(prepared=prepared)
                    relative = true_relative_residual(prepared, temperature)
                    result.add_quantity(f"{name}_relative_residual", relative, unit="1")
                    claims.append(VerificationClaim.compare(
                        name=f"{name}_residual", observable=f"{name}_relative_residual",
                        reference="equ_chaleur2D.dgibi: KRES CALRES=0, RESID",
                        actual=relative, expected=0., absolute_tolerance=1.e-13,
                    ))
            info = step.problem.last_solve_info
            if (info.ksp_type, info.pc_type) != (options.ksp_type, options.pc_type):
                raise RuntimeError(f"{name}: requested solver and actual solver differ.")
            result.metadata[name] = info.as_dict()
            # A small residual also occurs for a wrong trace (--omit-xy).
            # Test all interpolation nodes equally against the unchanged field.
            _, solved_nodes = results.nodal_values(temperature)
            values = solved_nodes[:, 0]
            error = values - reference
            rms = np.sqrt(np.mean(error**2))
            result.add_quantity(f"{name}_mean", float(values.mean()), unit="1")
            result.add_quantity(f"{name}_max_error", float(np.max(np.abs(error))), unit="1")
            result.add_quantity(f"{name}_rms", float(rms), unit="1")
            claims.append(VerificationClaim.compare(
                name=f"{name}_nodal_rms", observable=f"{name}_rms",
                reference="equ_chaleur2D.dgibi: harmonic polynomial, CALCERR2",
                actual=rms, expected=0., absolute_tolerance=1.e-14 if direct else 1.e-12,
                strict=True,
            ))
    return claims


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=float, default=OFFSET, help="Shift every nodal temperature equally")
    parser.add_argument("--omit-xy", action="store_true", help="Negative control: drop xy on the boundary")
    parser.add_argument("--rtol", type=float, default=1.e-14,
                        help="PETSc stopping tolerance; independent acceptance limits are fixed")
    args = parser.parse_args()
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    result = results.SimulationResult("equ_chaleur2D")
    result.add_scientific_inputs(source=Path(__file__), **vars(args))
    result.metadata["scope"] = "30 of 66 FE comparisons; D-ILU, MILU, ILUT and ILUT2 not covered"
    base, macro = square_patches()
    if base.comm.size != 1:
        raise ValueError("This PETSc solver comparison requires one serial mesh.")
    claims = []
    original = base.geometry.x.copy()
    for domain, label, degree, gamma in (
        (base, "QUAF", 2, QUADRATIC_XY),
        (macro, "MACR", 1, 0.),
        (base, "LINE", 1, 0.),
    ):
        if domain is base:
            domain.geometry.x[:] = original
        claims.extend(solve_patch(run, result, domain, label, degree=degree, gamma=gamma,
                                  **vars(args)))
    result.verify("release", claims=claims, required_artifacts=result.artifacts)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
