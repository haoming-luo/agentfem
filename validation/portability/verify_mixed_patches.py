# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare installed thermal and plane-strain responses to independent matrices.

The comparison must reproduce both the successful controls and the failed
physical checks. A faithful reproduction does not qualify the rejected cases.
"""
import json
from pathlib import Path
import runpy
import sys

import numpy as np

from thermal_reference import probe
from triangle_reference import solve
from verify_installed import guard


def surf_convection(case, *, interface="vertices_only"):
    """Use the inferred SURF triangles for MOD2 only, retaining the frozen solid."""
    import ufl
    from agentfem import fields, mesh, operators, problems

    points, volumes, _, f4 = case["solid"](False)

    def temperature(kind, cells):
        return fields.temperature(mesh.from_arrays(coordinates=points, cells=cells, cell_type=kind))

    blocks = []
    for kind, cells in volumes.items():
        t = temperature(kind, cells)
        blocks.append((t, operators.conduction_operator(t, case["K"]), None))
    a, b, f, e, d, c = range(18, 24)
    skin = temperature("triangle", [[f, a, b], [f, b, e], [f, e, c], [f, c, d]])
    blocks.append((skin, operators.robin_operator(skin, case["FILM"], measure=ufl.dx),
                   operators.robin_source_vector(skin, case["FILM"], case["AMBIENT"], measure=ufl.dx)))
    base = {i: case["BASE"] for i in np.flatnonzero(points[:, 2] == 0.)}
    values, reactions, residual = problems.solve_nodal_blocks(
        blocks, coordinates=points, prescribed=base, interface=interface)
    return (points, values, float(values[f4]), -float(reactions.sum()),
            {"converged": residual <= 1.e-9, "relative_residual": residual})


def heat():
    source = Path(__file__).resolve().parents[1] / "cast3m/conduction/case.py"
    case = runpy.run_path(str(source))
    mixed = case["mixed"]
    data = {load: mixed("ther3", load, 20., 2., True, False)
            for load in ("convection", "flux", "source")}
    reports = {}
    for rule, surf in (("full", False), ("centroid", False), ("pyramid5", False), ("full", True)):
        rows = reports["surf" if surf else rule] = {}
        for load, u, row in probe(data["flux"][0], rule, surf=surf):
            actual_run = surf_convection(case) if surf and load == "convection" else data[load]
            _, actual, top, power, info = actual_run
            rows[load] = row
            if rule == "full":
                np.testing.assert_allclose(actual, u, atol=1e-9, rtol=0.)
                np.testing.assert_allclose(power, row["power_W"], atol=1e-9, rtol=0.)
                reference = {"convection": 100., "flux": 11.2, "source": 10.36}[load]
                if not info["converged"] or abs(top / reference - 1) > .012:
                    raise AssertionError((load, info, top))
                if load != "source" and row["max_profile_K"] <= 1.e-9:
                    raise AssertionError("Missing nonmatching-trace negative control")
                if load == "convection" and abs(power / 4500. - 1) <= 1.e-9:
                    raise AssertionError("Unexpected convection power agreement")
                row.update(installed_F4_C=top, installed_W=power,
                           installed_max_difference_K=float(abs(actual-u).max()))
    for load, gradient in [("convection", 15.), ("flux", .2)]:
        for control in ("split", "affine", "surf_affine"):
            if control == "surf_affine":
                if load != "convection":
                    continue
                run = surf_convection(case, interface="affine")
            else:
                run = mixed("ther3", load, 20., 2., True, control == "split", affine=control == "affine")
            x, actual, top, power, info = run
            np.testing.assert_allclose(actual, 10. + gradient*x[:, 2], atol=1e-9, rtol=0.)
            np.testing.assert_allclose(power, 300*gradient, atol=1e-9, rtol=0.)
            reports.setdefault("trace_controls", {})[control+"_"+load] = dict(
                F4_C=top, power_W=power, max_error_K=float(abs(actual-10.-gradient*x[:, 2]).max()))
    return reports


def plane_model(nu, n, *, alternate, degree=None, hydrostatic=True):
    """Plane-strain patch under the traction of an equilibrated stress field."""
    from agentfem import constitutive, fields, mesh, models, studies, units
    import ufl

    length, pressure, beta, young = 100., 1e5, .001, 2e11
    if alternate:
        line = np.linspace(0., length, n+1)
        grid = mesh.mapped_grid(axes=(line, line), cell_type="triangle", diagonal="alternate_i")
    else:
        grid = mesh.rectangle((0., 0.), (length, length), (n, n), cell_type="triangle")
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    model = models.create(mesh=grid, study=study, units=units.si())
    pair = None
    if degree is None:
        u = model.field(fields.displacement(grid))
    else:
        pair = model.field(fields.displacement_pressure(
            grid, displacement_degree=degree, pressure_degree=1, pressure_family="CG"))
        u = pair.displacement
    steel = model.material(constitutive.isotropic_elastic(young=young, poisson=nu, density=1.))
    x, y = ufl.SpatialCoordinate(grid)
    a = 2 * pressure * beta
    offset = pressure if hydrostatic else 0.
    for tag, (axis, position, traction) in enumerate([
        ("y", 0., (0., offset - a*x)), ("x", length, (-offset - a*length, a*y)),
        ("y", length, (a*length, a*x - offset)), ("x", 0., (offset, -a*y))
    ], 1):
        edge = mesh.face(grid, axis=axis, value=position, tag=tag)
        if position == 0.:
            model.fix(u, on=edge, component=1)
        model.traction(ufl.as_vector(traction), on=edge)
    model.fix(u, location=lambda z: np.isclose(z[0], 0.) & np.isclose(z[1], 0.), component=0)
    return model, u, pair, steel, length, pressure, beta


def plane(nu, *, alternate=False):
    from agentfem import operators, results
    import ufl

    n = 10
    model, u, _, steel, length, pressure, beta = plane_model(nu, n, alternate=alternate)
    model.step(target=u, K=operators.elastic_stiffness(u, steel, study=model.study)).solve()
    xy, divergence = results.sample_quadrature(ufl.div(u.value), degree=1)
    mean = (steel.young / (3*(1 - 2*nu)) * divergence).ravel()

    # Independent CST solution, aligned by position rather than storage order.
    nodes, cells, displacement, parts, metrics = solve(n, nu, alternate=alternate)
    actual = results.sample_points(u.value, nodes)

    def order(pos):
        return np.lexsort(np.round(pos[:, :2].T, 8))

    ix, ref = order(xy.reshape(len(mean), -1)), order(nodes[cells].mean(axis=1))
    np.testing.assert_allclose(xy.reshape(len(mean), -1)[ix, :2], nodes[cells].mean(axis=1)[ref],
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual, displacement, atol=1e-13, rtol=0)
    np.testing.assert_allclose(mean[ix], parts.sum(axis=1)[ref], atol=.01, rtol=0)
    if metrics["free_force_relative_residual"] >= 1e-8:
        raise AssertionError("Independent elastic patch is not equilibrated")
    target = length**2 * pressure * beta / steel.mu
    uy, peak = float(actual[-1, 1]), float(mean.max())
    checks = (bool(abs(uy / target - 1) < .30), bool(abs(peak / pressure + 1) < .20))
    # The original material passes both checks. At the extra near-incompressible
    # setting the alternating grid also loses the displacement check.
    expected = (True, True) if nu == .485 else (not alternate, False)
    if checks != expected:
        raise AssertionError((nu, checks))
    return dict(nu=nu, uy_m=uy, peak_Pa=peak, checks=checks,
                peak_components_Pa=parts[ref[mean[ix].argmax()]].tolist(),
                interpolation_penalty_ratio=metrics["interpolation_bulk_penalty_over_exact_energy"],
                max_du_m=float(abs(actual-displacement).max()),
                max_dp_Pa=float(abs(mean[ix]-parts.sum(axis=1)[ref]).max()))


def mixed_plane(nu, degree, *, n=10, alternate=True, hydrostatic=True):
    """Change the interpolation only. Do not re-label this as the ICT3 result."""
    from agentfem import operators, problems, results

    model, u, pair, steel, length, pressure, beta = plane_model(
        nu, n, alternate=alternate, degree=degree, hydrostatic=hydrostatic)
    k = operators.mixed_elastic_stiffness(pair, steel, study=model.study)
    problem = problems.linear_system(k, model.external_force(u), unknown=pair,
                                     constraints=model.constraints)
    result = problem.solve_result()
    x, displacement = results.nodal_values(result.field("U"))
    _, pressure_values = results.nodal_values(result.field("P"))
    # P is continuous piecewise linear. Its extrema are attained at vertices.
    mean = -pressure_values.ravel()
    if not np.isfinite(mean).all() or not np.isfinite(displacement).all():
        raise AssertionError("Nonfinite mixed field")
    if not hydrostatic:
        # This quadratic, divergence-free solution satisfies BOTH restraints
        # at finite nu. No pressure offset, fitted coefficient or pressure pin.
        r, s = x.T
        exact = (pressure*beta/steel.mu) * np.column_stack(((s*s-r*r)/2, r*s))
        np.testing.assert_allclose(displacement, exact, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(mean, 0., atol=1.e-4, rtol=0.)
        return dict(max_du_m=float(abs(displacement-exact).max()),
                    max_abs_mean_Pa=float(abs(mean).max()))
    corner, = np.flatnonzero(np.all(np.isclose(x, length), axis=1))
    uy, peak = float(displacement[corner, 1]), float(mean.max())
    target = length**2 * pressure * beta / steel.mu
    errors = [abs(uy / target - 1.), abs(peak / pressure + 1.)]
    if not (errors[0] < .30 and errors[1] < .20):
        raise AssertionError((nu, degree, n, errors))
    return dict(uy_m=uy, peak_Pa=peak, minimum_Pa=float(mean.min()), errors=errors)


def prescribed_triangle(nu):
    """Zero applied load, nonzero essential data: free force terms cancel."""
    from agentfem import constraints, constitutive, fields, forms, mesh, operators, problems, results, studies
    from dolfinx import fem
    from mpi4py import MPI

    domain = mesh.from_arrays(cells=[[0, 1, 2]], coordinates=[[0., 0.], [1., 0.], [0., 1.]],
                              cell_type="triangle", comm=MPI.COMM_SELF)
    a, young = 1.e-6, 2.e11
    pair = fields.displacement_pressure(domain, displacement_degree=1,
                                        pressure_degree=1, pressure_family="CG")
    u = pair.displacement
    material = constitutive.isotropic_elastic(young=young, poisson=nu, density=1.)
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    k = operators.mixed_elastic_stiffness(pair, material, study=study)
    bcs = [constraints.fixed(u, components=0, on=lambda z: np.isclose(z[0], 0.), value=a),
           constraints.fixed(u, components=1, on=lambda z: np.isclose(z[1], 0.)),
           constraints.fixed(u, components=1, on=lambda z: np.isclose(z[1], 1.), value=-2*a)]
    f = operators.from_ufl(forms.body_load_form(fem.Constant(domain, np.zeros(2)), u.test), name="F")
    result = problems.linear_system(k, f, unknown=pair, constraints=bcs).solve_result()
    xy, U = results.nodal_values(result.field("U"))
    _, P = results.nodal_values(result.field("P"))
    # sigma_xx = 0 and eps_yy = -2a in plane strain.
    exact = a * np.column_stack((1 + 2*nu/(1-nu)*xy[:, 0], -2*xy[:, 1]))
    target = 2*a*young/(3*(1-nu))
    np.testing.assert_allclose(U, exact, atol=1.e-18, rtol=1.e-10)
    np.testing.assert_allclose(P, target, atol=1.e-8, rtol=1.e-10)
    return dict(max_du_m=float(abs(U-exact).max()), max_dp_Pa=float(abs(P-target).max()))


def mixed_controls():
    checks = {}
    for nu in (.485, .4999):
        checks[str(nu)] = {
            "P1_P1": mixed_plane(nu, 1),
            "P2_P1": mixed_plane(nu, 2),
            "pure_deviatoric": mixed_plane(nu, 2, hydrostatic=False),
        }
    # Additional stress tests, not part of the source deck. Keep both
    # displacement and the signed peak, even when the original checks pass.
    for nu in (.4999, .499999):
        sweep = {}
        for degree in (1, 2):
            label = f"P{degree}_P1"
            base = checks.get(str(nu), {}).get(label)
            rows = {str(n): base if n == 10 and base else mixed_plane(nu, degree, n=n)
                    for n in (5, 10, 20, 40)}
            if degree == 1:
                if np.any(np.diff([r["errors"] for r in rows.values()], axis=0) >= 0):
                    raise AssertionError("Non-decreasing P1/P1 refinement errors")
            else:
                for key in ("uy_m", "peak_Pa"):
                    np.testing.assert_allclose(rows["20"][key], rows["40"][key],
                                               rtol=1.e-6, atol=0.)
            sweep[label] = rows
        checks.setdefault(str(nu), {})["refinement"] = sweep
    return checks


if __name__ == "__main__":
    mode, output = sys.argv[1:]
    if mode != "petsc":
        guard(mode)
    report = dict(mode=mode, ther3=heat(), testICT3=plane(.485), limitT3=plane(.4999),
                  alternating=dict(testICT3=plane(.485, alternate=True), limitT3=plane(.4999, alternate=True)))
    report["mixed"] = mixed_controls()
    report["prescribed"] = {str(nu): prescribed_triangle(nu) for nu in (.485, .4999, .499999)}
    Path(output).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(report["ther3"]["full"], report["testICT3"], report["limitT3"])
