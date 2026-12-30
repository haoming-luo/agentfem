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


def heat():
    source = Path(__file__).resolve().parents[1] / "cast3m/conduction/case.py"
    mixed = runpy.run_path(str(source))["mixed"]
    data = {load: mixed("ther3", load, 20., 2., True, False)
            for load in ("convection", "flux", "source")}
    reports = {}
    for rule in ("full", "centroid", "pyramid5"):
        rows = reports[rule] = {}
        for load, u, row in probe(data["flux"][0], rule):
            x, actual, top, power, info = data[load]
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
        x, actual, top, power, info = mixed("ther3", load, 20., 2., True, True)
        np.testing.assert_allclose(actual, 10. + gradient*x[:, 2], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(power, 300*gradient, atol=1e-9, rtol=0.)
    return reports


def plane(nu):
    """Plane-strain patch under the traction of an equilibrated stress field."""
    from agentfem import constitutive, fields, mesh, models, operators, results, studies, units
    import ufl

    n, length, pressure, beta, young = 10, 100., 1e5, .001, 2e11
    grid = mesh.rectangle((0., 0.), (length, length), (n, n), cell_type="triangle")
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    model = models.create(mesh=grid, study=study, units=units.si())
    u = model.field(fields.displacement(grid))
    steel = model.material(constitutive.isotropic_elastic(young=young, poisson=nu, density=1.))
    x, y = ufl.SpatialCoordinate(grid)
    a = 2 * pressure * beta
    for tag, (axis, position, traction) in enumerate([
        ("y", 0., (0., pressure - a*x)), ("x", length, (-pressure - a*length, a*y)),
        ("y", length, (a*length, a*x - pressure)), ("x", 0., (pressure, -a*y))
    ], 1):
        edge = mesh.face(grid, axis=axis, value=position, tag=tag)
        if position == 0.:
            model.fix(u, on=edge, component=1)
        model.traction(ufl.as_vector(traction), on=edge)
    model.fix(u, location=lambda z: np.isclose(z[0], 0.) & np.isclose(z[1], 0.), component=0)
    model.step(target=u, K=operators.elastic_stiffness(u, steel, study=study)).solve()
    xy, divergence = results.sample_quadrature(ufl.div(u.value), degree=1)
    mean = (young / (3*(1 - 2*nu)) * divergence).ravel()

    # Independent CST solution, aligned by position rather than storage order.
    nodes, cells, displacement, parts, metrics = solve(n, nu)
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
    if checks != (True, nu == .485):
        raise AssertionError((nu, checks))
    return dict(nu=nu, uy_m=uy, peak_Pa=peak, checks=checks,
                peak_components_Pa=parts[ref[mean[ix].argmax()]].tolist(),
                interpolation_penalty_ratio=metrics["interpolation_bulk_penalty_over_exact_energy"],
                max_du_m=float(abs(actual-displacement).max()),
                max_dp_Pa=float(abs(mean[ix]-parts.sum(axis=1)[ref]).max()))


if __name__ == "__main__":
    mode, output = sys.argv[1:]
    if mode != "petsc":
        guard(mode)
    report = dict(mode=mode, ther3=heat(), testICT3=plane(.485), limitT3=plane(.4999))
    Path(output).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(report["ther3"]["full"], report["testICT3"], report["limitT3"])
