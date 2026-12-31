# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed shell controls, not qualification of the full Cast3M projects.

Run: verify_shell_patches.py petsc|windows|emulate report.json
     verify_shell_patches.py --compare a.json b.json ...
"""
import json
import math
from pathlib import Path
import sys


def _reject(call, reason):
    try:
        call()
    except ValueError as exc:
        if reason not in str(exc):
            raise
        return reason
    raise AssertionError(f"Expected rejection: {reason}")


def _laminate(data, rejected):
    import numpy as np
    from agentfem import constitutive, fields, materials, mesh, models, operators, results, studies

    law = constitutive.orthotropic_plane_stress_2d(ex=100., ey=40., nuxy=.25, gxy=12., density=1.)
    normal = (0., 0., 1.)

    def stiffness(s, angle, drilling="normal", shear=(24., 8.)):
        layer = materials.ply(law, .2, angle=angle, transverse_shear=shear)
        return operators.laminated_shell_operator(
            s.trial, s.test, section=materials.laminate([layer]), direction=(1., 0., 0.),
            normal=normal, drilling=drilling, drilling_scale=.1)

    def square(n):
        return mesh.rectangular_surface((0., 0., 0.), (float(n), float(n), 0.),
                                        (n, n), cell_type="quadrilateral")

    # Unit simple shear, zero rotation. Transform +/-1/2 principal strains
    # independently of the platform section law. Never subtract the drill work.
    s = fields.shell(square(1))
    s.displacement.interpolate(lambda x: np.array([x[1], 0*x[0], 0*x[0]]))
    scale = .2 / (4*(1 - .25**2 * .4))
    N = scale * np.array([[60., 120., 0.], [120., 60., 0.], [0., 0., 0.]])
    load = operators.stress_work_vector(s.displacement_test, N)
    data["shear_external"] = .5 * operators.dual_product(load, s.value)
    for mode in ("normal", "spin"):
        K = stiffness(s, 45., mode)
        drill = operators.shell_drilling_operator(K)
        data[f"shear_{mode}"] = .5 * operators.quadratic_form(K, s.value)
        data[f"drill_{mode}"] = .5 * operators.quadratic_form(drill, s.value)
    rejected["missing_transverse_shear"] = _reject(lambda: stiffness(s, 0., shear=None), "G13")

    # Four unit cells, clamped perimeter. Only the centre transverse
    # translation responds. Integral of each squared hat derivative = 4/3.
    grid = square(2)
    for angle, p in ((0, 3.), (90, 3.), (90, 1.5)):
        model = models.create(mesh=grid, study=studies.static_solid(dimension=3, assumption="shell"))
        s = model.field(fields.shell(grid))
        for axis in ("x", "y"):
            for at in (0., 2.):
                model.clamp(s, on=mesh.face(grid, axis=axis, value=at), name=f"{axis}{int(at)}")
        F = operators.shell_pressure(s.test, pressure=p, normal=normal)
        model.step(target=s, K=stiffness(s, angle), F=F).solve()
        w = results.sample_points(s.displacement.collapse(), [[1., 1., 0.]])[0, 2]
        data[f"plate_{angle}_{p:g}"] = float(w)


def _pressure(kind, data, rejected):
    import numpy as np
    from agentfem import fields, mesh, operators

    cell = "triangle" if kind == "DKT" else "quadrilateral"
    grid = mesh.mapped_grid(axes=([0., 2.], [0., 1.]), cell_type=cell,
                            mapping=lambda p: np.vstack((p, 0*p[0])))
    s = fields.shell(grid, interpolation=kind if kind == "DKT" else None)
    K = operators.linear_shell_operator(s.trial, s.test, young=1000., poisson=0., thickness=.1)
    s.displacement.interpolate(lambda x: np.array([-.02*x[0], 0*x[0], 0*x[0]]))
    F = operators.shell_pressure(s.test, pressure=3., normal=(0., 0., 1.))
    dead = operators.shell_geometric_stiffness(K, s)
    follow = operators.shell_geometric_stiffness(K, s, follower_pressure=F)
    rejected[kind + "_combined"] = _reject(
        lambda: operators.shell_geometric_stiffness(K, s, follower_pressure=2*F),
        "uniform shell pressure")
    # Nxx=-2, area=2. Area growth gives +6 pressure work, tilt gives -6.
    s.displacement.interpolate(lambda x: np.array([x[0], 0*x[0], 1+0*x[0]]))
    data[kind+"_dead"] = operators.quadratic_form(dead, s.value)
    data[kind+"_stretch"] = operators.quadratic_form(follow, s.value)
    s.displacement.interpolate(lambda x: np.array([1+0*x[0], 0*x[0], x[0]]))
    data[kind+"_tilt"] = operators.quadratic_form(follow, s.value)


def _cylinder(kind):
    """Quarter cylinder under external pressure; omit load stiffness as a control."""
    import numpy as np
    from agentfem import fields, mesh, models, operators, studies

    grid = mesh.mapped_grid(
        axes=(np.linspace(0., np.pi/2, 21), [0., .08]),
        mapping=lambda a: np.stack((a[1], np.cos(a[0]), np.sin(a[0]))),
        cell_type="triangle" if kind == "DKT" else "quadrilateral")
    base = models.create(mesh=grid, study=studies.static_solid(dimension=3, assumption="shell"))
    s = base.field(fields.shell(grid, interpolation=kind if kind == "DKT" else None))
    K = operators.linear_shell_operator(s.trial, s.test, young=2.e11, poisson=.3, thickness=.05)
    F = operators.shell_pressure(s.test, pressure=-1.e6, outward_from=(.04, 0., 0.))
    for end, x in enumerate((0., .08)):
        face = mesh.plane("x", x)
        base.fix(s.displacement, on=face, component="x", name=f"end{end}")
        base.fix(s.rotation, on=face, components=("y", "z"), name=f"tilt{end}")
    for axis in ("y", "z"):
        face = mesh.plane(axis, 0.)
        base.fix(s.displacement, on=face, component=axis, name=f"sym_{axis}")
        base.fix(s.rotation, on=face, component="x", name=f"rot_{axis}")
    base.step(target=s, K=K, F=F).solve()
    stability = models.create(mesh=grid, study=studies.buckling_solid(dimension=3, assumption="shell"))
    record = {}
    for name, pressure in (("follower", F), ("dead", None)):
        step = stability.step(target=s, K=K, reference_displacement=s, reference_name=name,
                              constraints=base.constraints, follower_pressure=pressure, modes=1,
                              target_factor=(2*np.pi*.4)**2, tolerance=1.e-10)
        result = step.solve_result()
        record[name] = float(result.quantity("load_factors")[0])
        record[name+"_residual"] = float(result.quantity("relative_residuals")[0])
    return record


_KINDS = ("DKT", "MITC4")


def measure(mode):
    if mode not in ("petsc", "windows", "emulate"):
        raise ValueError("Choose petsc, windows or emulate.")
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    import dolfinx
    from mpi4py import MPI
    from agentfem import __version__

    if dolfinx.has_petsc != (mode == "petsc") or MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Expected one rank on the requested assembly route.")
    data, rejected = {}, {}
    _laminate(data, rejected)
    for kind in _KINDS:
        _pressure(kind, data, rejected)
    row = dict(version=__version__, platform=sys.platform, assembly=mode, patches=data,
               cylinder={kind: _cylinder(kind) for kind in _KINDS}, rejected=rejected)
    _validate(row)
    return row


def _validate(row):
    """Independent work identities and cylinder theory; no platform serves as truth."""
    if (row["assembly"] not in ("petsc", "windows", "emulate")
            or (row["assembly"] == "windows") != (row["platform"] == "win32")
            or not row["version"]):
        raise ValueError("Inconsistent runtime identity.")
    shear = .5*.2*(100 + 40 - 2*.25*40) / (4*(1 - .25**2*.4))
    drill = .5 * .1*100*.2**3 * .5**2 / 2
    w = 3 / ((4/3)*(5/6)*.2*(24 + 8))
    exact = dict(shear_external=shear, shear_normal=shear, drill_normal=0.,
                 shear_spin=shear+drill, drill_spin=drill, plate_0_3=w, plate_90_3=w)
    exact["plate_90_1.5"] = .5*w
    rejected = {"missing_transverse_shear": "G13"}
    for kind in _KINDS:
        rejected[kind+"_combined"] = "uniform shell pressure"
        for name, work in (("dead", -4.), ("stretch", -10.), ("tilt", 2.)):
            exact[kind+"_"+name] = work
    if (row["rejected"] != rejected or row["patches"].keys() != exact.keys()
            or set(row["cylinder"]) != set(_KINDS)):
        raise AssertionError("Incomplete or unexpected shell checks.")

    def number(value):
        return type(value) in (float, int) and math.isfinite(value)

    for key, expected in exact.items():
        actual = row["patches"][key]
        if not number(actual) or not math.isclose(actual, expected, abs_tol=1.e-11, rel_tol=1.e-10):
            raise AssertionError(f"{key}: {actual} != {expected}")
    critical = 2.e11 * .05**3 / (4*(1 - .3**2)*1.e6)
    for kind, modes in row["cylinder"].items():
        for name in ("follower", "dead"):
            factor, residual = modes[name], modes[name+"_residual"]
            if not (number(factor) and factor > 0 and number(residual) and 0 <= residual <= 1.e-8):
                raise AssertionError(f"{kind} {name}: invalid eigenpair.")
            if (abs(factor/critical - 1) < .05) != (name == "follower"):
                raise AssertionError(f"{kind} {name}: unexpected 5% cylinder verdict.")


def compare(paths):
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if len(reports) < 2:
        raise ValueError("Supply at least two shell reports.")
    for row in reports:
        _validate(row)
        if row["version"] != reports[0]["version"]:
            raise AssertionError("Version mismatch.")
    for key in reports[0]["patches"]:
        values = [r["patches"][key] for r in reports]
        if not math.isclose(min(values), max(values), rel_tol=1.e-10, abs_tol=1.e-11):
            raise AssertionError(f"{key}: {values}")
    for kind in _KINDS:
        for name in ("follower", "dead"):
            factors = [r["cylinder"][kind][name] for r in reports]
            if not math.isclose(min(factors), max(factors), rel_tol=1.e-8):
                raise AssertionError(f"{kind} {name}: {factors}")
    print(f"{len(reports)} reports agree on shell patches and cylinder factors.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(sys.argv[2:])
    else:
        route, output = sys.argv[1:]
        payload = measure(route)
        Path(output).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print("Shell patches verified. Cylinder: two follower passes, two dead-load misses. "
              "Three separate input rejections. Not a full project qualification.")
