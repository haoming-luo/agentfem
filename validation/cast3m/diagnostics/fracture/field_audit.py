# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Plane-strain virtual extensions on saved rupt4 and rupt9 meshes; no re-solve."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import basix
import h5py
import numpy as np

NU = .3


def read(path, vtk):
    """Reorder XDMF to Basix. Never reconstruct a crack by merging close coordinates."""
    with h5py.File(path) as f:
        if tuple(f["Frames"]) != ("0000",):
            raise ValueError("These static checks require one unwarped displacement frame.")
        cells = f["Mesh/Topology"][:][:, vtk]
        x = f["Frames/0000/Geometry"][:, :2]
        u = f["Frames/0000/Point/U"][:, :2]
    return cells, x, u


def quadratic_field(cells, x, u, cell_type):
    """These two outputs use coincident quadratic geometry and displacement nodes."""
    from agentfem import mesh
    from dolfinx import fem

    d = mesh.from_arrays(cells=cells, coordinates=x, cell_type=cell_type, geometry_degree=2)
    field = fem.Function(fem.functionspace(d, ("Lagrange", 2, (2,))))
    indices = d.geometry.input_global_indices
    np.testing.assert_allclose(field.function_space.tabulate_dof_coordinates()[:, :2],
                               x[indices], rtol=0., atol=1e-9)
    field.x.array[:] = u[indices].ravel()
    return field


def basis(kind, xi):
    elem = basix.create_element(basix.ElementFamily.P, kind, 2, basix.LagrangeVariant.equispaced)
    tab = elem.tabulate(1, xi)[..., 0]
    return tab[0], tab[1:].transpose(1, 2, 0)


def strain_energy(x, u, grad, weights, young):
    # Differentiate the actual potential, including the Jacobian of the moved mesh.
    jac = x.transpose(0, 2, 1)[:, None] @ grad
    gu = (u.transpose(0, 2, 1)[:, None] @ grad) @ np.linalg.inv(jac)
    eps = .5 * (gu + gu.swapaxes(-1, -2))
    ld = young * NU / ((1 + NU) * (1 - 2 * NU))
    density = .5 * (ld * np.trace(eps, axis1=2, axis2=3)**2
                    + young / (1 + NU) * np.sum(eps**2, axis=(2, 3)))
    return (density * abs(np.linalg.det(jac)) * weights).sum()


def lip_work(x, uy, ids):
    # Quadratic displacement and quadratic horizontal map on each loaded edge.
    s, w = np.polynomial.legendre.leggauss(2)
    s = s[:, None]
    n = np.hstack((s * (s-1)/2, 1-s**2, s*(s+1)/2))
    dn = np.hstack((s-.5, -2*s, s+.5))
    return 1e7 * np.sum((x[ids] @ dn.T) * (uy[ids] @ n.T) * w)


def measure(cells, x, u, edges, grad, w, q, h):
    """Stationary potential: perturb geometry keeping displacement coefficients fixed."""
    active = cells[np.any(q[cells] > 0., axis=1)]

    def minus_potential(delta):
        moved = x + delta * q[:, None] * [1., 0.]
        # One crack lip modeled. Reflection across the crack plane doubles the rate.
        return 2 * np.array([lip_work(moved[:, 0], u[:, 1], edges),
                             -strain_energy(moved[active], u[active], grad, w, 2e11)])

    return (minus_potential(h) - minus_potential(-h)) / (2*h)


def intensity(j):
    return np.sqrt(j * 2e11 / (1 - NU**2)) * .001**1.5 / 10


def lip_projection(cells, x, u, edges, grad, w):
    """Four node-neighbour layers. Separate work discretization from the taper."""
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.quadrilateral,
                                   2, basix.LagrangeVariant.equispaced)
    _, dg = basis(basix.CellType.quadrilateral, element.points)
    dx = x[cells].transpose(0, 2, 1)[:, None] @ dg
    du = u[cells].transpose(0, 2, 1)[:, None] @ dg
    slopes = (du @ np.linalg.inv(dx))[:, :, 1, 0]
    nodal = np.bincount(cells.ravel(), weights=slopes.ravel()) / np.bincount(cells.ravel())
    q = np.linalg.norm(x - [.1, 0.], axis=1) < 1e-10
    for _ in range(4):
        q[cells[q[cells].any(axis=1)]] = True
    pressure_force = (1e7/6) * np.diff(x[edges[:, [0, 2]], 0], axis=1) * [1., 4., 1.]
    face = -2 * np.sum(pressure_force * (q*nodal)[edges])

    direct, bulk = measure(cells, x, u, edges, grad, w, q, 1e-7)
    return dict(bulk=bulk, line_pressure=direct, recovered_pressure=face,
                line_K=intensity(direct+bulk), recovered_K=intensity(face+bulk))


def pressure_paths(path, cells, x, u):
    """Recover all signed terms on the saved field, then check the original table."""
    from agentfem import constitutive, fracture, mesh, studies, units

    field = quadratic_field(cells, x, u, "quadrilateral")
    domain = field.function_space.mesh
    tip = fracture.segment("edge", start=(0., 0.), end=(.1, 0.)).tips[-1]
    lip = mesh.boundary(domain, lambda p: np.isclose(p[1], 0.) & (p[0] <= .1 + 1e-10))
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    props = constitutive.isotropic_elastic(young=2e11, poisson=NU, density=1.)
    material = fracture.linear_elastic_fracture_material(
        young_modulus=2e11, poisson_ratio=NU, assumption=study.assumption)
    paths = fracture.dolfinx_j_integral_paths(
        domain, constitutive.stress(field, props, study=study), field, tip=tip,
        integration_radii=(.02, .03, .04), symmetry_factor=2, face_tractions=[(lip, (0., 1e7))])
    report = fracture.j_integral_summary(paths, material=material, units=units.si())
    table = np.loadtxt(path / "J.csv", delimiter=",", skiprows=1)
    terms = ["integration_radii", "bulk", "correction", "face_work", "J"]
    np.testing.assert_allclose(np.column_stack([report[key] for key in terms]),
                               table[:, :5], rtol=1e-9, atol=0.)
    # Convert Pa sqrt(m) to daN/mm^1.5 only for comparison with this deck.
    np.testing.assert_allclose(np.asarray(report["K_equivalent"])*.001**1.5/10,
                               table[:, 5], rtol=1e-9, atol=0.)
    return report


def central(path):
    cells, x, u = read(path / "plate.h5", [0, 1, 3, 2, 4, 7, 5, 6, 8])
    kind = basix.CellType.quadrilateral
    xi, w = basix.make_quadrature(kind, 6)
    _, grad = basis(kind, xi)
    tip = np.array([.1, 0.])
    lip = np.flatnonzero((abs(x[:, 1]) < 1e-10) & (x[:, 0] <= .1 + 1e-10))
    ids = lip[np.argsort(x[lip, 0])]
    edges = np.lib.stride_tricks.sliding_window_view(ids, 3)[::2]
    work = lip_work(x[:, 0], u[:, 1], edges)
    energy = strain_energy(x[cells], u[cells], grad, w, 2e11)
    np.testing.assert_allclose(work, 2*energy, rtol=1e-9)
    rows = []
    for r in [.02, .03, .04]:
        q = np.maximum(0., 1 - np.sum((x-tip)**2, axis=1) / r**2)**3
        for h in [1e-6, 5e-7]:
            face, bulk = measure(cells, x, u, edges, grad, w, q, h)
            rows.append(dict(r_m=r, step_m=h, bulk=bulk, pressure=face,
                             K=intensity(face + bulk), K_no_pressure_work=intensity(bulk)))
    data = dict(W=work, U=energy, paths=rows, topological=lip_projection(cells, x, u, edges, grad, w))
    return data, pressure_paths(path, cells, x, u)


def analytic_k(x, u, q, n, grad, weights, prop, tip):
    """Same displacement, support and quadrature; exact vs nodal auxiliary."""
    from agentfem import fracture

    jac = x.transpose(0, 2, 1)[:, None] @ grad
    d = grad @ np.linalg.inv(jac)
    du = u.transpose(0, 2, 1)[:, None] @ d
    dq = np.einsum("ci,cpij->cpj", q, d)
    xy = (n @ x).reshape(-1, 2)

    def stress(g):
        eps = .5 * (g + g.swapaxes(-1, -2))
        vol = np.trace(eps, axis1=-1, axis2=-2)
        return prop.young_modulus / (1 + NU) * (
            eps + NU / (1 - 2*NU) * vol[..., None, None] * np.eye(2))

    def flux(ga, gb):
        sigma = stress(ga)
        de = np.sum(sigma*gb, axis=(-2, -1))
        return np.einsum("cpij,cpj->cpi", sigma, gb @ tip.extension_direction) - (
            .5 * de[..., None] * tip.extension_direction)

    values = []
    for i, ii in [(1., 0.), (0., 1.)]:
        field = fracture.WilliamsField2D(tip, prop, k_i=i, k_ii=ii)
        da = field.displacement_gradient(xy).reshape(du.shape)
        f = flux(du, da) + flux(da, du)
        m = np.sum((f*dq).sum(axis=-1) * weights * abs(np.linalg.det(jac)))
        values.append(prop.effective_modulus*m/2)
    return values


def inclined(path):
    from agentfem import elements, fracture, units

    cells, x, u = read(path / "fields_triangle.h5", [0, 1, 2, 4, 5, 3])
    field = quadratic_field(cells, x, u, "triangle")
    direction = np.ones(2)/np.sqrt(2)
    end = [125., 0.] + 50. * direction
    crack = fracture.crack_set(fracture.segment("slit", start=(125., 0.), end=tuple(end)))
    tip = crack.tip("slit:end")
    prop = fracture.linear_elastic_fracture_material(
        young_modulus=2e5, poisson_ratio=NU, assumption="plane_strain")
    rule = elements.simplex_cubic_quadrature("triangle")
    xi, w = rule["quadrature_points"], rule["quadrature_weights"]
    n, grad = basis(basix.CellType.triangle, xi)
    q = np.linalg.norm(x - end, axis=1) < 1e-8
    study = fracture.discrete_tip_study(displacement=field, tip=tip, material=prop,
                                        layers=range(1, 7), quadrature=rule)

    def saved_energy(delta, active):
        moved = x + delta * q[:, None] * direction
        return strain_energy(moved[active], u[active], grad, w, 2e5)

    rows = []
    for layer in range(1, 7):
        q[cells[q[cells].any(axis=1)]] = True
        active = cells[q[cells].any(axis=1)]
        h = 1.e-5
        j = (saved_energy(-h, active) - saved_energy(h, active)) / (2*h)
        modes = study.at(layer)
        np.testing.assert_allclose(j, modes.j, rtol=1e-7)
        transition = active[~q[active].all(axis=1)]
        exact = analytic_k(x[transition], u[transition], q[transition], n, grad, w, prop, tip)
        dense = {}
        for degree in (6, 10):
            points, wt = basix.make_quadrature(basix.CellType.triangle, degree)
            values, dg = basis(basix.CellType.triangle, points)
            dense[degree] = analytic_k(x[transition], u[transition], q[transition], values, dg,
                                       wt, prop, tip)
        rows.append(dict(layer=layer, J=j, J_modes=modes.j_modes, K_exact_aux=exact,
                         K_exact_aux_dense=dense,
                         K=[m.intensity for m in modes.modes],
                         raw=[m.raw for m in modes.modes],
                         work=[m.work_correction for m in modes.modes],
                         auxiliary=[m.j_ratio for m in modes.modes]))
    return rows, study.summary(diagnostics=True, units=units.n_mm_mpa())


def result(path):
    doc = json.loads((path / "result.json").read_bytes())
    if doc["status"] != "completed":
        raise ValueError("Use completed projects only.")
    return {q["name"]: q["value"] for q in doc["quantity_records"]}


def audit(central_path, inclined_path, *, reports=False):
    k = result(central_path)
    mixed = result(inclined_path)
    one, signed = central(central_path)
    two, modes = inclined(inclined_path)
    np.testing.assert_allclose(k["strain_energy"], one["U"], rtol=1e-9)
    np.testing.assert_allclose(
        [mixed["KI_theta"], mixed["KII_theta"]], two[-1]["K"], rtol=1e-9)
    np.testing.assert_allclose(mixed["J_direct"], two[-1]["J"], rtol=1e-7)
    # Keep all original gates separate. Never qualify a changed input by averaging.
    return {
        "inputs": {name: sha256((folder / "result.json").read_bytes()).hexdigest()
                   for folder, name in [(central_path, "rupt4"), (inclined_path, "rupt9")]},
        "rupt4": signed if reports else one, "rupt9": modes if reports else two,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("central", type=Path)
    parser.add_argument("inclined", type=Path)
    parser.add_argument("--reports", action="store_true", help="Print public path and mode reports")
    args = parser.parse_args()
    print(json.dumps(audit(args.central, args.inclined, reports=args.reports),
                     indent=2, allow_nan=False))
