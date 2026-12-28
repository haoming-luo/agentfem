# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reconcile the two LE11 observables on the same 20-cell axisymmetric grid."""
import json

import basix
import numpy as np
import ufl

from agentfem import constitutive, eigenstrains, elements, fields, mesh, models, operators, results, studies


def meridian(st, *, straight_inside):
    s, t = st
    angle = t * np.pi / 24
    inner = np.vstack([
        np.where(t <= 6, np.cos(angle), np.interp(t, [6, 10], [np.sqrt(.5), .7071])),
        np.where(t <= 6, np.sin(angle), np.interp(t, [6, 10], [np.sqrt(.5), 1.79])),
    ])
    outer = np.vstack([
        np.where(t <= 4, 1.4 * np.cos(angle), np.interp(t, [4, 8, 10], [1.4 * np.cos(np.pi / 6), 1., 1.])),
        np.where(t <= 4, 1.4 * np.sin(angle), np.interp(t, [4, 8, 10], [.7, 1.39, 1.79])),
    ])
    points = inner + s * (outer - inner)
    if straight_inside:
        # DALL creates interior midsides on the chords. A Q2 geometry
        # map reproduces the Q8 geometry if the cell centres lie on it.
        grid = points.reshape(2, 21, 5)
        grid[:, 1::2, 2] = .5 * (grid[:, :-1:2, 2] + grid[:, 2::2, 2])
        grid[:, 1::2, 1::2] = .5 * (grid[:, 1::2, :-1:2] + grid[:, 1::2, 2::2])
    return points


def at_a(domain, zz):
    # The corner A has just one incident element. Recover at its physical
    # vertex without assuming a cell index or reference orientation.
    x = ufl.SpatialCoordinate(domain)
    q, w = basix.make_quadrature(domain.basix_cell(), 4)
    v = basix.geometry(domain.basix_cell())
    nodes = results.sample_cell_points(x, reference_points=v)
    cell, vertex = np.where(np.linalg.norm(nodes - (1., 0.), axis=-1) < 1.e-12)
    if cell.size != 1:
        raise ValueError("Expected a unique incident cell at A.")
    rule = basix.create_element(basix.ElementFamily.serendipity, domain.basix_cell(), 2)
    matrix = rule.tabulate(0, q)[0, :, :, 0]
    target = rule.tabulate(0, v[vertex])[0, 0, :, 0]
    samples = results.sample_cell_points(
        ufl.as_vector([zz, x[0] * abs(ufl.JacobianDeterminant(domain))]),
        reference_points=q, cells=cell,
    )[0]
    weights = np.sqrt(w * samples[:, 1])
    fitted, _, rank, _ = np.linalg.lstsq(matrix * weights[:, None], samples[:, 0] * weights, rcond=None)
    if rank != 8:
        raise ValueError("The weighted Q8 projection must have full rank.")
    return float(target @ fitted)


def compute(*, q8=False, linear_temperature=False, straight_inside=False, prescribed_rule=True, sign=1.):
    domain = mesh.mapped_grid(
        axes=(np.linspace(0, 1, 5), np.linspace(0, 10, 21)),
        mapping=lambda p: meridian(p, straight_inside=straight_inside),
        cell_type="quadrilateral", geometry_degree=2,
    )
    if domain.comm.size != 1:
        raise ValueError("Run this single-cell trace comparison in serial.")
    study = studies.static_solid(dimension=2, assumption="axisymmetric")
    model = models.create(study=study, mesh=domain)
    options = {"element": elements.quad8_displacement_element()} if q8 else {"degree": 2}
    u = model.field(fields.displacement(domain, **options))
    mat = constitutive.thermoelastic(
        young=210.e9, poisson=.3, thermal_expansion=.00023, reference_temperature=273.15,
        density=1., specific_heat=1., conductivity=1.,
    )
    model.material(mat)
    for tag, z in enumerate((0., 1.79), 1):
        model.fix(u, on=mesh.face(domain, axis="y", value=z, tag=tag), component=1)
    temperature = fields.temperature(domain, degree=1 if linear_temperature else 2)
    temperature.value.interpolate(lambda x: 273.15 + sign * (x[0] + x[1]))
    load = eigenstrains.thermal(temperature)
    if prescribed_rule:
        dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 4})
        K = operators.elastic_stiffness(u, mat, study=study, measure=dx)
        F = operators.eigenstrain_vector(u, load, mat, study=study, measure=dx)
        step = model.step(target=u, K=K, F=F)
    else:
        model.eigenstrain(load)
        step = model.step(target=u)
    step.solve()
    stress = constitutive.thermoelastic_stress(u.value, temperature.value, mat, study=study)
    zz = results.component(stress, "ZZ", study=study) / 1.e6
    return {
        "direct_A_MPa": float(results.sample_cell_vertices(zz, at=(1., 0.))),
        "projected_A_MPa": at_a(domain, zz),
        "radial_B_m": float(results.sample_cell_vertices(u.value[0], at=(1.4, 0.))),
    }


def check():
    deck = dict(q8=True, linear_temperature=True, straight_inside=True)
    paths = {
        "archived_agentfem_route": compute(prescribed_rule=False),
        "gauss_3x3": compute(),
        "q8_displacement": compute(q8=True),
        "linear_temperature": compute(q8=True, linear_temperature=True),
        "straight_interior_edges": compute(**deck),
        "reversed_temperature": compute(**deck, sign=-1.),
    }
    # Roundoff checks against an independent axisymmetric element assembly
    # (MPa, MPa, m). The scientific criterion remains -105 MPa ±2%.
    references = [
        (-104.64345305482, -104.33097917469, .000766816717730531),
        (-104.64407515476, -104.33159276405, .000766816501086143),
        (-103.36959450413, -103.09641943843, .000767084117023515),
        (-103.48573340268, -103.21282985618, .000766364552020344),
        (-103.51708239815, -103.43592310279, .000766757965814853),
    ]
    *forward, reverse = paths.values()
    for values, expected in zip(forward, references, strict=True):
        np.testing.assert_allclose(tuple(values.values()), expected, atol=0., rtol=1e-9)
    original, aligned = forward[0], forward[-1]
    np.testing.assert_allclose(
        (aligned["projected_A_MPa"], aligned["radial_B_m"]),
        (-103.4359231027832, .0007667579658148443), atol=0., rtol=1e-9,
    )
    np.testing.assert_allclose(tuple(reverse.values()), -np.array(tuple(aligned.values())), atol=0., rtol=1e-9)
    for stress, required in ((original["direct_A_MPa"], True), (aligned["projected_A_MPa"], True),
                             (reverse["projected_A_MPa"], False)):
        if (abs(stress + 105.) / 105. <= .02) != required:
            raise ValueError("Unexpected LE11 verdict.")
    return paths


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
