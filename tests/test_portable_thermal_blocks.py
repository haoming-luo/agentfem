# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the catalog before changing geometry, material and thermal data."""

from itertools import count

import basix
import dolfinx
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import fields, mesh, operators
from agentfem.backends import _compiled_forms as pack, _form_builder
from validation.portability import build_forms


def _install(monkeypatch, tmp_path, physics, cell):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    normalized = (pack.signature(form)[0] for form in build_forms.kernels(physics, (cell,), 1))
    batch = {form.signature(): form for form in normalized}
    module, names = _form_builder._compile(batch, dolfinx.jit.get_options({"cache_dir": tmp_path}))
    bindings = {key: (module, getattr(module.lib, name)) for key, name in zip(batch, names, strict=True)}
    monkeypatch.setattr(pack, "_load", bindings.__getitem__)
    monkeypatch.setattr(dolfinx.jit, "ffcx_jit", lambda *a, **kw: pytest.fail("runtime JIT"))


@pytest.mark.parametrize("cell,volume,centroid_z", [
    ("prism", .5, .5), ("pyramid", 1/3, .25), ("tetrahedron", 1/6, .25), ("hexahedron", 1., .5),
])
def test_volume_sources_and_affine_conduction(monkeypatch, tmp_path, cell, volume, centroid_z):
    _install(monkeypatch, tmp_path, "thermal_volume", cell)
    # Two disjoint cells: a marked volume source must not heat its neighbour.
    points = basix.cell.geometry(basix.CellType[cell])
    domain = mesh.from_arrays(coordinates=np.vstack((points, points+[2., 0., 0.])),
                              cells=np.arange(2*len(points)).reshape(2, -1),
                              cell_type=cell, comm=MPI.COMM_SELF)
    T = fields.temperature(domain)
    T.value.interpolate(lambda x: x[2])
    z = T.value.x.array
    matrix = operators.conduction_operator(T, 3.).assemble_matrix()
    assert z @ (matrix @ z) == pytest.approx(6*volume, rel=1.e-12)
    nodal = operators.heat_source_vector(T.value, T).assemble_vector()
    assert nodal.sum() == pytest.approx(2*volume*centroid_z, rel=1.e-12)
    left = mesh.cells(domain, name="left", where=lambda x: x[0] < 1.5, tag=23)
    for measure, count in ((ufl.dx, 2), (left.measure, 1)):
        source = operators.heat_source_vector(7., T, measure=measure).assemble_vector()
        assert source.sum() == pytest.approx(7*count*volume, rel=1.e-12)


@pytest.mark.parametrize("cell,area", [("triangle", 3.), ("quadrilateral", 6.)])
def test_vertical_skin_live_exchange_and_flux(monkeypatch, tmp_path, cell, area):
    _install(monkeypatch, tmp_path, "thermal_skin", cell)
    points = basix.cell.geometry(basix.CellType[cell])
    xyz = np.column_stack((2*points[:, 0], np.ones(len(points)), 3*points[:, 1]))
    skin = mesh.from_arrays(coordinates=xyz, cells=[range(len(points))],
                            cell_type=cell, comm=MPI.COMM_SELF)
    T = fields.temperature(skin)
    for h, ambient, flux in ((3., 9., 0.), (5., -2., -4.)):
        matrix = operators.robin_operator(T, h, measure=ufl.dx).assemble_matrix()
        rhs = operators.robin_source_vector(T, h, ambient, measure=ufl.dx).assemble_vector()
        assert matrix.sum() == pytest.approx(h*area, rel=1.e-12)
        np.testing.assert_allclose(matrix @ np.full(len(points), ambient), rhs, rtol=1.e-12)
        applied = operators.source_vector(flux, T).assemble_vector()
        assert applied.sum() == pytest.approx(area*flux, rel=1.e-12)


def test_constant_id_rollover_preserves_kernel_and_live_argument_order(monkeypatch, tmp_path):
    from dolfinx import fem

    domain = build_forms.volume_domain("triangle")
    V = fem.functionspace(domain, ("Lagrange", 1))
    v = ufl.TestFunction(V)

    def load(first):
        monkeypatch.setattr(ufl.Constant, "_counter", count(first))
        a, b = fem.Constant(domain, 2.), fem.Constant(domain, 3.)
        return (a*b + a)*v*ufl.dx, a, b

    points = np.array([[.2, .3]])
    u = fem.Function(V)
    def keys(first):
        _, a, b = load(first)
        expression = a*b + a + ufl.SpatialCoordinate(domain)[0]
        jac = ufl.derivative((a*b*u + a)*v*ufl.dx, u)
        normalized, _ = pack.signature(jac)
        assert len(normalized.constants()) == 2
        return pack.expression_key(expression, points), normalized.signature()

    assert keys(1) == keys(9) == keys(99) == keys(999)
    template, _ = pack.signature(load(9)[0])
    key = template.signature()
    module, (symbol,) = _form_builder._compile({key: template}, dolfinx.jit.get_options({"cache_dir": tmp_path}))
    monkeypatch.setattr(pack, "_load", {key: (module, getattr(module.lib, symbol))}.__getitem__)
    for first in (1, 9, 99, 999):
        form, a, b = load(first)
        bound, actual = pack.bind(form, V)
        assert actual == key
        assert fem.assemble_vector(bound).array.sum() == pytest.approx(4.)
        a.value = 5.
        assert fem.assemble_vector(bound).array.sum() == pytest.approx(10.)
        b.value = -2.
        assert fem.assemble_vector(bound).array.sum() == pytest.approx(-2.5)
