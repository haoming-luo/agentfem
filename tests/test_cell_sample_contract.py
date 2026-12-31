# SPDX-License-Identifier: Apache-2.0
"""Explicit cell/site order and raw, per-field sampling on one mesh."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import assembly, fields, mesh, results


def test_no_petsc_keeps_installed_expressions_separate(monkeypatch):
    import dolfinx
    from agentfem.backends import _compiled_forms

    _, u = _sheet()
    calls = []

    class Bound:
        def __init__(self, expression, sites):
            calls.append(expression)
            self.shape = (len(sites), *expression.ufl_shape)

        def eval(self, mesh, cells):
            return np.zeros((len(cells), *self.shape))

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(_compiled_forms, "InstalledExpression", Bound)
    monkeypatch.setattr(assembly.fem, "Expression", lambda *_: pytest.fail("unexpected JIT"))
    grad = ufl.grad(u)
    results.sample_quadrature({"U": u, "D": grad}, degree=2)
    assert len(calls) == 3 and calls[1] is u and calls[2] is grad


def _sheet():
    d = mesh.rectangle((0., 0.), (2., 1.), (8, 4), cell_type="quadrilateral")
    u = fields.displacement(d).value
    u.interpolate(lambda x: np.stack((2*x[0]+x[1], -3*x[1])))
    return d, u


@pytest.mark.parametrize("flat", [True, False])
def test_named_cell_samples_share_sites_without_projection(flat, monkeypatch):
    d, u = _sheet()
    gradient = ufl.grad(u)
    fields_at_sites = {"disp": u, "trace": ufl.tr(gradient), "grad": gradient}
    count = d.topology.index_map(2).size_local
    ids = np.arange(count, dtype=np.int32)[::-1]
    calls = []
    original = assembly._cell_expression

    def record(expr, points):
        calls.append(expr)
        return original(expr, points)

    monkeypatch.setattr(assembly, "_cell_expression", record)
    xy, values = results.sample_quadrature(fields_at_sites, cells=ids, degree=2, flat=flat)
    assert len(calls) == 1 + len(fields_at_sites)
    assert tuple(values) == tuple(fields_at_sites)
    assert xy.shape == ((count * 4, 2) if flat else (count, 4, 2))
    assert values["trace"].shape == xy.shape[:-1]
    assert values["grad"].shape == (*xy.shape[:-1], 2, 2)
    A = np.array([[2., 1.], [0., -3.]])
    np.testing.assert_allclose(values["disp"], xy @ A.T, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(values["trace"], -1., atol=1e-13, rtol=0.)
    np.testing.assert_allclose(values["grad"] - A, 0., atol=1e-13, rtol=0.)
    for key, expr in fields_at_sites.items():
        other, samples = results.sample_quadrature(expr, degree=2, flat=flat, cells=ids)
        np.testing.assert_array_equal(other, xy)
        np.testing.assert_array_equal(samples, values[key])
    # A coefficient update must be observed; an empty local selection is legal.
    u.x.array[:] = 0.
    data = results.sample_cell_points(fields_at_sites, cells=ids if d.comm.rank == 0 else ids[:0],
                                      reference_points=[[.25, .75]])
    assert data["disp"].shape == (count if d.comm.rank == 0 else 0, 1, 2)
    assert not np.any(data["disp"])


def test_invalid_selection_stops_every_rank_before_compiling(monkeypatch):
    d, u = _sheet()
    _, other = _sheet()
    bad = d.comm.rank == d.comm.size - 1
    monkeypatch.setattr(assembly, "_cell_expression", lambda *_: pytest.fail("late rejection"))
    with pytest.raises((RuntimeError, ValueError), match="same mesh"):
        results.sample_quadrature({"u": u, "other": other if bad else u}, degree=2)
    with pytest.raises((RuntimeError, ValueError), match="Masked"):
        results.sample_quadrature(u, cells=np.ma.array([0], mask=[bad]), degree=2)
    with pytest.raises((RuntimeError, ValueError), match="Masked"):
        results.sample_cell_points(u, reference_points=np.ma.array([[.5, .5]], mask=[[bad, False]]))
    with pytest.raises((RuntimeError, ValueError), match="distinct owned"):
        results.sample_quadrature(u, cells=[0, 0] if bad else [0], degree=2)
    with pytest.raises((RuntimeError, ValueError), match="integer cell indices"):
        results.sample_quadrature(u, cells=[0, True] if bad else [0], degree=2)
    with pytest.raises((RuntimeError, ValueError), match="real values"):
        points = np.array([[.5, .5 + .2j]]) if bad else [[.5, .5]]
        results.sample_cell_points(u, reference_points=points)
    with pytest.raises(ValueError, match="at least one"):
        results.sample_quadrature({}, degree=2)


def test_masked_probe_and_path_are_not_inferred_from_underlying_data():
    domain, u = _sheet()
    masked = np.ma.array([1., .5], mask=[domain.comm.rank == 0, False])
    with pytest.raises(ValueError, match="Masked"):
        results.probe(u, at=masked)
    with pytest.raises(ValueError, match="Masked"):
        results.sample_path(u, start=(.1, .3), end=masked, count=3)
    with pytest.raises(ValueError, match="Masked"):
        results.sample_path(u, vertices=[(.1, .3), masked], count=3)
    with pytest.raises(ValueError, match="real values"):
        results.probe(u, at=np.array([1., .5j]) if domain.comm.rank == 0 else (1., .5))
    np.testing.assert_allclose(results.probe(u, at=(1., .5)), [2.5, -1.5])
    xy, data = results.sample_quadrature(u, cells=[], degree=2)
    assert len(xy) == len(data) == 0


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="requires distinct MPI ranks")
def test_field_order_expression_and_sites_are_collective():
    domain, u = _sheet()
    first = domain.comm.rank == 0
    for values in ({"v": u, "u": u}, {"u": -u, "v": u}):
        with pytest.raises(ValueError, match="every rank"):
            results.sample_quadrature({"u": u, "v": u} if first else values, degree=2)
    with pytest.raises(ValueError, match="every rank"):
        results.sample_cell_points(u, reference_points=[[.25 if first else .5, .25]])
