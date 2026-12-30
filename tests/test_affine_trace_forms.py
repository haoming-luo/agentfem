# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed vector traces preserve virtual work and unsmoothed kinematics."""

import dolfinx
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, loads, mesh, results
from agentfem.backends import _compiled_forms as pack
from agentfem.backends._serial_linear import assembled_load
from validation.portability.build_forms import kernels
from test_portable_cast3m_operators import _serial_only


def test_affine_lifting_respects_backend_space_and_existing_constants(monkeypatch):
    domain = mesh.rectangle((0., 0.), (1., 1.), (1, 1), cell_type="triangle", comm=MPI.COMM_SELF)
    top = mesh.face(domain, axis="y", value=1.)
    p1 = fields.displacement(domain)
    p2 = fields.displacement(domain, degree=2)
    x = ufl.SpatialCoordinate(domain)
    expression = loads.traction((3. + x[1], 0.), on=top)
    monkeypatch.setattr(dolfinx, "has_petsc", True)
    assert not expression.form(p1.test).constants()
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    assert not expression.form(p2.test).constants()
    assert len(expression.form(p1.test).constants()) == 2
    for constant in ((0., 0.), (1., 4.)):
        load = loads.traction(constant, on=top)
        assert load.form(p1.test).constants() == [load.value]


def test_triangle_traction_and_cell_samples_without_jit(monkeypatch):
    def grid(length):
        return mesh.rectangle((0., 0.), (length, 1.), (1, 1),
                              cell_type="triangle", comm=MPI.COMM_SELF)

    _serial_only(monkeypatch, kernels("affine_trace", ("triangle",), 1))
    domain = grid(2.)
    u = fields.displacement(domain)
    top = mesh.face(domain, axis="y", value=1., tag=13)
    x = ufl.SpatialCoordinate(domain)
    b = fem.Constant(domain, np.array([1., -4.]))
    a = fem.Constant(domain, np.array([[3., -2.], [1., 6.]]))
    form = loads.traction(b + ufl.dot(a, x), on=top).form(u.test)
    tr = assembled_load(form).reshape(-1, 2)
    for factor in (1., -.5):
        # Scale a UFL vector, not the kernel. Its components combine both axes.
        literal = factor * ufl.as_vector((1. + 3.*x[0] - 2.*x[1], -4. + x[0] + 6.*x[1]))
        force = loads.traction(literal, on=top).form(u.test)
        np.testing.assert_allclose(assembled_load(force), factor*tr.ravel(), atol=1.e-13, rtol=0.)
    xy = u.space.tabulate_dof_coordinates()
    # At y=1 the exact traction is (3x-1, x+2), 0 <= x <= 2.
    np.testing.assert_allclose(tr.sum(axis=0), (4., 6.), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(xy[:, 0] @ tr[:, 1] - xy[:, 1] @ tr[:, 0],
                               8/3, atol=1.e-13, rtol=0.)
    u.value.interpolate(lambda z: np.array([1 + 3*z[0] - 2*z[1], -4 + z[0] + 6*z[1]]))
    nodal = loads.traction(u.value, on=top).form(u.test)
    np.testing.assert_allclose(assembled_load(nodal), tr.ravel(), atol=1.e-13, rtol=0.)
    b.value[:] += 1.
    updated = assembled_load(form).reshape(-1, 2)
    np.testing.assert_allclose(updated.sum(axis=0), (6., 8.), atol=1.e-13, rtol=0.)
    for unsupported in (x[0]**2, x[0]*x[1], ufl.sin(x[0]), b[0] + x[1],
                        ufl.conditional(x[0] > 1., 0., 1.)):
        with pytest.raises(pack.UnsupportedForm):
            assembled_load(loads.traction((unsupported, x[1]), on=top).form(u.test))

    points, div = results.sample_quadrature(ufl.div(u.value), degree=1)
    centroid = domain.geometry.x[domain.geometry.dofmaps[0], :2].mean(axis=1)
    np.testing.assert_allclose(points[:, 0], centroid, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(div, 9., atol=1.e-13, rtol=0.)
