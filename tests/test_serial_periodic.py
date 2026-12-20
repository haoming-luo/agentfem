# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One-rank periodic reduction, coordinate identity and solver intent."""

import numpy as np
import pytest

dolfinx = pytest.importorskip("dolfinx")

from agentfem import fields, mesh, solvers
from agentfem.backends._compiled_forms import UnsupportedForm
from agentfem.backends._serial_linear import PreparedSerialLinear
from agentfem.backends._serial_periodic import SerialPeriodic, paired_nodes


def test_solver_intent_precedes_assembly(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "mumps", None)
    for package in ("mumps", "unavailable"):
        with pytest.raises(UnsupportedForm, match=package):
            PreparedSerialLinear.from_system(None, None, (), solvers.direct_solver(package=package), None)


def test_one_root_per_component_even_at_corners():
    from mpi4py import MPI
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_SELF)
    space = fields.displacement(domain, degree=2).space
    graph = SerialPeriodic(space, np.zeros(2), np.ones(2), (0, 1), 1.e-10)
    fixed = np.zeros(50, dtype=bool)
    T = graph.reduction(fixed)
    assert T.shape == (50, 32)
    pts = space.tabulate_dof_coordinates()
    u = (T @ np.arange(32)).reshape(-1, 2)
    corners = np.all(np.isclose(pts[:, :2], pts[:, :2].round()), axis=1)
    assert corners.sum() == 4 and np.unique(u[corners], axis=0).shape == (1, 2)
    assert u[corners][0, 0] != u[corners][0, 1]
    assert np.intersect1d(graph.roots, graph.slaves).size == 0
    fixed[graph.roots[0]] = True
    reduced = graph.reduction(fixed)
    assert not reduced.getrow(graph.slaves[0]).nnz
    fixed[graph.slaves[0]] = True
    with pytest.raises(ValueError, match="overlap"):
        graph.reduction(fixed)


@pytest.mark.parametrize("x", [
    [[0., 0.], [0., 1.], [1., 0.]],                         # unpaired
    [[0., 0.], [0., 1.], [1., 0.], [1., .99]],            # mismatch
    [[0., 0.], [0., 0.], [1., 0.], [1., 0.]],             # ambiguous
    [[0., 0.], [0., 1.], [1., 0.], [1., 0.]],             # repeated
])
def test_no_snapping_or_unmatched_nodes(x):
    with pytest.raises(ValueError, match="Periodic"):
        paired_nodes(np.array(x), np.zeros(2), np.ones(2), (0,), 1.e-10)


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral", "tetrahedron", "hexahedron"])
def test_installed_vertex_basis_preserves_mesh_and_tags(monkeypatch, cell):
    import basix
    import basix.ufl
    import ufl
    from mpi4py import MPI

    vertices = basix.geometry(basix.CellType[cell])
    element = basix.ufl.element("Lagrange", cell, 1, shape=(vertices.shape[1],),
                                lagrange_variant=basix.LagrangeVariant.equispaced)
    domain = dolfinx.mesh.create_mesh(MPI.COMM_SELF, np.arange(len(vertices), dtype=np.int64)[None, :],
                                      ufl.Mesh(element), vertices.copy())
    side = mesh.face(domain, axis="x", value=0., name="fixed", tag=1)
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    mapped = mesh._installed_domain(domain)
    assert mapped is not domain
    assert mapped.topology._cpp_object == domain.topology._cpp_object
    assert side.measure.subdomain_data().topology == mapped.topology._cpp_object
    np.testing.assert_array_equal(mapped.geometry.x, domain.geometry.x)
    np.testing.assert_array_equal(mapped.geometry.dofmaps[0], domain.geometry.dofmaps[0])
    np.testing.assert_array_equal(mapped.geometry.input_global_indices, domain.geometry.input_global_indices)
    assert mesh._installed_domain(mapped) is mapped
