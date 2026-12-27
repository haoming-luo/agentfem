# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Full integration to cell-local nodes, without averaging between materials."""
import numpy as np
import pytest
from dolfinx import mesh
from mpi4py import MPI

from agentfem import constitutive, results


def domain(dim):
    if dim == 3:
        return mesh.create_unit_cube(MPI.COMM_SELF,2,1,1,cell_type=mesh.CellType.hexahedron)
    return mesh.create_unit_square(MPI.COMM_SELF,2,1,cell_type=mesh.CellType.quadrilateral)


@pytest.mark.parametrize("dim", [2, 3])
def test_constants_and_discontinuous_traces(dim):
    m = domain(dim)
    q = constitutive.QuadratureField.create(m, name="p", degree=2)
    ips = q.owned_physical_points
    q.assign(np.where(ips[:,:,0]<.5, 12., -8.).ravel())
    original = q.owned_values.copy()
    recovered = results.extrapolate_element_nodes(q)
    assert recovered.location == "element_nodes"
    assert not recovered.processing["material_boundary_averaging"]
    np.testing.assert_array_equal(q.owned_values, original)
    points = recovered.owned_coordinates
    assert points.shape == (2, 2**dim, dim)
    x = points[:,:,0]
    edges = recovered.owned_values[np.isclose(x, .5)]
    np.testing.assert_allclose(np.sort(edges), np.repeat([-8.,12.],2**(dim-1)))


@pytest.mark.parametrize("dim", [2, 3])
def test_tensor_patch_on_distorted_cells_and_reordered_rule(dim):
    m = domain(dim)
    x,y,z = m.geometry.x.T
    x += .15*x*y
    if dim == 3:
        z += .1*x*z
    q = constitutive.QuadratureField.create(m, name="stress", degree=3, value_shape=(3,3))
    # Explicitly permute values and their sites together to test reference indexing.
    q.points = q.points[::-1].copy()
    def tensor(p):
        val = 4. + p @ np.arange(1.,dim+1)
        return val[...,None,None]*np.arange(9.).reshape(3,3)
    q.assign(tensor(q.owned_physical_points).reshape(-1,3,3))
    item = results.FieldResult("S", q.function, "Pa", "quadrature_points", sampling=q)
    recovered = results.extrapolate_element_nodes(item)
    assert recovered.unit == "Pa" and recovered.name == "S_ELEMENT_NODES"
    np.testing.assert_allclose(recovered.owned_values, tensor(recovered.owned_coordinates), atol=1.e-11)


def test_element_nodes_reject_unsupported_rule_or_cell():
    for degree in (1, 4):
        q = constitutive.QuadratureField.create(domain(2),name="e",degree=degree)
        with pytest.raises(ValueError, match="Gauss"):
            results.extrapolate_element_nodes(q)
    q = constitutive.QuadratureField.create(mesh.create_unit_square(MPI.COMM_SELF,1,1),
                                             name="e",degree=2)
    with pytest.raises(ValueError, match="Quad4"):
        results.extrapolate_element_nodes(q)
    with pytest.raises(TypeError, match="QuadratureField"):
        results.extrapolate_element_nodes(q.function)


def test_recovered_section_resultant_without_averaging():
    from agentfem import mesh as regions

    m = domain(2)
    q = constitutive.QuadratureField.create(m, name="S", degree=2, value_shape=(2, 2))
    x, y = q.owned_physical_points.reshape(-1, 2).T
    s = np.zeros((len(x), 2, 2))
    s[:, 0, 0] = np.where(x > .5, 2. + 3.*y, -100.)
    q.assign(s)
    right = regions.face(m, axis="x", value=1., tag=1)
    recovered = results.extrapolate_element_nodes(q)
    load = results.section_resultant(recovered.field, on=right, about=(1., 0.))
    np.testing.assert_allclose(load.force, [3.5, 0.])
    assert load.moment == pytest.approx(-2.)
    q.function.x.array[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        results.extrapolate_element_nodes(q)
