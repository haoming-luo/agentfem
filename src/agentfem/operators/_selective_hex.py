# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Mean-dilatation Hex8 stiffness for fixed geometry, isotropic small strain."""

import basix
import numpy as np
import ufl
from dolfinx import fem

from agentfem.elements._uniform_hex import _geometry
from agentfem.materials.properties import ElasticIsotropicProperties
from agentfem.provenance import collective_call
from .core import OperatorForm


def _mean_weights(mesh):
    """Physical mean gradients of the seven nonconstant centred Q1 monomials."""
    space = fem.functionspace(mesh, ("DG", 0, (7, 3)))
    weights = fem.Function(space, name="mean_gradient_weights")
    r, s, t = (basix.cell.geometry(basix.CellType.hexahedron)-.5).T
    modes = np.column_stack((r, s, t, r*s, r*t, s*t, r*s*t))

    def populate():
        count = mesh.topology.index_map(3).size_local
        for start in range(0, count, 1024):
            batch = slice(start, min(start+1024, count))
            x = mesh.geometry.x[mesh.geometry.dofmaps[0][batch]]
            _, gradients, _, _ = _geometry(x)
            weights.x.array.reshape(-1, 7, 3)[space.dofmap.list[batch, 0]] = modes.T @ gradients

    collective_call(populate, comm=mesh.comm, label="Hex8 mean gradient")
    weights.x.scatter_forward()
    return weights


def selective_stiffness(displacement, material):
    """Use full deviatoric integration and one mean volume strain per cell."""
    mesh = displacement.space.mesh
    el = displacement.space.ufl_element()
    if (mesh.topology.cell_name() != "hexahedron" or mesh.geometry.dim != 3
            or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
            or el.family_name != "P" or el.embedded_superdegree != 1
            or el.discontinuous or el.reference_value_shape != (3,)):
        raise ValueError("Mean dilatation requires continuous vector Q1 on Hex8.")
    if type(material) is not ElasticIsotropicProperties:
        raise TypeError("Mean dilatation requires constant isotropic elasticity.")

    weights = _mean_weights(mesh)
    J = ufl.Jacobian(mesh)
    space = fem.functionspace(mesh, ("DG", 1, (3,)))
    shift = fem.Function(space, name="to_cell_centre")
    shift.x.array.reshape(-1, 3)[space.dofmap.list] = .5-space.element.interpolation_points
    r, s, t = shift

    def mean_div(u):
        # At the centre the mixed reference derivatives are exactly the
        # coefficients of the centred polynomial. The constant has zero gradient.
        first = ufl.grad(u)*J
        rs_rt = ufl.grad(first[:, 0])*J
        rs, rt = rs_rt[:, 1], rs_rt[:, 2]
        st, rst = ufl.grad(first[:, 1])*J[:, 2], ufl.grad(rs)*J[:, 2]
        # Translate the derivatives exactly so both terms use one quadrature
        # rule, including in scalar work forms after two UFL actions.
        terms = (first[:, 0]+s*rs+t*rt+s*t*rst, first[:, 1]+r*rs+t*st+r*t*rst,
                 first[:, 2]+r*rt+s*st+r*s*rst, rs+t*rst, rt+s*rst, st+r*rst, rst)
        return sum(ufl.dot(weights[i, :], term) for i, term in enumerate(terms))

    u, v = displacement.trial, displacement.test
    shear = ufl.inner(ufl.dev(ufl.sym(ufl.grad(u))), ufl.dev(ufl.sym(ufl.grad(v))))
    bulk = material.lambda_ + 2*material.mu/3
    return OperatorForm(
        name="K", kind="elastic_stiffness_operator", family="elasticity", role="matrix",
        expression=(2*material.mu*shear + bulk*mean_div(u)*mean_div(v))*ufl.dx(degree=2),
        metadata={"volumetric_strain": "cell_mean", "deviatoric_rule": "2x2x2"},
    )
