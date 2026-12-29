# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact dilation projection for straight T6 and affine nodal Q8 elements."""
import numpy as np
import ufl
from dolfinx import fem

from agentfem.elements._quad8 import quad8_displacement_element
from agentfem.materials.properties import ElasticIsotropicProperties
from agentfem.provenance import collective_call
from .core import OperatorForm


def _projector(displacement):
    mesh = displacement.space.mesh
    el = displacement.space.ufl_element()
    cell = mesh.topology.cell_name()
    if (mesh.geometry.dim != 2 or mesh.topology.dim != 2
            or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Dilatation projection requires affine 2D geometry.")
    triangle = cell == "triangle"
    if triangle:
        if (el.family_name != "P" or el.embedded_superdegree != 2
                or el.discontinuous or el.reference_value_shape != (2,)):
            raise ValueError("Mean dilatation requires a continuous T6 displacement.")
    elif cell == "quadrilateral" and el == quad8_displacement_element():
        def check():
            dofs = mesh.geometry.dofmaps[0]
            for start in range(0, len(dofs), 4096):
                x = mesh.geometry.x[dofs[start:start+4096], :2]
                a, b, c = (x[:, i]-x[:, 0] for i in (1, 2, 3))
                scale = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
                if np.any(np.linalg.norm(c-a-b, axis=1) > 1.e-11*scale):
                    raise ValueError("Projected Q8 requires affine parallelograms.")
        collective_call(check, comm=mesh.comm, label="Q8 projection")
    else:
        raise ValueError("Use straight T6 triangles or affine nodal Q8 quadrilaterals.")

    space = fem.functionspace(mesh, ("DG", 1, (2,)))
    offset = fem.Function(space, name="centred_reference_position")
    offset.x.array.reshape(-1, 2)[space.dofmap.list] = (
        space.element.interpolation_points - (1/3 if triangle else 1/2))
    jac = ufl.Jacobian(mesh)

    def project(u):
        d = ufl.div(u)
        if triangle:
            # An affine function has its mean at the centroid.
            return d - ufl.dot(ufl.grad(d), jac*offset)
        # The divergence belongs to complete P2 on the unit square.
        # Remove the centred quadratic modes, retaining their exact means.
        h = jac.T*ufl.grad(ufl.grad(d))*jac
        return d - 0.5*ufl.dot(offset, h*offset) + ufl.tr(h)/24
    return project, 2 if triangle else 4


def projected_dilatation(displacement):
    """Live div(u) projected to cell constants (T6) or linear functions (Q8).

    For plane-strain in-plane B-bar. Multiply by the 3D bulk modulus
    to obtain signed mean stress; positive pressure has the opposite sign.
    """
    project, _ = _projector(displacement)
    return project(displacement.value)


def stiffness(displacement, material):
    if type(material) is not ElasticIsotropicProperties:
        raise TypeError("Dilatation projection requires constant isotropic elasticity.")
    project, degree = _projector(displacement)
    u, v = displacement.trial, displacement.test
    shear = (ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) -
             ufl.div(u)*ufl.div(v)/2)
    twice_mu = fem.Constant(displacement.space.mesh, float(2*material.mu))
    modulus = fem.Constant(displacement.space.mesh, float(material.lambda_ + material.mu))
    a = (twice_mu*shear + modulus*project(u)*project(v))*ufl.dx(degree=degree)
    return OperatorForm(
        name="K", family="elasticity", role="matrix", kind="elastic_stiffness_operator",
        expression=a, metadata={"projection_dimension": 2,
                                "volumetric_strain": "cell_mean" if degree == 2 else "cell_linear"})
