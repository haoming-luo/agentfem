# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Distinguish interpolation stiffness from material stiffness in solid bending.

These are imposed displacement fields, not load-controlled beam solutions.
The closed-form Q1 excess is diagnostic, not an acceptable physical error.
"""

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import operators
from agentfem.constitutive.elasticity import isotropic_elastic


def bending_energy_ratio(nx, nz, nu, *, degree=1, distorted=False):
    length, thickness, E, curvature = 4., 1., 100., .01
    domain = mesh.create_box(
        MPI.COMM_SELF, [np.array([0., 0., -.5]), np.array([length, 1., .5])],
        (nx, 1, nz), cell_type=mesh.CellType.hexahedron)
    if distorted:
        x, y, z = domain.geometry.x.T
        # Change the interior grid while preserving the rectangular boundary.
        x += .15*length/nx*np.sin(np.pi*x/length)*np.cos(np.pi*z)*(2*y-1)
    V = fem.functionspace(domain, ("P", degree, (3,)))
    state = fem.Function(V)
    # Plane strain in y. Choose transverse contraction for sigma_zz = 0;
    # the exact continuum field has no shear anywhere.
    state.interpolate(lambda x: curvature*np.array([
        -x[0]*x[2], 0*x[1], .5*(x[0]**2+nu/(1-nu)*x[2]**2)]))
    props = isotropic_elastic(young=E, poisson=nu, density=1.)
    op = operators.stiffness_operator(ufl.TrialFunction(V), ufl.TestFunction(V), props,
                                     measure=ufl.dx(metadata={"quadrature_degree": 6}))
    energy2 = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, state), state)))
    return energy2 / (E/(1-nu**2)*curvature**2*length*thickness**3/12)


@pytest.mark.parametrize("nu", [0., .3, .499])
def test_full_integration_hex8_bending_excess(nu, record_property):
    # Q1 differentiates x² and z² at the cell centre. Integrating the
    # squared derivative errors yields two independent positive terms.
    for nx, nz in ((1, 1), (4, 1), (4, 4)):
        shear = (1-nu)/2*(4/nx)**2
        transverse = nu**2/(1-2*nu)/nz**2
        observed = bending_energy_ratio(nx, nz, nu)
        record_property(f"energy_ratio_{nx}x{nz}", observed)
        assert observed == pytest.approx(1+shear+transverse, rel=1e-10)


@pytest.mark.parametrize("nu", [.3, .499])
def test_distorted_hex_bending_refinement_and_quadratic_control(nu, record_property):
    coarse, fine = [bending_energy_ratio(n, n, nu, distorted=True) for n in (4, 8)]
    control = bending_energy_ratio(4, 4, nu, degree=2, distorted=True)
    record_property("energy_ratios_q1_4_q1_8_q2_4", [coarse, fine, control])
    assert 0 < fine-1 < (coarse-1)/2
    assert control == pytest.approx(1., rel=1e-10)
