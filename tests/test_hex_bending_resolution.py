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

from agentfem import fields, operators
from agentfem.operators._selective_hex import selective_stiffness
from agentfem.constitutive.elasticity import isotropic_elastic


def bending_energy_ratio(nx, nz, nu, *, degree=1, distorted=False, selective=False):
    length, thickness, E, curvature = 4., 1., 100., .01
    domain = mesh.create_box(
        MPI.COMM_SELF, [np.array([0., 0., -.5]), np.array([length, 1., .5])],
        (nx, 1, nz), cell_type=mesh.CellType.hexahedron)
    if distorted:
        x, y, z = domain.geometry.x.T
        # Change the interior grid while preserving the rectangular boundary.
        x += .15*length/nx*np.sin(np.pi*x/length)*np.cos(np.pi*z)*(2*y-1)
    u = fields.displacement(domain, degree=degree)
    state = u.value
    # Plane strain in y. Choose transverse contraction for sigma_zz = 0;
    # the exact continuum field has no shear anywhere.
    state.interpolate(lambda x: curvature*np.array([
        -x[0]*x[2], 0*x[1], .5*(x[0]**2+nu/(1-nu)*x[2]**2)]))
    props = isotropic_elastic(young=E, poisson=nu, density=1.)
    if selective:
        op = selective_stiffness(u, props)
    else:
        op = operators.stiffness_operator(u.trial, u.test, props, measure=ufl.dx(degree=6))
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


@pytest.mark.parametrize("nu", [.3, .4999])
def test_mean_dilatation_bending(nu, record_property):
    for n in (4, 8):
        # Within each layer only eps_xx fluctuates with depth. Its deviator
        # has squared norm 2/3; the fluctuating pressure is projected out.
        shear = (1-nu)/2*(4/n)**2
        exact = 1+shear+((1-nu)*2/3-1)/n**2
        ratio = bending_energy_ratio(n, n, nu, selective=True)
        full = bending_energy_ratio(n, n, nu)
        record_property(f"full_{n}", full)
        assert full == pytest.approx(1+shear+nu**2/(1-2*nu)/n**2, rel=1e-9)
        record_property(f"selective_{n}", ratio)
        assert ratio == pytest.approx(exact, rel=1e-9)


def test_warped_cell_mean_is_not_midpoint():
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    x, y, z = domain.geometry.x.T
    x += .4*y*z
    y += .2*x*z
    z += .35*x*y
    u = fields.displacement(domain)
    mat = isotropic_elastic(young=100., poisson=.4999, density=1.)
    k = fem.assemble_matrix(fem.form(selective_stiffness(u, mat).expression)).to_dense()
    # Independent pressure condensation: integrate all 24 divergence entries.
    dx = ufl.dx(domain=domain, degree=5)
    volume = fem.assemble_scalar(fem.form(1*dx))
    div = fem.assemble_vector(fem.form(ufl.div(u.test)*dx)).array.copy()
    a = ufl.dev(ufl.sym(ufl.grad(u.trial)))
    b = ufl.dev(ufl.sym(ufl.grad(u.test)))
    dev = fem.assemble_matrix(fem.form(2*mat.mu*ufl.inner(a, b)*ufl.dx(degree=2))).to_dense()
    bulk = mat.young/(3*(1-2*mat.poisson))
    ref = dev + bulk*np.outer(div, div)/volume
    np.testing.assert_allclose(k, ref, atol=1.e-9, rtol=1.e-11)
    eig = np.linalg.eigvalsh(k)
    assert np.max(abs(eig[:6])) < 1.e-9 and eig[6] > .1
    mid = fem.assemble_vector(fem.form(ufl.div(u.test)*ufl.dx(degree=1))).array.copy()
    assert np.linalg.norm(mid-div) > .001


def test_mean_dilatation_affine_patch_and_distributed_work():
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 3, 2, 2, cell_type=mesh.CellType.hexahedron)
    x, y, z = domain.geometry.x.T
    x += .2*y*z
    u = fields.displacement(domain)
    u.value.interpolate(lambda x: np.array([.02*x[0]+.4*x[1], -.4*x[0], -.02*x[2]]))
    mat = isotropic_elastic(young=100., poisson=.4999, density=1.)
    op = selective_stiffness(u, mat)
    work = fem.assemble_scalar(fem.form(ufl.action(ufl.action(op.expression, u.value), u.value)))
    assert domain.comm.allreduce(work) == pytest.approx(4*mat.mu*.02**2, rel=1.e-10)


def test_mean_dilatation_rejects_wrong_space_and_bad_geometry():
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    mat = isotropic_elastic(young=100., poisson=.3, density=1.)
    with pytest.raises(ValueError, match="Q1"):
        selective_stiffness(fields.displacement(domain, degree=2), mat)
    domain.geometry.x[:, 2] *= -1
    with pytest.raises(ValueError, match="Jacobian|inverted"):
        selective_stiffness(fields.displacement(domain), mat)
