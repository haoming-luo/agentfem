# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit-volume affine patches for installed stress stiffness and plane-strain tangents."""
import json
from pathlib import Path
import sys

import numpy as np


def verify_mumps_supports():
    """A free bar has a translation mode; one fixed end gives an affine solution."""
    from scipy.sparse import diags
    from agentfem.backends._serial_factor import SingularSystem, factorize

    n = 8192
    K = diags((-1., 2., -1.), (-1, 0, 1), shape=(n, n), format="csr")
    K[0, 0] = K[-1, -1] = 1.
    try:
        factorize(K, "mumps")
    except SingularSystem:
        pass
    else:
        raise AssertionError("MUMPS accepted a free translation mode")

    rhs = np.zeros(n-1)
    rhs[-1] = 1./(n-1)
    u = factorize(K[1:, 1:], "mumps").solve(rhs)
    expected = np.arange(1, n)/(n-1)
    np.testing.assert_allclose(u, expected, atol=1.e-10, rtol=1.e-8)
    return float(np.max(np.abs(u-expected)))


def verify(mode):
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    from dolfinx import fem, mesh
    from mpi4py import MPI
    import ufl
    from agentfem import elements, operators, studies
    from agentfem.operators.elasticity import internal_force_vector, stiffness_operator
    from agentfem.backends import _serial_linear as serial
    from agentfem.constitutive import elasticity, hyperelasticity

    def matrix(form):
        if mode == "petsc":
            from dolfinx.fem import petsc
            a = petsc.assemble_matrix(fem.form(form))
            try:
                a.assemble()
                from petsc4py import PETSc
                ids = np.arange(x.size, dtype=PETSc.IntType)
                return float(x @ (a.getValues(ids, ids) @ x))
            finally:
                a.destroy()
        return float(x @ (serial.assembled_matrix(form) @ x))

    def load(form):
        if mode == "petsc":
            return float(x @ fem.assemble_vector(fem.form(form)).array)
        return float(x @ serial.assembled_load(form))

    measurements = {}

    def check(key, value, exact):
        np.testing.assert_allclose(value, exact, rtol=1.e-11, atol=1.e-12)
        measurements[key] = value

    for cell in ("triangle", "quadrilateral", "tetrahedron", "hexahedron"):
        plane = cell in ("triangle", "quadrilateral")
        dim = 2 if plane else 3
        factory = mesh.create_unit_square if plane else mesh.create_unit_cube
        domain = factory(MPI.COMM_SELF, *(2,)*dim, cell_type=mesh.CellType[cell])
        for degree in (1, 2):
            space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
            u = fem.Function(space)
            u.interpolate(lambda p, dim=dim: np.vstack((p[0], np.zeros_like(p[1:dim]))))
            x = u.x.array.copy()
            for strain in (-.02, .01):
                u.x.array[:] = strain * x
                young, nu = 1200., .25
                mat = elasticity.isotropic_elastic(young=young, poisson=nu, density=1.)
                for assumption in (("plane_stress", "plane_strain") if plane else (None,)):
                    study = studies.static_solid(dimension=dim, assumption=assumption)
                    stress = elasticity.stress(u, mat, study=study)
                    form = operators.geometric_stiffness(u, stress).expression
                    modulus = (young / (1.-nu**2) if assumption == "plane_stress" else
                               young*(1.-nu)/((1.+nu)*(1.-2.*nu)))
                    check(f"{cell}-{degree}-{assumption}-{strain}", matrix(form), modulus*strain)

                if (cell, degree) != ("quadrilateral", 2):
                    continue
                prop = hyperelasticity.neo_hookean(young=young, poisson=nu)
                residual = hyperelasticity.internal_virtual_work(u, ufl.TestFunction(space), prop)
                tangent = hyperelasticity.tangent(residual, u)
                s = 1. + strain
                mu = young/(2*(1.+nu))
                lam = young*nu/((1.+nu)*(1.-2.*nu))
                check(f"PK1-{strain}", load(residual), mu*(s-1./s)+lam*np.log(s)/s)
                check(f"dPK1-{strain}", matrix(tangent),
                      mu*(1.+1./s**2)+lam*(1.-np.log(s))/s**2)
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.tetrahedron)
    space = fem.functionspace(domain, elements.tet15_mass_lumped())
    test = ufl.TestFunction(space)
    study = studies.static_solid(dimension=3)
    u = fem.Function(space)
    u.interpolate(lambda p: np.vstack((p[0], np.zeros_like(p[1:3]))))
    x = u.x.array.copy()
    mat = elasticity.isotropic_elastic(young=1200., poisson=.25, density=1.)
    stiffness = stiffness_operator(ufl.TrialFunction(space), test, mat, study=study)
    check("tet15-stiffness", matrix(stiffness.expression), 1440.)
    u.x.array[:] = -.02 * x
    force = internal_force_vector(u, test, mat, study=study)
    check("tet15-force", load(force.expression), -28.8)
    return measurements


if __name__ == "__main__":
    values = verify(sys.argv[1])
    if sys.argv[1] == "windows":
        print("MUMPS free/fixed bar passed. Max displacement error:", verify_mumps_supports())
    Path(sys.argv[2]).write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(f"Verified {len(values)} independent stiffness and force values.")
