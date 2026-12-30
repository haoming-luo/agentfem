# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit-volume patches for installed stiffness, inertia and plane-strain tangents."""
import json
from pathlib import Path
import sys

import numpy as np


_HEX20_PATCHES = {"hex20-stiffness", "hex20-mass"}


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


def patches():
    """Independent model requests. Consume each before mutating its live state."""
    from dolfinx import fem, mesh
    from mpi4py import MPI
    import ufl
    from agentfem import elements, fields, forms, operators, studies
    from agentfem.operators.elasticity import internal_force_vector, stiffness_operator
    from agentfem.backends._compiled_forms import CATALOG, PLANE
    from agentfem.constitutive import elasticity, hyperelasticity

    spaces = sorted({(cell, degree) for family, cells, degree in CATALOG.values()
                     if family == "elasticity" for cell in cells})
    for cell, degree in spaces:
        plane = cell in PLANE
        dim = 2 if plane else 3
        factory = mesh.create_unit_square if plane else mesh.create_unit_cube
        domain = factory(MPI.COMM_SELF, *(2,)*dim, cell_type=mesh.CellType[cell])
        space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
        u = fem.Function(space)
        u.interpolate(lambda p, dim=dim: np.vstack((p[0], np.zeros_like(p[1:dim]))))
        x = u.x.array.copy()
        # Integral of x^2 over a unit cell. These public entry points share
        # a single kernel even though coefficients and API names differ.
        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        for operator in (forms.mass_form, forms.damping_form, forms.inertial_form):
            coefficient = fem.Constant(domain, 7.5)
            form = operator(coefficient, trial, test)
            yield f"{cell}-{degree}-{operator.__name__}", form, x, 7.5 / 3.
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
                yield f"{cell}-{degree}-{assumption}-{strain}", form, x, modulus*strain
                if strain > 0:
                    tangent = forms.stiffness_form(
                        elasticity.stress(trial, mat, study=study),
                        elasticity.strain(test, study=study))
                    yield f"{cell}-{degree}-{assumption}-K", tangent, x, modulus
            if (cell, degree) != ("quadrilateral", 2):
                continue
            prop = hyperelasticity.neo_hookean(young=young, poisson=nu)
            residual = hyperelasticity.internal_virtual_work(u, ufl.TestFunction(space), prop)
            tangent = hyperelasticity.tangent(residual, u)
            s = 1. + strain
            mu = young/(2*(1.+nu))
            lam = young*nu/((1.+nu)*(1.-2.*nu))
            yield f"PK1-{strain}", residual, x, mu*(s-1./s)+lam*np.log(s)/s
            yield f"dPK1-{strain}", tangent, x, mu*(1.+1./s**2)+lam*(1.-np.log(s))/s**2
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.tetrahedron)
    space = fem.functionspace(domain, elements.tet15_mass_lumped())
    test = ufl.TestFunction(space)
    study = studies.static_solid(dimension=3)
    u = fem.Function(space)
    u.interpolate(lambda p: np.vstack((p[0], np.zeros_like(p[1:3]))))
    x = u.x.array.copy()
    mat = elasticity.isotropic_elastic(young=1200., poisson=.25, density=1.)
    stiffness = stiffness_operator(ufl.TrialFunction(space), test, mat, study=study)
    yield "tet15-stiffness", stiffness.expression, x, 1440.
    u.x.array[:] = -.02 * x
    force = internal_force_vector(u, test, mat, study=study)
    yield "tet15-force", force.expression, x, -28.8

    # u = (x², 0, 0): the unit cube integrates (2x)² to 4/3 and x⁴ to 1/5.
    # A linear brick or reduced quadrature cannot reproduce both moments.
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 2, 1, 1, cell_type=mesh.CellType.hexahedron)
    field = fields.displacement(domain, element=elements.hex20_displacement_element())
    field.value.interpolate(lambda p: np.vstack((p[0]**2, np.zeros_like(p[1:3]))))
    x = field.value.x.array.copy()
    dx = ufl.dx(degree=4)
    K = operators.stiffness_operator(field, mat, study=studies.modal_solid(dimension=3), measure=dx)
    M = operators.mass_operator(field, density=7.5, measure=dx)
    yield "hex20-stiffness", K.expression, x, 1440.*4/3
    yield "hex20-mass", M.expression, x, 7.5/5


def verify(mode):
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    from dolfinx import fem
    from agentfem.backends import _serial_linear as serial

    def matrix(form, x):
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

    def load(form, x):
        if mode == "petsc":
            return float(x @ fem.assemble_vector(fem.form(form)).array)
        return float(x @ serial.assembled_load(form))

    measurements = {}
    for key, form, x, exact in patches():
        if mode != "petsc" and key in (*_HEX20_PATCHES, "tet15-stiffness"):
            from agentfem import forms
            from agentfem.backends import _compiled_forms as pack
            space = form.arguments()[0].ufl_function_space()
            normalized, _ = pack.signature(form)
            _, kernel = pack._load(forms._operator_signature(normalized))
            print(key, "Basix builder:", int(kernel.finite_element_hashes[0]),
                  "consumer:", space.element.basix_element.hash(), flush=True)
        if key in measurements:
            raise ValueError(f"Duplicate patch {key}")
        try:
            value = matrix(form, x) if len(form.arguments()) == 2 else load(form, x)
        except Exception as exc:
            exc.add_note(f"Installed {mode} operator: {key}")
            raise
        np.testing.assert_allclose(value, exact, rtol=1.e-11, atol=1.e-12, err_msg=key)
        measurements[key] = value
    if missing := required_patches() - measurements.keys():
        raise ValueError(f"Missing analytical patches: {sorted(missing)}")
    return measurements


def required_patches(*, legacy=False):
    """Independent regression floor. Shrinking the build catalog cannot shrink this set."""
    names = {"tet15-stiffness", "tet15-force"}
    if not legacy:
        names.update(_HEX20_PATCHES)
    for strain in (-.02, .01):
        names.update((f"PK1-{strain}", f"dPK1-{strain}"))
    for cell in ("triangle", "quadrilateral", "tetrahedron", "hexahedron"):
        plane = cell in ("triangle", "quadrilateral")
        for degree in (1, 2):
            prefix = f"{cell}-{degree}-"
            for assumption in (("plane_stress", "plane_strain") if plane else (None,)):
                for strain in (-.02, .01):
                    names.add(f"{prefix}{assumption}-{strain}")
                if not legacy:
                    names.add(f"{prefix}{assumption}-K")
            if not legacy:
                names.update(prefix + term + "_form" for term in ("mass", "damping", "inertial"))
    return names


def _unique_values(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate operator measurement")
    return values


def compare_operators(reference, candidate, *, require_current=False):
    """Read historical pairs offline. Release checks always require current measurements."""
    a, b = (json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_values)
            for path in (reference, candidate))
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise ValueError("Expected operator measurement objects")
    if a.keys() != b.keys():
        raise AssertionError(f"Different operator sets: {sorted(a.keys() ^ b.keys())}")
    required = required_patches()
    historical = (required_patches(legacy=True), required - _HEX20_PATCHES)
    if require_current or a.keys() not in historical:
        if missing := required - a.keys():
            raise AssertionError(f"Missing operator measurements: {sorted(missing)}")
    errors = {}
    for name, value in a.items():
        for number in (value, b[name]):
            if type(number) not in (float, int) or not np.isfinite(number):
                raise AssertionError(f"Invalid operator measurement: {name}")
        error = abs(value - b[name])
        if error > 1.e-12 + 1.e-11 * abs(value):
            raise AssertionError((name, error))
        errors[name] = error
    return errors


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        reference, candidate, *others = map(Path, sys.argv[2:])
        for report in (candidate, *others):
            errors = compare_operators(reference, report, require_current=True)
            print(f"{report}: {len(errors)} matched, max absolute difference {max(errors.values()):.3g}")
        sys.exit(0)
    values = verify(sys.argv[1])
    if sys.argv[1] == "windows":
        print("MUMPS free/fixed bar passed. Max displacement error:", verify_mumps_supports())
    Path(sys.argv[2]).write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(f"Verified {len(values)} independent stiffness and force values.")
