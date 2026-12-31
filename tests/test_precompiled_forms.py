# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Windows pilot: verify refusal before extension load or JIT."""

import json

import dolfinx
import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import platforms
from agentfem.backends._form_pack import binding_digest
from agentfem.backends import _compiled_forms as forms
from agentfem.backends.fenicsx import FEniCSxBackend


def test_profile_pressure_normalization_is_target_independent():
    from decimal import Decimal, localcontext
    from agentfem.boundary_models._soft_pressure import _EXPM1_ONE
    with localcontext() as context:
        context.prec = 80
        assert _EXPM1_ONE == float(Decimal(1).exp() - 1)


def test_tet15_lookup_requires_the_exact_operator_and_basis():
    from agentfem import elements
    from agentfem.elements import tet15_mass
    from agentfem.forms import _operator_signature, _tet15_templates

    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    space = fem.functionspace(domain, elements.tet15_mass_lumped())
    for name, form in _tet15_templates(space).items():
        assert _operator_signature(form) == f"tet15-p2-enriched-v1:{name}"
        changed = 2. * form
        assert _operator_signature(changed) == changed.signature()
    standard = fem.functionspace(domain, ("Lagrange", 2, (3,)))
    for form in _tet15_templates(standard).values():
        assert _operator_signature(form) == form.signature()

    class Permuted:
        dof_transformations_are_identity = True

        def tabulate(self, *args):
            return tet15_mass.scalar_element().tabulate(*args)[:, :, ::-1, :]

    with pytest.raises(ValueError, match="AFM-TET15-BASIS"):
        tet15_mass._check_polynomial_basis(Permuted())


def test_reject_wrong_pack_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="AFM-FORM-PACK"):
        forms.probe()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runtime": {}}))
    with pytest.raises(RuntimeError, match="AFM-FORM-ABI"):
        forms.probe()
    entry = {"module": "libffcx_forms_123", "symbol": "form_123", "sha256": "0" * 64}
    pack = {"runtime": forms.identity(), "forms": {"a": entry},
            "groups": {scope: ["a"] for scope in forms.SCOPES}}
    manifest.write_text(json.dumps(pack))
    with pytest.raises(RuntimeError, match="AFM-FORM-INTEGRITY"):
        forms.probe()
    with pytest.raises(ValueError, match="AFM-FORM-UNSUPPORTED"):
        forms._load("not-in-pack")


def test_supplemental_integrals_are_additive_only():
    base = {scope: ["standard"] for scope in forms.SCOPES}
    entries = {name: {"module": "libffcx_forms_123", "symbol": "form_" + name,
                      "sha256": "a" * 64} for name in ("standard", "extra")}

    def inspect(groups):
        record = {"runtime": forms.identity(), "forms": entries, "groups": groups,
                  "bindings_sha256": binding_digest(entries, groups)}
        return forms._inventory(json.dumps(record).encode())

    groups = {**base, forms.EXTRA: ["extra"]}
    assert inspect(groups)[0] == entries
    with pytest.raises(RuntimeError, match="overlapping"):
        inspect({**base, forms.EXTRA: ["extra", "standard"]})
    groups.pop(forms.SCOPES[0])
    with pytest.raises(RuntimeError, match="incomplete"):
        inspect(groups)


def test_incomplete_history_catalog_is_not_advertised(monkeypatch, tmp_path):
    keys = {group: [group] for group in forms.SCOPES}
    keys.pop("serial_p1_q1_creep_heat_float64")
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"runtime": forms.identity(), "forms": dict(keys), "groups": keys}))
    monkeypatch.setattr(forms, "_import_module", lambda *args: pytest.fail("must check catalogue before loading"))
    with pytest.raises(RuntimeError, match="incomplete installed forms"):
        forms.probe()


def test_region_is_runtime_data_but_two_regions_do_not_collapse():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, cell_type=mesh.CellType.quadrilateral)
    v = ufl.TestFunction(fem.functionspace(domain, ("Lagrange", 1)))
    assert forms.signature(v * ufl.ds(2))[0].signature() == forms.signature(v * ufl.ds(9))[0].signature()
    with pytest.raises(ValueError, match="AFM-FORM-UNSUPPORTED"):
        forms.signature(v * ufl.ds(2) + v * ufl.ds(3))


def test_cell_marker_is_runtime_data_and_requires_local_volume_entities():
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 3)
    other = mesh.create_unit_interval(MPI.COMM_SELF, 3)
    space = fem.functionspace(domain, ("P", 1))
    v = ufl.TestFunction(space)
    assert forms.signature(v*ufl.dx(9))[0].signature() == (v*ufl.dx(1)).signature()
    assert forms.signature(v*ufl.dx(9))[0].signature() != (v*ufl.dx).signature()
    with pytest.raises(forms.UnsupportedForm):
        forms.signature(v*ufl.dx(1) + v*ufl.dx(2))
    with pytest.raises(forms.UnsupportedForm):
        forms.signature(v*ufl.dS(7))

    for owner, dim, marker in ((domain, 0, 1), (other, 1, 1), (domain, 1, 2)):
        tags = mesh.meshtags(owner, dim, np.array([0], dtype=np.int32), marker)
        _, region = forms.signature(v*ufl.Measure("dx", domain=domain, subdomain_data=tags)(1))
        with pytest.raises(ValueError, match="AFM-FORM-REGION"):
            forms._integration_domains(region, space)


def test_readiness_separates_jit_from_pack(monkeypatch, tmp_path):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    assert not platforms.runtime_report().solver_ready
    assert not FEniCSxBackend().descriptor.supports("petsc_linear_solve")
    monkeypatch.setattr(forms, "probe", lambda **kwargs: {"kernels": 10, "modules": 2})
    monkeypatch.setattr(platforms, "_compiler_runtime", lambda: {"jit_ready": False})
    report = platforms.runtime_report()
    assert report.solver_ready
    kernel = report.required["precompiled_forms"]
    backend = FEniCSxBackend().descriptor
    assert (kernel["kernels"], kernel["modules"]) == (10, 2)
    assert kernel["scope"] in kernel["scopes"]
    assert tuple(kernel["scopes"]) == forms.SCOPES
    assert all(backend.supports(scope) for scope in kernel["scopes"])
    assert kernel["spaces"] == list(forms.space_records())
    assert kernel["geometry_degrees"] == [1, 2]
    assert not platforms.runtime_report(initialize_numerics=False).solver_ready


def test_plane_stiffness_is_independent_of_values_and_creation_order(monkeypatch):
    from agentfem import studies
    from agentfem.constitutive import elasticity
    from agentfem.operators.elasticity import stiffness_operator

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.quadrilateral)
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    keys = set()
    for i in range(55):
        steel = elasticity.isotropic_elastic(young=100. + i, poisson=.3, density=1.)
        form = stiffness_operator(u, v, steel, study=study).expression
        values, = form.constants()
        np.testing.assert_array_equal(values.value, [100. + i, .3])
        keys.add(form.signature())
    assert len(keys) == 1


@pytest.mark.parametrize("options,mpc", [({}, None), (None, object())])
def test_reject_explicit_solver_or_mpc_before_assembly(options, mpc):
    from agentfem.backends._serial_linear import PreparedSerialLinear

    with pytest.raises(forms.UnsupportedForm, match="require PETSc"):
        PreparedSerialLinear.from_system(None, None, (), options, mpc)


def test_inventory_distinguishes_import_time_from_form_compilation():
    import ast
    from validation.portability.audit_dependencies import dependencies

    sites = dependencies(ast.parse("""
from dolfinx import fem as f
from dolfinx.fem import petsc as fp
def solve(u):
    import petsc4py.PETSc
    return f.form(u), u.x.petsc_vec
"""))
    assert [(s["kind"], s["scope"]) for s in sites] == [
        ("petsc_module", ""), ("petsc_local", "solve"),
        ("codegen", "solve"), ("petsc_vector", "solve")]


def test_composed_forms_match_catalog_without_jit(monkeypatch):
    from validation.portability.build_forms import kernels
    from agentfem.backends import _serial_linear as serial

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    keys = {forms.signature(expr)[0].signature()
            for expr in kernels("transient_heat", ("hexahedron",), 1)}
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 2, 1, 1, cell_type=mesh.CellType.hexahedron)
    V = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    from agentfem import forms as weak
    mass = weak.mass_form(fem.Constant(domain, 8.), u, v)
    diffusion = weak.diffusion_form(fem.Constant(domain, 2.), u, v)
    rate = fem.Constant(domain, 100.)
    monkeypatch.setattr(serial, "bind", lambda expr, space: (space, forms.signature(expr)[0].signature()))
    matrix = serial._terms(diffusion + rate * mass, V)
    history = serial._terms(rate * ufl.action(mass, fem.Function(V)), V)
    assert len(matrix) == 2 and len(history) == 1
    assert {key for _, key in matrix + history} <= keys


def test_newton_tangent_binds_only_unknown_dependent_terms():
    from agentfem.backends._newton import automatic_tangent

    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    space = fem.functionspace(domain, ("Lagrange", 1))
    u, other = fem.Function(space), fem.Function(space)
    v = ufl.TestFunction(space)
    lhs, load = u**3 * v * ufl.dx, other**3 * v * ufl.dx
    assert automatic_tangent(lhs + load, u).signature() == ufl.derivative(lhs, u).signature()
    with pytest.raises(forms.UnsupportedForm, match="does not depend"):
        automatic_tangent(load, u)


def test_serial_newton_rejects_petsc_options_before_mutating(monkeypatch):
    from agentfem.backends import _newton
    from agentfem import solvers

    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    for options in (solvers.NonlinearSolverOptions(),
                    solvers.newton(linear_solver=solvers.direct_solver(package="superlu_dist"))):
        with pytest.raises(forms.UnsupportedForm, match="direct LU"):
            _newton.attempt(u, None, None, (), options)
    np.testing.assert_array_equal(u.x.array, 0.)


def test_serial_newton_exception_restores_solution(monkeypatch):
    from agentfem import solvers
    from agentfem.backends import _newton
    monkeypatch.setattr(dolfinx, "has_petsc", False)

    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    u.x.array[:] = np.arange(len(u.x.array))
    before = u.x.array.copy()

    def broken(solution, *args, **kwargs):
        solution.x.array[:] = 42.
        raise RuntimeError("trial failure")

    monkeypatch.setattr(_newton, "prepare", lambda *args: (None, None))
    monkeypatch.setattr(_newton, "attempt", broken)
    with pytest.raises(RuntimeError, match="trial failure"):
        solvers.solve_nonlinear_problem(None, u, jacobian_form=object())
    np.testing.assert_array_equal(u.x.array, before)


def test_installed_scopes_distinguish_shell_sampling_and_geometry():
    records = list(forms.space_records())
    assert {r["physics"] for r in records} == {v[0] for v in forms.CATALOG.values()}
    sections = [r for r in records if r["physics"] == "shell_gradient"]
    assert all(not r["global_equilibrium"] and r["quadrature_degree"] == 2 for r in sections)
    assert {(r["cells"][0], r["degree"], r["rotation"]) for r in sections} == {
        ("triangle", 2, "CR1"), ("quadrilateral", 1, "Q1")}
    assert {r["physics"] for r in records if r["geometry_degree"] == 2} == {"curved_solid"}


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral", "tetrahedron", "hexahedron"])
def test_linear_bulk_mesh_shortcut_reuses_the_same_reference_basis(monkeypatch, cell):
    import basix
    from agentfem import mesh as geometry

    shape = basix.CellType[cell]
    dimension = len(basix.topology(shape)) - 1
    grid = dict(axes=([0., 1.],)*dimension, cell_type=cell)
    conventional = geometry.mapped_grid(**grid)
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    installed = geometry.mapped_grid(**grid)
    standard = (mesh.create_unit_square if dimension == 2 else mesh.create_unit_cube)(
        MPI.COMM_WORLD, *(1,)*dimension, cell_type=mesh.CellType[cell])
    assert installed.ufl_domain().ufl_coordinate_element() == standard.ufl_domain().ufl_coordinate_element()
    points, _ = basix.make_quadrature(shape, 6)
    def coordinate(domain):
        return domain.ufl_domain().ufl_coordinate_element().basix_element
    a, b = coordinate(conventional), coordinate(installed)
    assert a.entity_dofs == b.entity_dofs
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.tabulate(2, points), b.tabulate(2, points))


def test_serial_shell_solver_does_not_override_explicit_requests():
    from agentfem import solvers
    from agentfem.backends._newton import direct_policy
    settings = solvers.NonlinearSolverOptions(atol=1.e-12, rtol=1.e-11, max_it=23).petsc_options()
    policy = direct_policy(settings)
    assert (policy.absolute_tolerance, policy.relative_tolerance, policy.maximum_iterations) == (
        1.e-12, 1.e-11, 23)
    for key, value in (("pc_factor_mat_solver_type", "superlu_dist"), ("ksp_type", "cg"),
                       ("snes_linesearch_type", "l2"), ("ksp_rtol", 1.e-12)):
        with pytest.raises(forms.UnsupportedForm, match=key):
            direct_policy({**settings, key: value})


def test_serial_compensated_product_captures_small_defect():
    from scipy.sparse import csr_matrix
    from agentfem.backends._newton import _accurate_defect
    # Cancellation in the row sum and in the product itself.
    matrix = csr_matrix([[1e16, 1., -1e16, 0.], [0., 0., 0., 1. + 2.**-27]])
    x = np.array([1., 1., 1., 1. - 2.**-27])
    defect = _accurate_defect(matrix, x, np.array([0., 1.]))
    np.testing.assert_array_equal(defect, [-1., 2.**-54])


def test_local_increment_cannot_replace_absolute_positions():
    from agentfem.backends._newton import _gradient_translation
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 1, cell_type=mesh.CellType.quadrilateral)
    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
    u = fem.Function(V)
    v = ufl.TestFunction(V)
    gradient = ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx
    assert _gradient_translation(gradient + ufl.inner(u, v)*ufl.dx, u) is None
    local = _gradient_translation(gradient, u)
    u.x.array[:] = 1.e8
    local.tail.x.array[:] = np.arange(u.x.array.size)*1.e-12
    local.update()
    assert np.any(local.field.x.array)
    np.testing.assert_array_equal(u.x.array, 1.e8)


def test_cell_expression_keys_ignore_counter_but_preserve_variable_identity():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    x = ufl.SpatialCoordinate(domain)[0]
    points = np.array([[.25, .25]])
    def key(shared):
        first = ufl.variable(x)
        second = first if shared else ufl.variable(x)
        return forms.expression_key(ufl.diff(first * second, first), points)
    assert key(True) == key(True)
    assert key(False) == key(False)
    assert key(False) != key(True)


def test_cell_expression_key_distinguishes_point_order():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    points = np.array([[.25, .25], [.5, .25]])
    x = ufl.SpatialCoordinate(domain)
    key = forms.expression_key(x, points)
    assert key != forms.expression_key(x, points[::-1])
    with np.printoptions(precision=0, threshold=1):
        assert key == forms.expression_key(x, points.copy())


def test_incomplete_j2_does_not_publish_or_change_loading_tangent(tmp_path):
    from dataclasses import replace
    from validation.portability.j2 import specimen

    step = specimen()
    step.solve(until=.375)
    assert step.accepted_increments[-1].plastic_points > 0
    tangent = step.state.tangent.values.copy()
    step.solver_options = replace(step.solver_options, error_if_not_converged=False,
                                  maximum_iterations=1, absolute_tolerance=1.e-30,
                                  relative_tolerance=1.e-30)
    path = tmp_path / "failed.xdmf"
    with pytest.raises(RuntimeError, match="incomplete J2"):
        step.solve_result(output=path, strict_output=True)
    assert not path.exists() and not path.with_suffix(".h5").exists()
    assert step.accepted_load_factor == .375
    np.testing.assert_array_equal(step.state.tangent.values, tangent)


def test_inventory_checks_every_binary_without_importing_it(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    entries = {}
    for key in ("a", "b"):
        name = "libffcx_forms_" + key
        path = tmp_path / (name + forms.identity()["extension"])
        path.write_bytes(key.encode())
        entries[key] = {"module": name, "symbol": "form_" + key,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    pack = {"runtime": forms.identity(), "forms": entries,
            "groups": {scope: list(entries) for scope in forms.SCOPES}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(pack))
    reads = Mock(wraps=forms._manifest)
    monkeypatch.setattr(forms, "_manifest", reads)
    util = Mock()
    util.module_from_spec.side_effect = [
        SimpleNamespace(lib=SimpleNamespace(form_a=1)),
        SimpleNamespace(lib=SimpleNamespace(form_b=2)),
        SimpleNamespace(lib=SimpleNamespace(form_b=2)),
    ]
    monkeypatch.setattr(forms, "importlib", SimpleNamespace(util=util))
    forms.probe(load=False)
    assert reads.call_count == 1
    util.module_from_spec.assert_not_called()
    forms.probe()
    assert reads.call_count == 2
    assert util.module_from_spec.call_count == 2
    forms.probe()
    assert reads.call_count == 3
    assert util.module_from_spec.call_count == 2

    # Revalidate even after a successful load, including same-size updates.
    path.write_bytes(b"x")
    for load in (True, False):
        with pytest.raises(RuntimeError, match="AFM-FORM-INTEGRITY"):
            forms.probe(load=load)
    path.write_bytes(b"b")
    entries["b"]["symbol"] = "form_wrong"
    manifest.write_text(json.dumps(pack))
    with pytest.raises(RuntimeError, match="unexpected form symbol"):
        forms.probe()
    assert util.module_from_spec.call_count == 3

    entries["b"]["symbol"] = "form_b"
    pack["groups"][forms.SCOPES[0]].append("b")
    manifest.write_text(json.dumps(pack))
    with pytest.raises(RuntimeError, match="incomplete installed forms"):
        forms.probe()
    assert util.module_from_spec.call_count == 3


def test_grouped_bindings_check_digest_and_ufcx_identity(tmp_path, monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import Mock

    a, b = "a" * 128, "b" * 128
    name = "libffcx_forms_123"
    data = b"library"
    (tmp_path / (name + forms.identity()["extension"])).write_bytes(data)
    entries = {k: {"module": name, "symbol": "form_" + k[0], "sha256": sha256(data).hexdigest()}
               for k in (a, b)}
    groups = {s: [a, b] for s in forms.SCOPES}
    record = {"runtime": forms.identity(), "groups": groups,
              "forms": entries, "bindings_sha256": binding_digest(entries, groups)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(record))
    monkeypatch.setattr(forms, "directory", lambda: tmp_path)
    util = Mock()
    lib = SimpleNamespace(form_a=SimpleNamespace(signature=a.encode()),
                          form_b=SimpleNamespace(signature=b.encode()))
    util.module_from_spec.return_value = SimpleNamespace(lib=lib, ffi=SimpleNamespace(string=bytes))
    monkeypatch.setattr(forms, "importlib", SimpleNamespace(util=util))
    try:
        assert forms.probe(load=False) == {"kernels": 2, "modules": 1}
        util.module_from_spec.assert_not_called()
        assert forms._load(b)[1] is lib.form_b
        assert forms._load(a)[1] is lib.form_a
        forms.probe()
        util.module_from_spec.assert_called_once()

        # All symbols still exist in the union, but one capability lost its kernel.
        group = record["groups"][forms.SCOPES[0]]
        group.remove(b)
        manifest.write_text(json.dumps(record))
        with pytest.raises(RuntimeError, match="bindings changed"):
            forms.probe(load=False)
        with pytest.raises(RuntimeError, match="bindings changed"):
            forms._load(b)
        group.append(b)

        entries[a]["symbol"] = "form_b"
        manifest.write_text(json.dumps(record))
        with pytest.raises(RuntimeError, match="duplicate kernel"):
            forms.probe()
        entries[b]["symbol"] = "form_a"
        manifest.write_text(json.dumps(record))
        with pytest.raises(RuntimeError, match="bindings changed"):
            forms.probe(load=False)
        record["bindings_sha256"] = binding_digest(entries, groups)
        manifest.write_text(json.dumps(record))
        with pytest.raises(RuntimeError, match="mismatched form signature"):
            forms.probe()
    finally:
        forms._load.cache_clear()
