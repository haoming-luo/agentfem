# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit the build without compiling a second pack on the PETSc runner."""
from unittest.mock import Mock
import json

import dolfinx
import numpy as np
import pytest

from agentfem import forms
from agentfem.backends import _compiled_forms as runtime
from validation.portability import build_forms as builder, verify_catalog, verify_stiffness
from validation.portability.audit_dependencies import new_codegen


def test_only_new_unguarded_jit_sites_require_review():
    old = "from dolfinx import fem\ndef assemble(a): return fem.form(a)"
    current = """from dolfinx import fem as f
def assemble(a):
    f.form(a)
    f.form(a)
    f.Expression(a, points)  # jit-only: guarded PETSc diagnostic
"""
    assert list(new_codegen(old, current)) == [(4, "dolfinx.fem.form")]
    assert list(new_codegen("", "from dolfinx.fem import form as make\nmake(a)")) == [
        (2, "dolfinx.fem.form")]


def test_jit_exemptions_only_cover_the_documented_site():
    call = "from dolfinx import fem\ndef solve(x): return fem.form(x)"
    exception = call + "  # jit-only: PETSc diagnostic"
    expected = [(2, "dolfinx.fem.form")]
    assert list(new_codegen(call, exception)) == []
    assert list(new_codegen(exception, call)) == expected
    assert list(new_codegen(call, call.replace("form(x)", "form(2*x)"))) == expected
    assert list(new_codegen("", call + "  # jit-only: ")) == expected
    assert list(new_codegen("", call + "; note = '# jit-only: false'")) == expected


def test_detect_expression_compilers_and_preserve_function_local_aliases():
    code = """def sample(e):
    from ffcx.codegeneration.jit import compile_expressions as build
    return build(e)
def diagnostic(v):
    if enabled:
        from dolfinx.fem.function import Expression as build
        return build(v, points)
def unrelated():
    from project import build
    return build()
"""
    assert list(new_codegen("", code)) == [
        (3, "ffcx.codegeneration.jit.compile_expressions"),
        (7, "dolfinx.fem.function.Expression"),
    ]
    assert list(new_codegen("", "from dolfinx.fem import forms as f\nf.compile_form(a)")) == [
        (2, "dolfinx.fem.forms.compile_form")]


def test_direct_compiler_aliases_and_shadowed_parameters():
    code = """from dolfinx import fem
make = fem.form
def local(make, fem):
    return make(x), fem.form(y)
def solve():
    ops = fem
    sample: Callable = ops.Expression
    return make(x), sample(y, points)
"""
    assert list(new_codegen("", code)) == [
        (8, "dolfinx.fem.form"), (8, "dolfinx.fem.Expression")]


def test_unknown_family_and_unsupported_space_never_become_heat():
    for name, cell, degree in (("typo", "quadrilateral", 1),
                               ("heat", "triangle", 2), ("elasticity", "interval", 1)):
        with pytest.raises(ValueError, match="AFM-FORM-CATALOG"):
            list(builder.kernels(name, (cell,), degree))


def test_registration_is_bidirectional(monkeypatch):
    monkeypatch.setattr(builder, "orphan_forms", lambda *_: (), raising=False)
    monkeypatch.delattr(builder, "heat_forms")
    with pytest.raises(ValueError, match="missing factories .*heat.*undeclared factories .*orphan"):
        builder.factories()


def test_each_declared_cell_requires_kernels(monkeypatch):
    heat = builder.heat_forms

    def incomplete(domain, degree):
        if domain.topology.cell_name() == "triangle":
            yield from heat(domain, degree)

    monkeypatch.setattr(builder, "heat_forms", incomplete)
    with pytest.raises(ValueError, match="empty .*quadrilateral"):
        list(builder.kernels("heat", runtime.PLANE, 1))


def test_public_weak_forms_and_independent_native_requests_are_covered(monkeypatch):
    # Observe the public weak-form calls, including aliases that share a kernel.
    helpers = {n: Mock(wraps=v, __name__=n) for n, v in vars(forms).items()
               if not n.startswith("_") and n.endswith("_form") and callable(v)}
    for name, helper in helpers.items():
        monkeypatch.setattr(forms, name, helper)

    monkeypatch.setattr(dolfinx, "has_petsc", False)
    groups = {scope: set() for scope in runtime.SCOPES}
    required = set()
    for scope, key, obj in builder.plan():
        groups[scope].add(key)
        if not isinstance(obj, tuple) and len(obj.integrals()) > 1:
            required.update((scope, part) for part, _ in builder._integrals([obj]))
    assert required
    assert not {(scope, part) for scope, part in required if part not in groups[scope]}
    assert all(groups.values())
    available = set().union(*groups.values())
    for name, expr, _, _ in verify_stiffness.patches():
        normalized, _ = runtime.signature(expr)
        key = forms._operator_signature(normalized)
        assert key in available, (
            f"Missing native kernel for {name} key={key}. Check validation/portability/build_forms.py")
    missing = sorted(n for n, helper in helpers.items() if not helper.called)
    assert not missing, f"Exercise new public weak forms in a native factory or control: {missing}"


def test_missing_kernel_reports_cell_and_key(monkeypatch):
    from dolfinx import mesh
    from mpi4py import MPI

    monkeypatch.setattr(runtime, "_manifest", lambda root: ({}, {}))
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    with pytest.raises(runtime.UnsupportedForm, match=r"rank-2 integral on triangle .*key=absent"):
        runtime._resolve("absent", domain, "rank-2 integral")


def test_petsc_reference_patches():
    measurements = verify_stiffness.verify("petsc")
    assert {"tet15-force", "tet15-stiffness", "triangle-1-mass_form", "PK1-0.01"} <= measurements.keys()


def test_supplement_deduplicates_standard_and_repeated_integrals():
    from validation.portability.build_coupled_check import integrals
    extra = list(integrals())
    groups = {scope: set() for scope in runtime.SCOPES}
    standard_form = next(expr for _, _, expr in builder.plan() if not isinstance(expr, tuple))
    batches = list(builder._batches(groups, 8, [standard_form, *extra, *extra]))
    assert groups[runtime.EXTRA]
    standard = set().union(*(groups[s] for s in runtime.SCOPES))
    assert standard.isdisjoint(groups[runtime.EXTRA])
    assert sum(map(len, batches)) == len(standard) + len(groups[runtime.EXTRA])


def test_inventory_consumes_forms_without_knowing_the_problem_type():
    import ufl
    from agentfem import fields, mesh

    w = fields.scalar_unknown(mesh.rectangle((0., 0.), (1., 1.), (2, 2)))
    a = w.trial*w.test*ufl.dx

    class IndependentProblem:
        def _precompiled_forms(self):
            yield a

    solve, norm, total = builder.problem_integrals(
        IndependentProblem(), norms=(w.value,), totals=(w.value,))
    assert solve is a
    assert norm.signature() == (ufl.inner(w.value, w.value)*ufl.dx).signature()
    assert total.signature() == (w.value*ufl.dx).signature()


def test_reviewed_integrals_reuse_live_data_and_preserve_explicit_tangent():
    import ufl
    from agentfem import problems, fields, mesh
    from validation.portability import mixed_equations as mixed

    def keys(n, **options):
        problem, exact, dx = mixed.stokes(n, **options)
        values = tuple(problem.unknown.snapshots().values())
        norms, totals = mixed.observables(values, exact, flow=True)
        return {forms._operator_signature(runtime.signature(ufl.Form([i]))[0])
                for form in builder.problem_integrals(problem, measure=dx, norms=norms, totals=totals)
                for i in form.integrals()}

    assert keys(2) == keys(8, gauge=3., sign=-1.)
    u = fields.scalar_unknown(mesh.rectangle((0., 0.), (1., 1.), (2, 2)))
    jacobian = 3*u.value**2*u.trial*u.test*ufl.dx
    residual = u.value**3*u.test*ufl.dx
    problem = problems.nonlinear(residual, u.value, jacobian=jacobian)
    lhs, tangent = builder.problem_integrals(problem)
    assert lhs is residual and tangent is jacobian
    with pytest.raises(TypeError, match="linear system"):
        list(builder.problem_integrals(u))


def test_batch_plan_keeps_distinct_physics_and_shared_references(monkeypatch):
    """Chunking may change file count, never key ownership, type or order."""
    law, other, third = object(), object(), object()
    samples = (object(), object())
    rows = [("A", "a", law), ("A", "expression:p", samples), ("B", "a", law),
            ("B", "b", other), ("A", "c", third)]
    monkeypatch.setattr(builder, "plan", lambda: iter(rows))
    for size in (1, 2, 8):
        groups = {"A": set(), "B": set()}
        batches = list(builder._batches(groups, size))
        assert groups == {"A": {"a", "expression:p", "c"}, "B": {"a", "b"}}
        assert sum(map(len, batches)) == 4
        assert all(0 < len(batch) <= size for batch in batches)
        assert {"expression:p": samples} in batches
        assert [key for batch in batches for key in batch if not key.startswith("expression:")] == ["a", "b", "c"]


def test_catalog_probe_rejects_changed_or_inactive_responses(tmp_path, monkeypatch):
    """A successful import is insufficient evidence for an individual export."""
    monkeypatch.setattr(runtime, "directory", lambda: tmp_path)
    monkeypatch.setattr(runtime, "SCOPES", ("group",))
    monkeypatch.setattr(verify_catalog, "plan", lambda: iter([("group", "key", ("expr", "points"))]))
    manifest = {"forms": {"key": {}}, "groups": {"group": ["key"]}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    reference = np.array([1., 2.])
    values = reference.copy()
    monkeypatch.setattr(verify_catalog, "_evaluate",
                        lambda obj, options, installed: values if installed else reference)
    assert verify_catalog.verify(tmp_path)["scalars"] == 2
    values[1] = 1.
    with pytest.raises(AssertionError, match="group key"):
        verify_catalog.verify(tmp_path)
    values[:] = reference[:] = 0.
    with pytest.raises(ValueError, match="inactive"):
        verify_catalog.verify(tmp_path)
    values[:] = reference[:] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        verify_catalog.verify(tmp_path)
    values[:] = reference[:] = 1.
    manifest["groups"]["group"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inventory"):
        verify_catalog.verify(tmp_path)
