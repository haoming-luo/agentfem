# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small independent numerical controls for the serial structural backend."""

from types import SimpleNamespace

import dolfinx
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags, eye

from agentfem import operators
from agentfem.backends import _dual
from agentfem.backends._serial_stability import critical_modes
from agentfem.operators.discrete import DiscreteVectorSum
from agentfem.time.stability import linear_solid_stability


def solve(k, kg, free, modes=1):
    return critical_modes(k, kg, free, modes=modes, tolerance=1.e-10, maximum_iterations=300)[0]


def test_indefinite_stress_and_constrained_dof():
    # The most negative reciprocal is not a compressive critical mode.
    # Eliminate an artificial small positive factor on the support first.
    rng = np.random.default_rng(42)
    transform = np.eye(9) + rng.normal(scale=.05, size=(9, 9))
    transform[0, 1:] = 0.
    k = csr_matrix(transform.T @ transform)
    kg = csr_matrix(transform.T @ np.diag([-100., 40., 0., -2., -.25, 1., 2., 3., 4.]) @ transform)
    free = np.arange(1, 9)
    for scale in (1., 3.):
        pairs = solve(k, scale * kg, free, modes=2)
        np.testing.assert_allclose([p[0] * scale for p in pairs], [.5, 4.], rtol=1.e-11)
        for factor, v, error in pairs:
            assert error < 1.e-11
            np.testing.assert_allclose((k + scale * factor * kg)[1:, 1:] @ v, 0., atol=1.e-12)


def test_invalid_pencils_fail_explicitly():
    k, free = eye(7, format="csr"), np.arange(7)
    for kg in (k, k * 0.):
        with pytest.raises(RuntimeError, match="AFM-BUCKLING-004"):
            solve(k, kg, free)
    for kg in (diags(np.ones(6), 1, format="csr"), k * np.nan):
        with pytest.raises(ValueError, match="finite and symmetric"):
            solve(k, kg, free)
    with pytest.raises(ValueError, match="AFM-BUCKLING-003"):
        solve(k, -k, free[:2])


def test_explicit_bound_cannot_cancel_signed_off_diagonal(monkeypatch):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    k = csr_matrix([[5., -3.], [-3., 4.]])
    monkeypatch.setattr(operators, "assemble_matrix", lambda op: k)
    mass = SimpleNamespace(mass=np.array([2., 1.]))
    record = linear_solid_stability(None, mass, safety_factor=.75)
    assert record.spectral_radius_upper_bound == pytest.approx(7.)
    assert record.selected == pytest.approx(1.5 / np.sqrt(7.))
    for bad in (0., -1., np.nan):
        mass.mass[1] = bad
        with pytest.raises(ValueError, match="positive finite"):
            linear_solid_stability(None, mass)


def test_serial_dual_composition_and_parallel_rejection(monkeypatch):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    comm = SimpleNamespace(size=1)
    space = SimpleNamespace(mesh=SimpleNamespace(comm=comm))
    field = SimpleNamespace(function_space=space, x=SimpleNamespace(array=np.ones(2)))
    force = _dual.assemble(field, lambda a: np.add.at(a, [0, 0, 1], [1., 2., -4.]), label="test")
    monkeypatch.setattr(operators.core, "assemble_vector", lambda op: op)
    other = np.array([1., 2.])
    result = DiscreteVectorSum(((2., force), (-1., other))).assemble_vector()
    np.testing.assert_array_equal(result, [5., -10.])
    np.testing.assert_array_equal(force, [3., -4.])
    with pytest.raises(ValueError, match="Incompatible"):
        _dual.accumulate(result, 1., np.zeros(1))
    comm.size = 2
    with pytest.raises(ValueError, match="one rank"):
        _dual.assemble(field, lambda a: None, label="test")


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_history_pack_covers_live_material_weak_forms(cell, monkeypatch):
    """A new state schema or thickness must not require a new binary."""
    from pathlib import Path
    import runpy

    from dolfinx import mesh
    from mpi4py import MPI
    from agentfem import fields, models, studies
    from agentfem.backends import _compiled_forms as pack, _newton
    from agentfem.constitutive import quadrature

    root = Path(__file__).resolve().parents[1]
    factory = runpy.run_path(str(root / "validation/portability/finite_history_forms.py"))
    law = runpy.run_path(str(root / "examples/history_material/material.py"))["HistoryMaterial"]
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, cell_type=mesh.CellType[cell])
    signatures = {
        pack.expression_key(*item) if isinstance(item, tuple) else pack.signature(item)[0].signature()
        for item in factory["finite_history_forms"](domain, 1)
    }
    assert len(signatures) == 7
    original_prepare, original_expression = _newton.prepare, quadrature._cell_expression
    seen = set()

    def prepare(r, j, *args):
        seen.update(pack.signature(term)[0].signature() for term in (r, j))
        return original_prepare(r, j, *args)

    def expression(expr, points):
        seen.add(pack.expression_key(expr, points))
        return original_expression(expr, points)

    monkeypatch.setattr(_newton, "prepare", prepare)
    monkeypatch.setattr(quadrature, "_cell_expression", expression)
    for mechanism, thickness in (("viscoelastic", 1.), ("damage", 2.)):
        model = models.create(mesh=domain, study=studies.static_solid(
            dimension=2, assumption="plane_strain", nonlinear=True))
        u = model.field(fields.displacement(domain, degree=1))
        model.material(law(mechanism=mechanism))
        model.step(target=u, duration=1., reference_thickness=thickness)
    assert len(seen) >= 3 and seen <= signatures


@pytest.mark.parametrize("periodic", [False, True])
def test_prepared_factorization_reuses_lift_with_and_without_periodic_pairs(periodic):
    """Three springs, nonzero support, and an optional x1=x2 tie. Reuse the LU."""
    from agentfem.backends._serial_linear import PreparedSerialLinear
    from agentfem.backends._serial_periodic import SerialPeriodic

    system = PreparedSerialLinear.__new__(PreparedSerialLinear)
    support = np.array([0])
    value = np.array([1.])
    system.bcs = [SimpleNamespace(dof_indices=lambda: (support, 1),
                                  set=lambda x: x.__setitem__(0, value[0]))]
    system.solution = SimpleNamespace(x=SimpleNamespace(array=np.zeros(3)), ufl_shape=())
    system.signatures, system.constants, system._matrix_inputs = [], [], []
    force = np.array([0., 3., 5.])
    system._load_vector = force.copy
    graph = None
    if periodic:
        graph = SerialPeriodic.__new__(SerialPeriodic)
        graph.roots, graph.slaves = np.array([1]), np.array([2])
    K = csr_matrix([[2., -1., -1.], [-1., 3., 0.], [-1., 0., 4.]])
    system._factorize(K, require_support=True, graph=graph)
    factor = system.factor
    for prescribed in (1., -2.):
        value[0] = prescribed
        x = system.solve().x.array
        free = ([(8. + 2. * prescribed) / 7.] * 2 if periodic else
                [(3. + prescribed) / 3., (5. + prescribed) / 4.])
        np.testing.assert_allclose(x, [prescribed, *free], atol=1.e-14, rtol=0.)
        assert system.factor is factor
        assert ("periodic_relative_error" in system.summary()) == periodic
    assert system.solve_count == 2
    force[:] = (2., 7., -4.)
    fresh = K.toarray()
    reduced = np.ones((2, 1)) if periodic else np.eye(2)
    rhs = reduced.T @ (force[1:] - fresh[1:, 0] * value[0])
    expected = np.r_[value, reduced @ np.linalg.solve(reduced.T @ fresh[1:, 1:] @ reduced, rhs)]
    np.testing.assert_allclose(system.solve().x.array, expected, atol=1.e-14, rtol=0.)
    assert system.last_solve_info.constrained_residual_sum == pytest.approx(
        (fresh @ expected - force)[0], rel=0., abs=1.e-14)
    assert system.factor is factor
    stiffness = SimpleNamespace(value=np.array([3.]))
    system.constants = [(stiffness, np.array([2.]))]
    with pytest.raises(ValueError, match="matrix constants"):
        system.solve()
    stiffness.value[0] = 2.
    support[0] = 1
    with pytest.raises(ValueError, match="constrained DOFs"):
        system.solve()
    assert system.solve_count == 3 and system.last_solve_info is None
    system.close()
    with pytest.raises(RuntimeError, match="closed"):
        system.solve()
