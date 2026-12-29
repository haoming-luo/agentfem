# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests only. No test double is evidence of CUDA execution."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_array
from scipy.sparse.linalg import splu

dolfinx = pytest.importorskip("dolfinx")
from agentfem import solvers
from agentfem.backends import _cudss
from agentfem.backends._local_lu import solve_columns
from agentfem.backends._serial_factor import SingularSystem, factorize


@pytest.fixture
def drivers(monkeypatch):
    records = []

    class Driver:
        def __init__(self, matrix, b, *, execution):
            assert execution == "cuda"
            assert matrix.has_canonical_format and matrix.format == "csr"
            self.a = matrix
            self.layout = b.shape, b.strides
            self.plan_count = self.factor_count = self.solves = self.frees = 0
            self.factorization_info = SimpleNamespace(info=0, npivots=0, diag=np.ones(len(b)))
            records.append(self)

        def plan(self):
            self.plan_count += 1

        def factorize(self):
            self.factor_count += 1
            self.lu = splu(self.a.tocsc())
            return self.factorization_info

        def reset_operands(self, *, a=None, b=None):
            assert (a is None) != (b is None)
            if a is not None:
                np.testing.assert_array_equal(self.a.indptr, a.indptr)
                np.testing.assert_array_equal(self.a.indices, a.indices)
                self.a = a
            else:
                assert b.flags.f_contiguous and (b.shape, b.strides) == self.layout
                self.b = b

        def solve(self):
            self.solves += 1
            return self.lu.solve(self.b)

        def free(self):
            self.frees += 1

    monkeypatch.setattr(_cudss, "driver", lambda: Driver)
    return records, Driver


def test_sparse_factor_does_not_replace_missing_driver(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvmath.sparse.advanced", None)
    a = csr_array(np.eye(2))
    with pytest.raises(_cudss.CudaUnavailable):
        factorize(a, _cudss.PACKAGE)
    np.testing.assert_array_equal(factorize(a).solve(np.ones(2)), 1.)


def test_general_sparse_lu_and_owned_lifetime(drivers):
    records, _ = drivers
    a = csr_array([[2., 2.], [3., 5.]])
    b = np.array([[1., 3.], [2., -4.]])
    saved = b.copy()
    x = solve_columns(a, b, _cudss.PACKAGE)
    np.testing.assert_allclose(a @ x, b)
    np.testing.assert_array_equal(b, saved)
    driver, = records
    assert (driver.plan_count, driver.factor_count, driver.solves, driver.frees) == (1, 1, 1, 1)
    with pytest.raises(SingularSystem):
        factorize(csr_array([[1., 0.], [0., 0.]]), _cudss.PACKAGE)
    with pytest.raises(ValueError):
        factorize(a.astype(np.float32), _cudss.PACKAGE)
    with pytest.raises(ValueError):
        solve_columns(a, np.full(2, np.nan), _cudss.PACKAGE)
    assert records[-1].frees == 1


@pytest.mark.parametrize("fault", ["info", "npivots", "diag"])
def test_bad_or_perturbed_factor_rejected_before_solving(drivers, monkeypatch, fault):
    records, driver = drivers
    original = driver.factorize

    def bad(instance):
        info = original(instance)
        setattr(info, fault, np.array([1., 1.e-22]) if fault == "diag" else 1)
        return info

    monkeypatch.setattr(driver, "factorize", bad)
    with pytest.raises((SingularSystem, RuntimeError)):
        factorize(csr_array(np.eye(2)), _cudss.PACKAGE)
    assert records[-1].solves == 0 and records[-1].frees == 1


def test_wrong_column_rejected_and_released(drivers, monkeypatch):
    records, driver = drivers
    monkeypatch.setattr(driver, "solve", lambda self: np.zeros_like(self.b))
    with pytest.raises(RuntimeError, match="residual"):
        solve_columns(csr_array(np.eye(2)), np.ones(2), _cudss.PACKAGE)
    assert records[-1].frees == 1


@pytest.mark.parametrize("columns", [1, 3])
def test_small_equation_cannot_hide_behind_a_stiffer_block(drivers, monkeypatch, columns):
    """Changing the units of an unrelated row must not hide a missing solution."""
    records, driver = drivers
    original = driver.solve
    matrix = csr_array([[1.e11, 0., -2.e10], [0., 2., -1.], [0., -.5, 3.]])
    values = np.array([2., 1., -1.])
    if columns > 1:
        values = values[:, None] * np.array([1.e8, 0., 1.e-8])
    rhs = matrix @ values
    factor = factorize(matrix, _cudss.PACKAGE, rhs_columns=columns)
    np.testing.assert_allclose(factor.solve(rhs), values, atol=0., rtol=1.e-14)

    def lose_weak_row(self):
        x = original(self)
        x.reshape(3, columns)[1, -1] = 0.
        return x

    monkeypatch.setattr(driver, "solve", lose_weak_row)
    with pytest.raises(RuntimeError, match="residual"):
        factor.solve(rhs)
    assert records[0].frees == 1


@pytest.mark.parametrize("columns", [1, 3])
@pytest.mark.parametrize("permanent", [False, True])
def test_unrelated_large_unknown_cannot_hide_a_lost_field(drivers, monkeypatch, columns, permanent):
    """Both rows are well conditioned. Only the unknowns have different scales."""
    records, driver = drivers
    matrix = csr_array([[1., 0., 0.], [0., 2., -1.], [0., -.5, 3.]])
    expected = np.array([8.e11, 1., -1.])
    if columns > 1:
        expected = expected[:, None] * np.array([1.e6, 0., 1.e-6])
    rhs = matrix @ expected
    original = driver.solve

    def drop_field(self):
        values = original(self)
        if permanent or self.solves == 1:
            values.reshape(3, columns)[1, -1] = 0.
        return values

    monkeypatch.setattr(driver, "solve", drop_field)
    factor = factorize(matrix, _cudss.PACKAGE, rhs_columns=columns)
    with _cudss.measure() as stats:
        if permanent:
            with pytest.raises(RuntimeError, match="residual"):
                factor.solve(rhs)
        else:
            np.testing.assert_allclose(factor.solve(rhs), expected, rtol=1.e-14, atol=0.)
            factor.close()
    assert stats["refinements"] == 1
    assert records[0].solves == stats["solves"] == 2
    assert records[0].frees == records[0].factor_count == records[0].plan_count == 1


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT reference")
@pytest.mark.parametrize("mutation", ["coefficient field", "mesh coordinates"])
def test_prepared_matrix_rejects_stale_inputs_but_rhs_remains_live(drivers, mutation):
    from dolfinx import fem, mesh
    from mpi4py import MPI
    import ufl
    from agentfem.backends._serial_linear import PreparedSerialLinear

    domain = mesh.create_unit_square(MPI.COMM_SELF, 3, 2)
    V = fem.functionspace(domain, ("Lagrange", 1))
    u, k, f = (fem.Function(V) for _ in range(3))
    k.x.array[:] = 2.
    p, q = ufl.TrialFunction(V), ufl.TestFunction(V)
    with PreparedSerialLinear(k*p*q*ufl.dx, f*q*ufl.dx, u, package=_cudss.PACKAGE) as system:
        for load in (2., 4.):
            f.x.array[:] = load
            np.testing.assert_allclose(system.solve().x.array, load / 2., atol=1.e-13)
        old = u.x.array.copy()
        if mutation == "coefficient field":
            k.x.array[-1] = 3.
        else:
            domain.geometry.x[0, 0] += .02
        with pytest.raises(ValueError, match=mutation):
            system.solve()
        np.testing.assert_array_equal(old, u.x.array)
        assert system.last_solve_info is None
    assert len(drivers[0]) == 1 and drivers[0][0].solves == 2
    assert drivers[0][0].frees == 1


def test_public_elastic_solve_and_reuse(drivers):
    from mpi4py import MPI
    from agentfem import constitutive, fields, mesh, models, studies

    records, _ = drivers
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 2, 2),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_elastic(young=1000., poisson=0., density=1.))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
    model.traction((1., 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=2))
    step = model.step(target=u, solver_options=solvers.direct_solver(package=_cudss.PACKAGE))
    result = step.solve_result()
    assert result.quantity("strain_energy") == pytest.approx(0.0005)
    assert records[-1].solves == records[-1].frees == 1
    with step.problem.prepare() as p:
        first = p.solve().x.array.copy()
        np.testing.assert_allclose(first, p.solve().x.array)
        assert p.summary()["solver"]["kind"] == _cudss.ALGEBRA
        assert p.summary()["solver"]["forms"] == ("jit" if dolfinx.has_petsc else "precompiled")
    assert records[-1].factor_count == records[-1].frees == 1
    assert records[-1].solves == 2


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT reference")
def test_nonlinear_j2_newton_keeps_reactions_and_history(drivers):
    from dataclasses import replace
    from test_p1_platform import _j2_nonuniform_bending_patch

    records, _ = drivers
    step, _ = _j2_nonuniform_bending_patch()
    expected = step.solve_result()
    test, _ = _j2_nonuniform_bending_patch()
    test.solver_options = replace(test.solver_options, linear_solver=solvers.direct_solver(
        package=_cudss.PACKAGE))
    result = test.solve_result()
    driver, = records
    assert driver.plan_count == driver.frees == 1 and len(test.accepted_increments) > 1
    assert driver.factor_count == sum(i.iterations for i in test.attempted_increments) > 1
    for key in ("generalized_reaction", "internal_energy", "external_work"):
        np.testing.assert_allclose(result.histories[key].values, expected.histories[key].values,
                                   atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(test.state.stress.values, step.state.stress.values, atol=1.e-8)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="Lifted PETSc reference")
@pytest.mark.parametrize("kind", ["small_strain_material", "finite_strain_material"])
def test_material_newton_reuses_one_plan_and_preserves_prescribed_motion(drivers, kind):
    from dataclasses import replace
    from test_mechanics_resource_lifecycle import make_step

    control, step = make_step(kind), make_step(kind)
    control.solve()
    step.solver_options = replace(step.solver_options,
                                  linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
    with _cudss.measure() as stats:
        step.solve()
    assert len(step.accepted_increments) == len(control.accepted_increments) > 1
    assert stats["plans"] == stats["frees"] == stats["reduction_builds"] == len(drivers[0]) == 1
    assert stats["reduction_reuses"] == stats["factorizations"] + stats["numeric_reuses"] - 1 > 0
    assert stats["solves"] == drivers[0][0].solves >= stats["reduction_reuses"] + 1
    if kind == "small_strain_material":
        assert stats["numeric_reuses"] > 0 and drivers[0][0].factor_count == 1
        # Here the trial is not projected first. The prescribed correction
        # from the lifted PETSc identity rows must reach the displacement.
        assert np.max(np.abs(step.solution.x.array)) == pytest.approx(.002)
    else:
        assert stats["factorizations"] > len(step.accepted_increments)
    np.testing.assert_allclose(step.solution.x.array, control.solution.x.array, atol=1.e-12, rtol=1.e-9)
    snapshot = step.state.snapshot()
    for field, value in control.state.snapshot().items():
        np.testing.assert_allclose(snapshot[field], value, atol=1.e-12, rtol=1.e-9)


def test_failing_rhs_does_not_publish_invalid_state(drivers, monkeypatch):
    records, driver = drivers
    matrix = csr_array(np.eye(2))
    factor = factorize(matrix, _cudss.PACKAGE)
    monkeypatch.setattr(driver, "solve", lambda self: np.array([np.nan, np.nan]))
    with pytest.raises(RuntimeError, match="Invalid cuDSS result"):
        factor.solve(np.ones(2))
    factor.close()
    factor.close()
    assert records[-1].frees == 1
    with pytest.raises(RuntimeError, match="closed"):
        factor.solve(np.ones(2))


def test_cycle_uses_existing_oracle_and_rejects_oversized_trial(drivers, monkeypatch):
    from dataclasses import replace
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import j2
    import nonlinear_verification

    records, _ = drivers
    step = j2.specimen()
    step.solver_options = replace(step.solver_options, linear_solver=solvers.direct_solver(
        package=_cudss.PACKAGE))
    data, reason = nonlinear_verification.history(lambda: step, "extension", fail=True)
    nonlinear_verification.validate(data)
    assert reason and records and all(r.frees == 1 for r in records)
    assert step.summary()["equilibrium"]["algebra"] == _cudss.ALGEBRA


def test_block_layout_and_prepared_vector_plan(drivers):
    records, _ = drivers
    a = csr_array([[2., 2.], [3., 5.]])
    rhs = np.arange(12.).reshape(2, 6)[::-1, ::-2]
    rhs.flags.writeable = False
    for b in (rhs, rhs[:, :1], rhs[:, 0]):
        np.testing.assert_allclose(solve_columns(a, b, _cudss.PACKAGE), np.linalg.solve(a.toarray(), b))
        assert records[-1].solves == records[-1].frees == 1
    factor = factorize(a, _cudss.PACKAGE)
    np.testing.assert_allclose(factor.solve(rhs), np.linalg.solve(a.toarray(), rhs))
    factor.close()


def test_plan_tracks_graph_not_nnz_and_never_reuses_numeric_values(drivers, monkeypatch):
    records, driver = drivers
    a = csr_array([[2., 0.], [1., 5.]])
    rhs = np.array([1., 2.])
    factor = factorize(a, _cudss.PACKAGE)
    a.data *= 2.
    factor.refactor(a)
    np.testing.assert_allclose(a @ factor.solve(rhs), rhs)
    assert len(records) == 1 and records[0].factor_count == 2
    a = a.T.tocsr()
    factor.refactor(a)
    np.testing.assert_allclose(a @ factor.solve(rhs), rhs)
    assert len(records) == 2 and records[0].frees == 1
    monkeypatch.setattr(driver, "factorize", lambda self: SimpleNamespace(info=2))
    with pytest.raises(RuntimeError, match="factorization"):
        factor.refactor(a)
    with pytest.raises(RuntimeError, match="closed"):
        factor.solve(rhs)
    assert all(r.plan_count == r.frees == 1 for r in records)


def test_exact_reuse_tracks_free_operator_and_rechecks_each_rhs(drivers, qualification):
    records, _ = drivers
    report = qualification.check_factor_invalidation()
    assert report["driver"].endswith(".Driver")
    assert report["counters"]["numeric_reuses"] == 2
    assert [driver.factor_count for driver in records] == [2, 1]
    assert [driver.frees for driver in records] == [1, 1]


def test_reduced_plan_preserves_stored_zeros_and_owns_operands(drivers):
    records, _ = drivers
    a = csr_array(np.eye(4) * 5. + 1.)
    free = np.array([True, False, True, True])
    b = np.array([1., -3., 2.])
    plan = _cudss.CudaFactor()
    with _cudss.measure() as stats:
        plan.refactor(a, free=free)
        first = records[0].a
        old = first.toarray()
        np.testing.assert_allclose(plan.solve(b), np.linalg.solve(old, b))
        a.data[2] = 0.  # Preserve the stored location in the reduced stencil.
        a.data[10] += 1.
        new = a.toarray()[free][:, free]
        plan.refactor(a, free=free)
        second = records[0].a
        assert first.nnz == second.nnz == 9
        assert np.shares_memory(first.indices, second.indices)
        assert np.shares_memory(first.indptr, second.indptr)
        assert not np.shares_memory(first.data, second.data)
        a.data.fill(np.nan)
        a.indices.fill(-1)
        a.indptr.fill(-1)
        free.fill(False)
        np.testing.assert_array_equal(first.toarray(), old)
        np.testing.assert_array_equal(second.toarray(), new)
        np.testing.assert_allclose(plan.solve(b), np.linalg.solve(new, b))
        plan.close()
    assert stats["plans"] == stats["reuses"] == stats["frees"] == len(records) == 1
    assert stats["factorizations"] == stats["solves"] == 2
    assert stats["reduction_builds"] == stats["reduction_reuses"] == 1
    assert stats["reused_index_bytes"] == first.indices.nbytes + first.indptr.nbytes


def test_block_map_handles_component_constraints_and_changed_storage(drivers):
    from scipy.sparse import bsr_array

    free = np.array([False, True, True, True, False, True])
    dense = np.eye(6)*12. + np.arange(36).reshape(6, 6)/36.
    b = np.arange(4, dtype=float)
    plan = _cudss.CudaFactor()
    block = bsr_array(dense, blocksize=(3, 3))
    with _cudss.measure() as stats:
        for a in (block, block, block, block.tocsr(), bsr_array(dense, blocksize=(2, 2))):
            if stats["solves"] == 2:
                a.data[0, 1, 2] = 0.
            plan.refactor(a, free=free, reuse_numeric=True)
            reduced = a.toarray()[free][:, free]
            np.testing.assert_array_equal(drivers[0][-1].a.toarray(), reduced)
            np.testing.assert_allclose(plan.solve(b), np.linalg.solve(reduced, b))
        plan.close()
    assert stats["plans"] == stats["frees"] == 3
    assert stats["blocked_reuses"] == 2 and stats["numeric_reuses"] == 1
    assert stats["factorizations"] == 4
    assert stats["setup_ms"] + stats["analysis_ms"] == pytest.approx(stats["plan_ms"])
    assert 0. <= stats["reset_rhs_ms"] <= stats["solve_ms"]


def test_reduction_invalidates_on_source_graph_mask_and_index_width(drivers):
    records, _ = drivers
    a = csr_array([[4., 1., 0., 0.], [1., 5., 0., 0.],
                   [0., 0., 6., 2.], [0., 0., 1., 7.]])
    free = np.array([True, False, True, False])
    b = np.array([3., 1.])
    plan = _cudss.CudaFactor()

    def check():
        plan.refactor(a, free=free)
        np.testing.assert_allclose(plan.solve(b), np.linalg.solve(a.toarray()[free][:, free], b))

    with _cudss.measure() as stats:
        check()
        free[:] = ~free  # Same reduced sparsity, different physical DOFs.
        check()
        a.indices[1] = 2  # Same nnz, a changed row outside the free set.
        check()
        a.indices = a.indices.astype(np.int64)
        a.indptr = a.indptr.astype(np.int64)
        check()
        # A standalone matrix cannot inherit a free-row mapping, or vice versa.
        plan.refactor(a[free][:, free])
        check()
        plan.close()
    assert stats["reduction_builds"] == 5 and not stats["reduction_reuses"]
    assert stats["plans"] == stats["frees"] == len(records) == 6
    assert all(driver.plan_count == driver.factor_count == driver.frees == 1 for driver in records)


def test_reduction_coalesces_raw_columns_without_changing_the_mapping(drivers):
    records, _ = drivers
    a = csr_array([[3., 8., 2.], [1., 5., 3.], [1., 2., 9.]])
    assert a.has_canonical_format
    a.indices[:3] = [2, 0, 0]
    b = np.array([3., 1., 2.])
    plan = _cudss.CudaFactor()
    with _cudss.measure() as stats:
        for x in (3., 1., 0., 2.):
            a.data[0] = x
            plan.refactor(a, free=np.ones(3, dtype=bool))
            expected = np.linalg.solve([[10., 0., x], [1., 5., 3.], [1., 2., 9.]], b)
            np.testing.assert_allclose(plan.solve(b), expected)
        plan.close()
    assert stats["reused_index_bytes"] == 0 and stats["reduction_reuses"] == 3
    assert len(records) == 1 and records[0].factor_count == 4 and records[0].a.nnz == 8


@pytest.mark.parametrize("fault", ["mask", "shape", "empty", "cancel", "zero", "nan", "indices"])
def test_invalid_reduction_releases_before_backend_reuse(drivers, fault):
    records, _ = drivers
    plan = _cudss.CudaFactor()
    a = csr_array([[4., 1.], [1., 2.]])
    free = np.ones(2, dtype=bool)
    plan.refactor(a, free=free)
    error = ValueError
    if fault == "mask":
        free = np.array([0, 1])
    elif fault == "shape":
        free = free[:, None]
    elif fault == "empty":
        free[:] = False
    elif fault == "cancel":
        a.indices[:2] = 0
        a.data[:2] = [1., -1.]
        error = SingularSystem
    elif fault == "zero":
        a.data[:2] = 0.
        error = SingularSystem
    elif fault == "nan":
        a.data[0] = np.nan
    else:
        a.indices[1] = 2
    with pytest.raises(error):
        plan.refactor(a, free=free)
    with pytest.raises(RuntimeError, match="closed"):
        plan.solve(np.ones(2))
    assert len(records) == records[0].factor_count == records[0].frees == 1


@pytest.mark.parametrize("scale", [1.e-250, 1.e250])
def test_bad_column_not_hidden_by_load_scale(drivers, monkeypatch, scale):
    records, driver = drivers
    def wrong_column(self):
        result = self.b.copy()
        result[:, -1] *= .99
        return result

    monkeypatch.setattr(driver, "solve", wrong_column)
    with pytest.raises(RuntimeError, match="residual"):
        solve_columns(csr_array(np.eye(2)), np.diag([1.e250, scale]), _cudss.PACKAGE)
    assert records[-1].frees == 1


def test_gpu_probe_independent_of_cpu_readiness_and_of_other_device(drivers, monkeypatch):
    from agentfem import platforms

    records, _ = drivers
    monkeypatch.setitem(sys.modules, "torch", None)
    normal = platforms.runtime_report()
    assert "gpu_probes" not in normal.execution and not records
    report = platforms.runtime_report(probe_gpu=True)
    assert normal.solver_ready == report.solver_ready
    gpu = report.summary()["execution"]["gpu_probes"]
    assert gpu["nvidia_cudss"] == {"status": "passed"}
    assert gpu["j2_cuda"]["status"] == "unavailable"
    assert records[0].solves == records[0].frees == 1
    assert "optional GPU nvidia_cudss: passed" in report.format()
    with pytest.raises(ValueError, match="initialization"):
        platforms.runtime_report(probe_gpu=True, initialize_numerics=False)


def test_doctor_gpu_rejects_missing_graph_replay(monkeypatch):
    from agentfem import _gpu_probe
    from agentfem.mechanics import _resident_solid

    no_replay = SimpleNamespace(storage=SimpleNamespace(stats={"graph_hits": 0}),
                                advance=lambda *args, **kwargs: {})
    monkeypatch.setattr(_resident_solid, "ResidentSolid", lambda *args, **kwargs: no_replay)
    probe = _gpu_probe._check(_gpu_probe._finite)
    assert probe["status"] == "failed" and "graph replay" in probe["reason"]


def test_doctor_gpu_fails_closed_on_bad_solve(drivers, monkeypatch, capsys):
    import json
    from agentfem import cli

    _, driver = drivers
    monkeypatch.setattr(driver, "solve", lambda self: np.zeros_like(self.b))
    monkeypatch.setitem(sys.modules, "torch", None)
    status = cli.main(["doctor", "--gpu", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (status == 0) == report["solver_ready"]
    sparse = report["execution"]["gpu_probes"]["nvidia_cudss"]
    assert sparse["status"] == "failed"
    assert "residual" in sparse["reason"]


@pytest.mark.skipif(not dolfinx.has_petsc, reason="PETSc reference")
def test_thermal_creep_uses_shared_sparse_policy_for_both_fields(drivers):
    from pathlib import Path
    import runpy

    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                   "tools/profile_thermal_creep.py"))["make_step"]
    control = make_step(2, 8)
    control.solve()
    candidate = make_step(2, 8, factor_solver=_cudss.PACKAGE)
    candidate.solve()
    records, _ = drivers
    assert len(records) == len({r.a.shape for r in records}) == 2
    assert all(r.frees == 1 for r in records)
    assert candidate.accepted_time == control.accepted_time
    for actual, expected in (
        (candidate.solution.x.array, control.solution.x.array),
        (candidate.temperature.value.x.array, control.temperature.value.x.array),
        (candidate.state.creep_strain.values, control.state.creep_strain.values),
        (candidate.state.equivalent_creep_strain.values, control.state.equivalent_creep_strain.values),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(candidate.state.stress.values, control.state.stress.values,
                               rtol=1.e-10, atol=1.e-5)


@pytest.mark.parametrize("adaptive", [False, True])
def test_maxwell_shares_symbolic_plan_until_a_rejection(drivers, qualification, adaptive):
    from dataclasses import replace
    from agentfem import amplitudes, steps
    import maxwell

    def build():
        step = maxwell.specimen()
        if not adaptive:
            return step
        return replace(
            step, steps=None, time_points=None,
            amplitude=amplitudes.Amplitude(name="quadratic", value=lambda t: (t/2.)**2,
                                           serializable=False),
            incrementation=steps.automatic(initial=1., minimum=1./256, maximum=1.,
                                           max_increments=256, max_cutbacks=10),
            time_error_tolerance=.002,
        )

    control, actual = build(), build()
    actual.solver_options = replace(actual.solver_options,
                                    linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
    control.solve()
    with _cudss.measure() as stats:
        actual.solve()
    accepted = actual.accepted_increments
    rejected = len(actual.attempted_increments) - len(accepted)
    assert bool(rejected) == adaptive
    assert len(accepted) == len(control.accepted_increments)
    assert stats["plans"] == stats["frees"] == len(drivers[0]) == rejected + 1
    assert all(r.frees == 1 for r in drivers[0])
    assert stats["numeric_reuses"] > 0
    if not adaptive:
        assert stats["factorizations"] == 1
    np.testing.assert_allclose(actual.solution.x.array, control.solution.x.array, atol=1.e-12)
    np.testing.assert_allclose(actual.state.stress.values, control.state.stress.values, atol=1.e-5)
    np.testing.assert_allclose(actual.reaction_field().x.array, control.reaction_field().x.array,
                               atol=1.e-7)


def test_dynamics_validates_requested_lu_before_assembly(monkeypatch):
    from dataclasses import replace
    from agentfem.backends._compiled_forms import UnsupportedForm
    from agentfem.backends._serial_dynamics import PreparedEffectiveSystem

    lu = solvers.direct_solver(package=_cudss.PACKAGE)
    with pytest.raises(UnsupportedForm, match="direct_solver only"):
        PreparedEffectiveSystem((), None, None, (), replace(lu, ksp_type="cg"))
    monkeypatch.setitem(sys.modules, "nvmath.sparse.advanced", None)
    with pytest.raises(RuntimeError, match="cuDSS|nvmath|CUDA"):
        PreparedEffectiveSystem((), None, None, (), lu)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
@pytest.mark.parametrize("policy", ["reuse", "refresh_each_step"])
def test_weighted_dynamics_keeps_fixed_factors_and_live_loads(drivers, policy):
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    from agentfem import fields, mesh, operators, problems, state
    from agentfem.input_effects import TimeInputUpdate

    domain = mesh.rectangle((0., 0.), (1., 1.), (3, 2), comm=MPI.COMM_SELF)
    w = fields.scalar_unknown(domain, name="motion")
    f = fem.Constant(domain, 0.)
    M = operators.mass_operator(w)
    load = operators.from_ufl(f*w.test*ufl.dx, name="ramp")
    dt, count = .05, 12
    step = problems.implicit_dynamics(
        state=state.second_order_state(w.value), mass=M, stiffness=operators.scale(M, 4.),
        damping=operators.scale(M, .6), force=load, dt=dt, steps=count,
        solver_options=solvers.direct_solver(package=_cudss.PACKAGE),
        update_load=TimeInputUpdate(lambda t: setattr(f, "value", t), effects="rhs"),
        operator_policy=policy, progress=False)
    # Consistent mass cancels out of this uniform response. Use a first-order
    # trapezoidal rule for (u,v) as an independent average-acceleration oracle.
    A = np.array([[0., 1.], [-4., -.6]])
    plus, minus = np.eye(2)+.5*dt*A, np.eye(2)-.5*dt*A
    y = np.zeros(2)
    with _cudss.measure() as stats:
        for i in range(1, count+1):
            step.run(until_step=i)
            y = np.linalg.solve(minus, plus@y + np.array([0., dt**2*(i-.5)]))
            for field, exact in zip((step.state.u, step.state.v, step.state.a),
                                    (*y, i*dt + A[1]@y), strict=True):
                np.testing.assert_allclose(field.value.x.array, exact, rtol=0., atol=2.e-12)
    assert stats["plans"] == stats["frees"] == stats["factorizations"] == (
        1 if policy == "reuse" else count)
    assert stats["solves"] == count
    assert all(d.frees == 1 for d in drivers[0])


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
@pytest.mark.parametrize("method", ["euler", "newmark", "generalized_alpha"])
def test_refreshed_transient_retains_only_valid_analysis(drivers, monkeypatch, method):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu_transient as transient

    transient.check(method)
    step = transient.specimen(method, _cudss.PACKAGE)
    driver = drivers[1]
    factorize = driver.factorize

    def reject(factor):
        if factor.solves == 2:
            raise RuntimeError("interrupted")
        return factorize(factor)

    with monkeypatch.context() as patch:
        patch.setattr(driver, "factorize", reject)
        with pytest.raises(RuntimeError, match="interrupted"):
            step.run()
    assert step.completed_steps == 2 and step._prepared_problem is None
    assert all(driver.frees == 1 for driver in drivers[0])
    step.run()
    for actual, expected in zip(*transient.response(step), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2.e-12)
    assert len(drivers[0]) == 3 and all(driver.frees == 1 for driver in drivers[0])


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
@pytest.mark.parametrize("name", ["coupled", "fourth", "wave", "exchange", "stokes"])
def test_joint_pde_controls_reach_the_sparse_backend(drivers, monkeypatch, name):
    from pathlib import Path
    from agentfem import problems

    if not hasattr(problems, "second_order_transient_run"):
        pytest.skip("Joint 0.6.2 PDE controls require the PDE branch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu_transient as transient

    transient.check_pde(name)
    assert drivers[0] and all(d.frees == 1 for d in drivers[0])


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
@pytest.mark.parametrize("mode", ["static", "two_steps", "cutback"])
def test_generic_newton_dispatch_keeps_jit_and_requested_correction(drivers, monkeypatch, mode):
    import ufl
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from agentfem import constraints, problems, steps

    def unsupported(*args):
        pytest.fail("An AgentFEM correction was routed through PETSc SNES.")

    monkeypatch.setattr(solvers, "_solve_snes", unsupported)
    d = mesh.create_unit_square(MPI.COMM_SELF, 4, 3)
    space = fem.functionspace(d, ("Lagrange", 1))
    u = fem.Function(space)
    v = ufl.TestFunction(space)
    load = fem.Constant(d, 1.)
    exact = 1. + ufl.SpatialCoordinate(d)[0]
    # Zero flux on the horizontal walls, nonzero Dirichlet data on the ends.
    residual = (ufl.inner(ufl.grad(u), ufl.grad(v)) + (u**3-load*exact**3)*v)*ufl.dx
    bcs = [constraints.fixed(u, on=lambda x, end=end: np.isclose(x[0], end), value=1.+end)
           for end in (0., 1.)]
    opts = solvers.newton(linear_solver=solvers.direct_solver(package=_cudss.PACKAGE),
                          relative_tolerance=1.e-12, absolute_tolerance=1.e-12)
    if mode != "static":
        control = steps.fixed(2) if mode == "two_steps" else steps.automatic(
            initial=.5, minimum=.125, maximum=.5, cutback_factor=.5)
        problem = problems.incremental_nonlinear(
            residual, u, constraints=bcs, factor=load, value_path=constraints.PrescribedValuePath(),
            progress=False, incrementation=control, solver_options=opts)
        if mode == "cutback":
            def check():
                accepted = bool(problem.attempted_increments)
                if accepted:
                    assert drivers[0][0].frees == 1
                return {"accepted": accepted}
            problem.acceptance_check = check
        problem.solve()
        assert len(problem.accepted_increments) >= 2
    else:
        problem = problems.nonlinear(residual, u, constraints=bcs, solver_options=opts)
        problem.solve()
        evidence = problem.last_solve_info.as_dict()
        assert evidence["forms"] == "jit" and evidence["linear_solver"] == _cudss.ALGEBRA
    np.testing.assert_allclose(u.x.array, 1.+space.tabulate_dof_coordinates()[:, 0], rtol=0., atol=1.e-11)
    assert len(drivers[0]) == (2 if mode == "cutback" else 1)
    assert all(d.factor_count > 1 and d.frees == 1 for d in drivers[0])


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
def test_transient_sequence_reuses_analysis_not_values_and_closes_every_run(drivers, tmp_path):
    import ufl
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from agentfem import problems

    d = mesh.create_unit_square(MPI.COMM_SELF, 4, 3)
    space = fem.functionspace(d, ("Lagrange", 1))

    from agentfem.input_effects import TimeInputUpdate

    def build():
        u, v = fem.Function(space), ufl.TestFunction(space)
        old, rate = u.copy(), fem.Constant(d, 0.)
        residual = ((u-old + rate*u - 1.) * v + ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
        return problems.nonlinear_first_order_transient_run(
            residual=residual, jacobian=None, current=u, previous=old, dt=1., steps=7, progress=False,
            update_load=TimeInputUpdate(lambda t: setattr(rate, "value", t), effects="operator",
                                        identity={"rate": "t"}),
            solver_options=solvers.newton(linear_solver=solvers.direct_solver(package=_cudss.PACKAGE)))

    step = build()
    value = 0.
    with _cudss.measure() as stats:
        for end in (3, 7):
            for i in range(step.completed_steps + 1, end + 1):
                value = (value + 1.) / (1. + i)
            step.run(until_step=end)
            np.testing.assert_allclose(step.current.x.array, value, atol=1.e-12, rtol=0.)
            assert stats["frees"] == stats["plans"]
            if end == 3:
                checkpoint = step.save_checkpoint(tmp_path / "saved")
                step = build()
                step.load_checkpoint(checkpoint)
    # At t=2 the old state 1/2 already satisfies the new balance.
    assert stats["factorizations"] == stats["solves"] == 6
    assert stats["plans"] == stats["frees"] == 2
    assert stats["reuses"] == 4


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
def test_transient_failed_correction_preserves_both_fields_and_allows_retry(drivers):
    import ufl
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from agentfem import problems

    d = mesh.create_unit_square(MPI.COMM_SELF, 3, 2)
    space = fem.functionspace(d, ("Lagrange", 1))
    u, v = fem.Function(space), ufl.TestFunction(space)
    old = u.copy()
    # Initial value 0. An implicit step of length 1 solves x + x^3 = 2.
    residual = ((u-old + u**3 - 2.) * v + ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
    lu = solvers.direct_solver(package=_cudss.PACKAGE)
    limited = solvers.newton(linear_solver=lu, maximum_iterations=1, line_search=None,
                             error_if_not_converged=False)
    step = problems.nonlinear_first_order_transient_run(
        residual=residual, jacobian=None, current=u, previous=old, dt=1., steps=1, progress=False,
        solver_options=limited)
    with pytest.raises(RuntimeError, match="AFM-NEWTON-FAILED"):
        step.run()
    assert step.completed_steps == 0 and not step.accepted_times
    for field in (step.previous, step.current):
        np.testing.assert_array_equal(field.x.array, 0.)
    step.problem.solver_options = solvers.newton(linear_solver=lu)
    step.run()
    for field in (step.previous, step.current):
        np.testing.assert_allclose(field.x.array, 1., atol=1.e-10, rtol=0.)
    assert len(drivers[0]) == 2 and all(d.frees == 1 for d in drivers[0])


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT form control")
def test_missing_device_cannot_trigger_load_cutbacks(monkeypatch):
    import ufl
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from agentfem import constraints, problems, steps

    monkeypatch.setitem(sys.modules, "nvmath.sparse.advanced", None)
    d = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    space = fem.functionspace(d, ("Lagrange", 1))
    u, load = fem.Function(space), fem.Constant(d, 0.)
    calls = []
    problem = problems.incremental_nonlinear(
        (u - load)*ufl.TestFunction(space)*ufl.dx, u, factor=load,
        value_path=constraints.PrescribedValuePath(), progress=False,
        update_load=calls.append, incrementation=steps.automatic(initial=.5, minimum=.01, maximum=.5),
        solver_options=solvers.newton(linear_solver=solvers.direct_solver(package=_cudss.PACKAGE)))
    with pytest.raises(_cudss.CudaUnavailable):
        problem.solve()
    assert [value for value in calls if value] == [.5]
    assert float(load.value) == problem.accepted_load_factor == 0.
    np.testing.assert_array_equal(u.x.array, 0.)


def test_no_gpu_package_leaks_into_raw_petsc_ksp(drivers):
    records, _ = drivers
    with pytest.raises(NotImplementedError, match="PETSc KSP"):
        solvers.create_ksp(None, solvers.direct_solver(package=_cudss.PACKAGE))
    lu = solvers.direct_solver(package=_cudss.PACKAGE)
    with pytest.raises(NotImplementedError, match="nvidia_cudss"):
        lu.petsc_options()
    with pytest.raises(NotImplementedError, match="nvidia_cudss"):
        solvers.newton(linear_solver=lu).for_snes()
    with pytest.raises(NotImplementedError, match="nvidia_cudss"):
        solvers.NonlinearSolverOptions(factor_solver_type=_cudss.PACKAGE).petsc_options()
    assert not records


def test_qualification_uses_both_coupled_systems_and_changed_graphs(drivers, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu

    records, _ = drivers
    verify_gpu.check_lu(_cudss.PACKAGE)
    assert len(records) == 4  # block, vector, two different triangular graphs
    records.clear()
    result = verify_gpu.coupled_creep(True)
    assert result["T"].max() > 400.
    assert len({r.a.shape for r in records}) == 2
    assert all(r.frees == 1 for r in records)


@pytest.fixture
def qualification(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu
    return verify_gpu


def test_continuous_material_trajectories_match_segmented_reference(drivers, qualification):
    import verify_gpu_scale as sweep

    for name in sweep.histories.PROJECTS:
        result = sweep.trajectory(name, True)
        assert result["increments"] == 8
        assert {"U", "RF", "S", "energy"} <= result["max_abs"].keys()
    assert all(r.frees == 1 for r in drivers[0])


def test_implicit_qualification_checks_both_time_integrators(drivers, qualification):
    for cuda in (False, True):
        checks = qualification.dynamic_controls(cuda)
        for method in ("newmark", "generalized_alpha"):
            assert checks[method]["peak_residual_N"] < 1.e-10
            assert ("cudss" in checks[method]) == cuda
    assert [record.factor_count for record in drivers[0]] == [1, 1, 1, 1]


def test_tension_patch_distinguishes_changing_and_repeated_operators(drivers, qualification):
    result = qualification.sparse_tension("cuda", repeats=1, n=3)
    assert result["triangles"] == 36 and result["free_dofs"] == 51
    for name, hits in (("changing", 0), ("repeated", 20)):
        group = result[name]
        before, after = (group["counters"][key] for key in ("cuda_symbolic", "cuda"))
        assert before["solves"] == after["solves"] == before["factorizations"] == 24
        assert after["numeric_reuses"] == hits and after["factorizations"] == 24 - hits
        assert max(group["max_errors"].values()) < 1.e-11
    assert all(record.frees == 1 for record in drivers[0])


def test_tension_patch_rejects_a_consistent_but_incorrect_load(qualification, monkeypatch):
    # Both solvers could agree on the wrong traction. The analytical oracle must still fail.
    import verify_gpu_operators as operators
    stiffness, free, load, shape, volume = operators._tension_patch(2)
    load *= 2.
    monkeypatch.setattr(operators, "_tension_patch", lambda n: (stiffness, free, load, shape, volume))
    with pytest.raises(AssertionError):
        qualification.sparse_tension("cpu", repeats=1, n=2)


def test_repeated_tangent_keeps_all_solves_and_reduces_uploaded_matrices(drivers, qualification):
    report = qualification.sparse_corrections("cuda", 1, repeated=True)
    baseline, reused = (report["counters"][key] for key in ("cuda_symbolic", "cuda"))
    assert report["max_abs_error"] <= 1.e-12
    assert baseline["solves"] == reused["solves"] == baseline["factorizations"] == 24
    assert reused["numeric_reuses"] == 20 and reused["factorizations"] == 4
    assert baseline["rhs_bytes"] == reused["rhs_bytes"] > 0
    assert baseline["csr_bytes"] == 6 * reused["csr_bytes"] > 0


def test_fresh_and_reused_sparse_controls_do_identical_numeric_work(drivers, qualification):
    records, _ = drivers
    report = qualification.sparse_corrections("cuda", 1)
    assert report["corrections"] == 24 and report["max_abs_error"] <= 1.e-12
    assert report["timing"]["cuda"]["speedup_vs_fresh"] > 0.
    fresh, reused = (report["counters"][key] for key in ("cuda_fresh", "cuda"))
    assert fresh["plans"] == 24 and not fresh["reuses"]
    assert reused["plans"] == 1 and reused["reuses"] == 23
    for field in ("csr_bytes", "rhs_bytes", "result_bytes", "factorizations", "solves"):
        assert fresh[field] == reused[field] > 0
    assert reused["reused_index_bytes"] > 0 and not fresh["reused_index_bytes"]
    for key in ("prepare_ms", "reset_matrix_ms", "free_ms"):
        assert reused[key] > 0.
    assert len(records) == 50 and all(r.frees == 1 for r in records)


def test_multi_increment_observations_match_independent_checkpoints(drivers, qualification):
    single, reason = qualification.reference.history(qualification.j2.specimen, "extension", fail=True)
    checks = {}
    values, rejected = qualification.cycle(material_cuda=False, solve_cuda=True, tabulated=False,
                                           counters={}, checks=checks)
    assert reason == rejected
    for key, kind in {"U": "U", "RF": "force", "S": "S", "PE": "E", "PEEQ": "E",
                      "energy": "energy"}.items():
        qualification.reference.difference(kind, values[key], single[key])
    records, _ = drivers
    attempts = [sum(checks["iterations"][:5]), checks["rejected_iterations"], sum(checks["iterations"][5:])]
    assert [driver.solves for driver in records] == attempts
    assert sum(r.factor_count for r in records) == sum(attempts) - checks["cudss"]["numeric_reuses"]
    assert all(0 < r.factor_count <= r.solves for r in records)
    assert all(r.frees == 1 for r in records)


def test_automatic_cutback_discards_plan_before_retry(drivers, qualification, monkeypatch):
    from dataclasses import replace
    from agentfem import steps

    records, _ = drivers
    step = qualification.j2.specimen()
    step.solver_options = replace(step.solver_options,
                                  linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
    step.incrementation = steps.automatic(initial=.125, minimum=.0625, maximum=.125,
                                          cutback_factor=.5)
    original = step._solve_increment

    def once(**kwargs):
        if records:
            assert records[0].frees == 1
        outcome = original(**kwargs)
        if not step.attempted_increments:
            return replace(outcome, converged=False, rejection_reason="injected cutback")
        return outcome

    monkeypatch.setattr(step, "_solve_increment", once)
    with _cudss.measure() as stats:
        step.solve(until=.25)
    assert step.accepted_load_factor == .25 and len(step.accepted_increments) > 1
    assert step.attempted_increments[0].rejection_reason == "injected cutback"
    assert stats["plans"] == stats["reduction_builds"] == stats["frees"] == len(records) == 2
    assert stats["factorizations"] == sum(r.iterations for r in step.attempted_increments)


def test_qualification_controls_capture_reuse_and_operand_sizes(drivers, qualification):
    cpu = qualification.check_lu(None)
    assert cpu["systems_checked"] == 6 and cpu["max_abs_residual"] < 1.e-12
    assert "cudss" not in cpu and not drivers[0]
    result = qualification.check_lu(_cudss.PACKAGE)
    stats = result["cudss"]
    assert stats["plans"] == stats["frees"] == 4 and stats["reuses"] == 1
    assert stats["factorizations"] == 5 and stats["solves"] == 13
    assert stats["rhs_bytes"] == stats["result_bytes"] == 15 * 2 * 8
    assert stats["max_backward_error"] < 1.e-12
    assert all(stats[key] >= 0. for key in ("plan_ms", "factor_ms", "solve_ms", "residual_ms"))
    assert all(r.frees == 1 for r in drivers[0])
    linear_cpu = qualification.solid(2, None)
    linear_cuda = qualification.solid(2, _cudss.PACKAGE)
    qualification.check_solid(linear_cuda, linear_cpu)
    assert linear_cuda[-1]["cudss"]["factorizations"] == 1
    for field in ("solver_residual_norm", "relative_force_balance_error", "work"):
        damaged = (*linear_cuda[:-1], linear_cuda[-1] | {field: 1.})
        with pytest.raises(AssertionError):
            qualification.check_solid(damaged, linear_cpu)


def test_matrix_snapshot_recanonicalizes_stale_flags_and_owns_values(drivers):
    records, _ = drivers
    matrix = csr_array([[3., 1.], [1., 2.]])
    # Simulate editing CSR indices after a cached canonical-format query.
    assert matrix.has_canonical_format
    matrix.indices[1] = 0
    ref = np.array([[4., 0.], [1., 2.]])
    b = np.array([1., 5.])
    with _cudss.measure() as stats:
        factor = factorize(matrix, _cudss.PACKAGE)
        assert records[-1].a.nnz == 3
        matrix.data.fill(np.nan)
        matrix.indices.fill(1)
        np.testing.assert_allclose(factor.solve(b), np.linalg.solve(ref, b))
        with _cudss.measure() as nested:
            factor.refactor(csr_array(2. * ref))
            np.testing.assert_allclose(factor.solve(b), np.linalg.solve(2. * ref, b))
        assert nested["reuses"] == nested["factorizations"] == nested["solves"] == 1
        factor.close()
    assert stats["plans"] == stats["solves"] == stats["frees"] == 1
    assert stats["reuses"] == 0 and len(records) == 1


@pytest.mark.parametrize("failure", ["reset", "status", "solve", "wrong", "dtype", "shape"])
def test_fault_invalidates_prepared_plan_and_allows_clean_rebuild(drivers, monkeypatch, failure):
    records, driver = drivers
    a = csr_array(np.eye(2))
    b = np.diag([1.e250, 1.e-250])
    factor = _cudss.CudaFactor(a, rhs_columns=2)
    with pytest.raises(ValueError, match="column count"):
        factor.solve(b[:, 0])
    assert not records[0].frees  # Bad user input never entered the backend.

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted device call")

    with monkeypatch.context() as scoped:
        if failure in ("reset", "solve"):
            scoped.setattr(driver, "reset_operands" if failure == "reset" else "solve", fail)
        elif failure == "status":
            records[0].factorization_info.info = 1
        elif failure == "wrong":
            scoped.setattr(driver, "solve", lambda self: self.b * [1., .99])
        elif failure == "dtype":
            scoped.setattr(driver, "solve", lambda self: np.zeros(self.b.shape, np.float32))
        else:
            scoped.setattr(driver, "solve", lambda self: self.b[:, 0])
        with pytest.raises(RuntimeError):
            factor.solve(b)
    with pytest.raises(RuntimeError, match="closed"):
        factor.solve(b)
    factor.refactor(a)
    np.testing.assert_array_equal(factor.solve(b), b)
    factor.close()
    assert len(records) == 2 and all(r.frees == 1 for r in records)


def test_invalid_plan_layout_and_nonfinite_operator_never_enter_driver(drivers):
    records, _ = drivers
    a = csr_array(np.eye(2))
    for width in (True, np.bool_(True), 0, -1, 1.5, np.inf):
        with pytest.raises(ValueError, match="positive integer"):
            _cudss.CudaFactor(a, rhs_columns=width)
    for matrix in (a * np.nan, a * np.inf, csr_array(np.full((2, 2), 1.e308))):
        with pytest.raises(ValueError):
            _cudss.CudaFactor(matrix)
    assert not records


@pytest.mark.parametrize("table", [False, True])
def test_four_way_j2_qualification_emulated_on_cpu(drivers, monkeypatch, table, qualification):
    """Exercise actual CPU tensor operations and SuperLU. Never emit GPU evidence."""
    torch = pytest.importorskip("torch")

    class TensorCPU:
        cuda = SimpleNamespace(current_device=lambda: 0)

        @staticmethod
        def device(name, index):
            assert name == "cuda" and index == 0
            return torch.device("cpu")

        def __getattr__(self, key):
            return getattr(torch, key)

    from agentfem.constitutive import _j2_batch
    monkeypatch.setattr(_j2_batch, "_cuda", TensorCPU)
    if not table:
        import verify_gpu_scale as sweep

        _, cpu = sweep.cycle(1, "cpu")
        for name in ("solve_only", "combined"):
            row, values = sweep.cycle(1, name)
            sweep.compare_cycle(values, cpu)
            assert row["sparse"]["blocked_reuses"] > 0
    report = qualification.cycle_matrix("cuda", table, 1)
    assert "maximum equivalent plastic" in report["rollback"]
    assert set(report["checks"]) == {"cpu", "material_only", "solve_only", "combined"}
    assert set(report["transfers"]) == {"material_only", "combined"}
    assert "nvidia_verified" not in report
    for name, check in report["checks"].items():
        assert check["tangent_increments"] == list(range(1, 9))
        assert check["directional_increments"] == [1, 3, 4, 6, 7, 8]
        np.testing.assert_allclose(check["right_reaction_N"],
                                   2.e4 * np.array([100., 200., 210., 0., 210., 220., 110., 0.]),
                                   atol=1.e-5, rtol=1.e-8)
        assert len(check["internal_energy_J"]) == 8
        times = report["timing"][name]
        assert 0. < times["solve_first_ms"] <= times["first_ms"]
        assert 0. < times["solve_median_ms"] <= times["median_ms"]
        assert len(times["solve_samples_ms"]) == len(times["samples_ms"]) == 1
        assert check["max_relative_directional_error"] < 1.e-8
        assert check["max_relative_tangent_error"] < 1.e-9
        assert len(check["iterations"]) == 8 and max(check["iterations"]) > 1
        assert check["max_energy_balance_error"] < 1.e-8
        assert check["max_force_imbalance"] < 1.e-5
        if name in ("solve_only", "combined"):
            corrections = sum(check["iterations"]) + check["rejected_iterations"]
            assert check["cudss"]["factorizations"] + check["cudss"]["numeric_reuses"] == corrections
            assert check["cudss"]["plans"] == check["cudss"]["frees"] == 3
            assert check["cudss"]["reuses"] == check["cudss"]["factorizations"] - 3
            assert check["cudss"]["reduction_reuses"] == corrections - 3
            assert check["cudss"]["solves"] > sum(check["iterations"])  # Includes rejection.
        else:
            assert "cudss" not in check
    assert all(r.frees == 1 for r in drivers[0])


def test_stale_numeric_factor_is_detected_even_after_a_success_status(drivers, monkeypatch):
    records, driver = drivers
    matrix = csr_array([[2., 1.], [1., 2.]])
    factor = factorize(matrix, _cudss.PACKAGE)
    monkeypatch.setattr(driver, "factorize", lambda self: self.factorization_info)
    factor.refactor(matrix * 2.)
    with pytest.raises(RuntimeError, match="residual"):
        factor.solve(np.ones(2))
    assert len(records) == records[0].frees == 1


def test_numeric_hit_still_checks_solution_and_disposes_faulty_plan(drivers, monkeypatch):
    records, driver = drivers
    matrix = csr_array([[3., 1.], [0., 2.]])
    free = np.ones(2, dtype=bool)
    plan = _cudss.CudaFactor()
    with _cudss.measure() as stats:
        plan.refactor(matrix, free=free, reuse_numeric=True)
        plan.solve(np.ones(2))
        plan.refactor(matrix.copy(), free=free, reuse_numeric=True)
        monkeypatch.setattr(driver, "solve", lambda self: np.zeros_like(self.b))
        with pytest.raises(RuntimeError, match="residual"):
            plan.solve(-np.ones(2))
        with pytest.raises(RuntimeError, match="closed"):
            plan.solve(np.ones(2))
    assert stats["numeric_reuses"] == stats["factorizations"] == records[0].frees == 1


def test_backward_gate_allows_newton_correction_refinement(drivers, monkeypatch):
    from agentfem.backends._newton import _refined_direction

    records, driver = drivers
    matrix = csr_array(np.diag([1., 1.e-8]))
    rhs = np.ones(2)
    original = driver.solve

    def perturb_once(self):
        x = original(self)
        if self.solves == 1:
            x[0] += .001  # Small backward error, large load-relative error.
        return x

    monkeypatch.setattr(driver, "solve", perturb_once)
    factor = factorize(matrix, _cudss.PACKAGE)
    try:
        direction, reason = _refined_direction(
            factor, matrix, np.ones(2, dtype=bool), rhs, np.zeros_like(rhs))
        assert reason is None and records[0].solves == 2
        np.testing.assert_allclose(matrix @ direction, rhs, atol=1.e-14, rtol=0.)
    finally:
        factor.close()


def test_cycle_rejects_bad_free_residual_and_corrupted_loading_tangent(monkeypatch, qualification):
    saved = {}
    check = qualification._cycle_checks

    def keep(step, values, tangents):
        saved.update(step=step, values=values, tangents=tangents)
        return check(step, values, tangents)

    monkeypatch.setattr(qualification, "_cycle_checks", keep)
    qualification.cycle(material_cuda=False, solve_cuda=False, tabulated=False, counters={}, checks={})
    # Equal opposite free forces pass a resultant-only check.
    nodes = saved["values"]["nodes"]
    free = np.flatnonzero(np.isclose(nodes[:, 0], 1. / 3.))
    reaction = saved["values"]["RF"]
    original = reaction.copy()
    reaction[0, free[:2], 0] += [.001, -.001]
    with pytest.raises(AssertionError):
        check(**saved)
    reaction[:] = original
    # An equal and opposite error on the held face also preserves every
    # free equation and total support force, but corrupts nodal tractions.
    left = np.flatnonzero(np.isclose(nodes[:, 0], 0.))
    reaction[0, left[:2], 0] += [1., -1.]
    qualification.reference.validate(saved["values"])
    with pytest.raises(AssertionError):
        check(**saved)
    reaction[:] = original
    from dataclasses import replace
    step = saved["step"]
    for records, changed in ((step.accepted_increments, dict(converged=False)),
                             (step.accepted_increments, dict(residual_norm=1.)),
                             (step.energy_history, dict(energy_balance_error=1.))):
        good = records[0]
        records[0] = replace(good, **changed)
        with pytest.raises(AssertionError):
            check(**saved)
        records[0] = good
    for frame in (2, 3, 5):
        field = saved["tangents"][frame]
        good = field.copy()
        field[0, 0, 1, 0, 1] *= .9
        with pytest.raises(AssertionError):
            check(**saved)
        field[:] = good


def test_fault_after_yield_restores_fields_and_loading_tangent(drivers, monkeypatch, qualification):
    from dataclasses import replace

    records, driver = drivers

    def specimen():
        s = qualification.j2.specimen()
        s.solver_options = replace(s.solver_options,
                                   linear_solver=solvers.direct_solver(package=_cudss.PACKAGE))
        return s

    def compare(actual, reference):
        fields, ledger = qualification.reference.snapshot(actual)
        assert ledger == reference[1]
        for values, expected in zip(fields, reference[0], strict=True):
            np.testing.assert_array_equal(values, expected)

    step = specimen()
    step.solve(until=.375)
    assert step.accepted_increments[-1].plastic_points > 0
    before = qualification.reference.snapshot(step)
    with monkeypatch.context() as scoped:
        scoped.setattr(driver, "solve", lambda self: np.zeros_like(self.b))
        with pytest.raises(RuntimeError, match="residual"):
            step.solve(until=.5)
    compare(step, before)
    step.solve(until=.5)
    clean = specimen()
    clean.solve(until=.5)
    compare(step, qualification.reference.snapshot(clean))
    assert all(r.frees == 1 for r in records)


def test_qualification_requires_every_newton_correction_on_requested_solver(
        drivers, monkeypatch, qualification):
    from contextlib import contextmanager

    measure = _cudss.measure

    @contextmanager
    def incomplete():
        with measure() as stats:
            yield stats
        # Plausible nonzero counts even if a correction was silently skipped.
        assert stats["reuses"] > 1
        stats["reuses"] -= 1
        stats["factorizations"] -= 1

    monkeypatch.setattr(_cudss, "measure", incomplete)
    with pytest.raises(AssertionError):
        qualification.cycle(material_cuda=False, solve_cuda=True, tabulated=False, counters={}, checks={})


def test_missing_optional_stack_never_qualifies_or_publishes(monkeypatch, tmp_path, qualification):
    output = tmp_path / "gpu.json"
    monkeypatch.setattr(sys, "argv", ["verify_gpu.py", "--device", "cuda", "--output", str(output)])
    monkeypatch.setitem(sys.modules, "torch", None)
    assert qualification.hardware("cpu")["device"] == "cpu"
    with pytest.raises(RuntimeError, match="PyTorch"):
        qualification.main()
    assert not output.exists()

    cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, device_count=lambda: 1)
    torch = SimpleNamespace(__version__="mock", cuda=cuda, get_num_threads=lambda: 1,
                            version=SimpleNamespace(cuda="mock"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    version = qualification.version

    def missing(name):
        if name == "nvmath-python":
            raise qualification.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(qualification, "version", missing)
    with pytest.raises(RuntimeError, match="nvmath-python"):
        qualification.main()
    assert not output.exists()


def test_validated_reset_owns_operand_and_still_refactors_on_changed_values(drivers, monkeypatch):
    a = csr_array([[5., 2., 0.], [3., 4., 2.], [0., 3., 8.]])
    free = np.array([True, True, False])
    b = np.array([2., 3.])[::-1]
    b.flags.writeable = False
    with _cudss.measure() as counters:
        factor = _cudss.CudaFactor()
        factor.refactor(a, free=free)
        solver, = drivers[0]
        monkeypatch.setattr(solver, "reset_operands_unchecked", solver.reset_operands, raising=False)
        monkeypatch.setattr(solver, "reset_operands", lambda **kw: pytest.fail("Duplicate reset"))
        for delta in (0., .1):
            a.data[0] += delta
            factor.refactor(a, free=free, reuse_numeric=True)
            np.testing.assert_allclose(factor.solve(b), np.linalg.solve(a.toarray()[:2, :2], b))
        assert counters["validated_resets"] == 3
        assert counters["numeric_reuses"] == 1 and counters["factorizations"] == 2
        assert counters["plans"] == 1
        with pytest.raises(ValueError, match="finite"):
            factor.solve(np.array([1., np.nan]))
        a.data[0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            factor.refactor(a, free=free)
        assert counters["validated_resets"] == 3 and solver.frees == 1


def _cube(compute="auto", *, n=2, load=1., **options):
    from agentfem import constitutive, fields, mesh, models, studies
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (n,)*3, cell_type="hexahedron")
    model = models.create(study=studies.static_solid(dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_elastic(young=1000., poisson=0., density=1.))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
    model.traction((load, 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=2))
    return model.step(target=u, compute=compute, **options)


def _observable(result):
    return dict(displacement=result.field("Displacement").x.array, energy=result.quantity("strain_energy"),
                reaction=result.quantity("reaction_force_resultant"))


@pytest.fixture
def local_device(monkeypatch, tmp_path, drivers):
    from agentfem import _compute_profile as profile
    info = dict(status="visible", name="test", device=0, total_bytes=4000, free_bytes=3000)
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(profile, "_accelerator", lambda: info.copy())
    monkeypatch.setattr("agentfem._compute_learning._runtime_loaded", lambda resident: True)
    # Controlled clock for policy tests only. The numerical solves still run.
    clock = iter([0., .01, 0., .002, 0., .002, 0., .01] * 2)
    monkeypatch.setattr(profile, "perf_counter", lambda: next(clock))
    return info


def test_local_dispatch_and_invalidation(local_device, monkeypatch):
    from agentfem import _compute_profile as profile, _gpu_probe, platforms, step_providers
    row = platforms.calibrate_compute(_cube, observe=_observable)
    assert row["selected"] == "gpu"
    step = _cube()
    choice = step.execution_context.compute
    assert choice["selected"] == "gpu" and choice["pairs"] == 3
    context = step.execution_context
    assert step_providers.step_capability(context.model, target=context.target)["compute"] == choice
    with _cudss.measure() as stats:
        result = step.solve_result()
    assert stats["solves"] == stats["frees"] == 1
    assert result.metadata["execution_context"]["compute"] == choice
    assert _observable(result)["energy"] == pytest.approx(.0005)
    for job in (_cube("cpu"), _cube(n=3), _cube(load=2.), _cube(solver_options=solvers.direct_solver())):
        assert job.execution_context.compute["selected"] == "cpu"
    local_device["free_bytes"] = 500
    assert _cube().execution_context.compute["reason"] == "less_free_memory"
    local_device["free_bytes"] = 3000
    monkeypatch.setattr(_gpu_probe, "_sparse", lambda: (_ for _ in ()).throw(OSError("missing DLL")))
    assert _cube().execution_context.compute["reason"] == "device_probe_unavailable"
    with pytest.raises(RuntimeError, match="missing DLL"):
        _cube("gpu")
    local_device["name"] = "new-card"
    assert _cube().execution_context.compute["reason"] == "hardware_changed"
    path = profile._root() / (row["workload"] + ".json")
    import json
    path.write_text(json.dumps(dict(row, created=0)))
    assert _cube().execution_context.compute["reason"] == "stale_calibration"
    path.write_text(json.dumps(dict(row, verified=False)))
    assert _cube().execution_context.compute["reason"] == "stale_calibration"
    path.write_text("bad cache")
    assert _cube().execution_context.compute["reason"] == "invalid_calibration"


def test_calibration_does_not_keep_trial_steps_between_solves(local_device):
    import weakref
    from agentfem import platforms

    retained = _cube("cpu")
    trials = []

    def fresh(device):
        assert all(ref() is None for ref in trials)
        step = _cube(device)
        trials.append(weakref.ref(step))
        return step

    platforms.calibrate_compute(fresh, observe=_observable)
    assert len(trials) == 8 and all(ref() is None for ref in trials)
    assert retained.execution_context.model.steps[-1] is retained
    assert _observable(retained.solve_result())["energy"] == pytest.approx(.0005)


def test_mismatched_observations_never_persist(local_device):
    from agentfem import _compute_profile, platforms
    observations = iter([1., 2.])
    with pytest.raises(AssertionError):
        platforms.calibrate_compute(_cube, observe=lambda result: dict(energy=next(observations)))
    assert not _compute_profile._root().exists()


def test_default_never_probes_gpu_without_evidence(monkeypatch, tmp_path):
    from agentfem import _compute_profile, _gpu_probe
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(_gpu_probe, "probe", lambda *a: pytest.fail("Unexpected CUDA probe"))
    monkeypatch.setattr(_compute_profile, "_accelerator", lambda: pytest.fail("Unexpected CUDA init"))
    assert _cube().execution_context.compute["reason"] == "uncalibrated"
    with pytest.raises(ValueError, match="AFM-COMPUTE"):
        _cube("bad")
    with pytest.raises(ValueError, match="explicit_solver"):
        _cube("gpu", solver_options=solvers.direct_solver())
    assert not _compute_profile._root().exists()


@pytest.fixture
def learning(local_device, monkeypatch):
    from agentfem import _compute_learning as auto, step_providers

    monkeypatch.setattr(auto, "available", lambda resident: True)
    # The sparse driver is a CPU test double. Isolate policy from CI timing.
    monkeypatch.setattr(step_providers, "perf_counter", lambda: 0.)
    def timing(milliseconds):
        clock = iter(v for t in milliseconds for v in (0., t / 1000.))
        monkeypatch.setattr(auto, "perf_counter", lambda: next(clock))
    timing([40., 18., 25., 3., 4., 17., 19., 4., 4., 4.])
    return local_device, timing


def test_learning_uses_requested_solves_only_and_preserves_overrides(learning):
    from agentfem import _compute_profile, step_providers
    info, _ = learning
    for i, expected in enumerate(["cpu", "cpu", "gpu", "gpu", "gpu", "cpu", "cpu", "gpu", "gpu"]):
        step = _cube()
        context = step.execution_context
        choice = context.compute
        assert choice["requested"] == "auto" and choice["selected"] == expected
        assert choice["observations"] == i
        assert step_providers.step_capability(context.model, target=context.target)["compute"] == choice
        with _cudss.measure() as stats:
            result = step.solve_result()
        assert stats["solves"] == int(expected == "gpu")
        assert _observable(result)["energy"] == pytest.approx(.0005)
        assert result.metadata["compute_observation"]["status"] == ("confirmed" if i == 8 else "recorded")
        assert "learning" not in result.metadata["execution_context"]["compute"]
    assert choice["reason"] == "verified_local_gain" and choice["pairs"] == 3
    assert choice["cpu_ms"] == 18. and choice["gpu_ms"] == 4.
    assert _cube("cpu").execution_context.compute["selected"] == "cpu"
    assert _cube("gpu").execution_context.compute["selected"] == "gpu"
    assert _cube(load=2.).execution_context.compute["observations"] == 0
    info["free_bytes"] = 800
    assert _cube().execution_context.compute["reason"] == "less_free_memory"
    info["free_bytes"] = 3000
    info["name"] = "new GPU"
    assert _cube().execution_context.compute["reason"] == "hardware_changed"
    path, = (_compute_profile._root() / "observed").glob("*.json")
    import json
    data = json.loads(path.read_text())
    assert len(data["reference"]) == 2 and all(len(token) == 64 for token in data["reference"])
    data["times"][0] = .01
    path.write_text(json.dumps(data))
    assert _cube().execution_context.compute["observations"] == 0


def test_learned_gain_is_monitored_and_memory_checked_during_trials(learning):
    info, timing = learning
    timing([40., 18., 25., 3., 4., 17., 19., 4., 30., 4., 21., 20.])
    for _ in range(4):
        _cube().solve_result()
    info["free_bytes"] = 1
    assert _cube().execution_context.compute["reason"] == "less_free_memory"
    info["free_bytes"] = 3000
    for _ in range(4):
        _cube().solve_result()
    for status in ("slow", "confirmed", "slow", "gain_lost"):
        assert _cube().solve_result().metadata["compute_observation"]["status"] == status
    decision = _cube().execution_context.compute
    assert decision["reason"] == "gain_lost" and decision["selected"] == "cpu"


def test_no_gain_stops_trials_and_duplicate_steps_do_not_count(learning):
    _, timing = learning
    timing([100., 100., 10., 20., 12.])
    first, second = _cube(), _cube()
    first.solve_result()
    assert second.solve_result().metadata["compute_observation"]["status"] == "superseded"
    for _ in range(3):
        _cube().solve_result()
    choice = _cube().execution_context.compute
    assert choice["selected"] == "cpu" and choice["reason"] == "no_stable_gain"
    assert choice["observations"] == 4


def test_failed_trial_never_promotes_and_does_not_retry(learning, monkeypatch):
    from agentfem import _compute_learning
    _cube().solve_result()
    _cube().solve_result()
    step = _cube()
    assert step.execution_context.compute["selected"] == "gpu"
    calls = []
    def fail():
        calls.append(1)
        raise RuntimeError("interrupted")
    monkeypatch.setattr(step.problem, "solve", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        step.solve_result()
    assert calls == [1] and _cube().execution_context.compute["reason"] == "observation_rejected"
    assert not set(_compute_learning._signatures(([1., 2.],))).intersection(
        _compute_learning._signatures(([2., 1.],)))


def test_learning_comparison_and_unwritable_cache(learning, monkeypatch):
    from agentfem import _atomic_text, _compute_learning as auto
    with monkeypatch.context() as patch:
        def deny(*args):
            raise PermissionError("read only")
        patch.setattr(_atomic_text, "atomic_write_text", deny)
        result = _cube().solve_result()
        assert result.status == "completed" and result.metadata["compute_observation"]["status"] == "unavailable"
    _cube().solve_result()
    _cube().solve_result()
    monkeypatch.setattr(auto, "_observables", lambda *args: ([1., 2.],))
    assert _cube().solve_result().metadata["compute_observation"]["status"] == "rejected"
    assert _cube().execution_context.compute["reason"] == "observation_rejected"


def test_auto_opt_out_without_importing_a_device(monkeypatch):
    from agentfem import _compute_learning as auto
    monkeypatch.setenv("AGENTFEM_AUTO_LEARN", "0")
    monkeypatch.setattr(auto, "find_spec", lambda _: pytest.fail("Unexpected CUDA discovery"))
    assert not auto.available(False) and not auto.available(True)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="Residual-checked PETSc start")
def test_short_jobs_wait_for_a_warm_runtime_before_device_discovery(learning, monkeypatch):
    from agentfem import _compute_learning as auto, _compute_profile as profile
    _, timing = learning
    timing([5000., 20., 70.])
    for _ in range(2):
        _cube().solve_result()
    with monkeypatch.context() as m:
        m.setattr(auto, "_runtime_loaded", lambda resident: False)
        m.setattr(profile, "_accelerator", lambda: pytest.fail("cold CUDA startup"))
        for _ in range(2):
            step = _cube()
            assert step.execution_context.compute["reason"] == "cold_start_budget"
            assert "compute_observation" not in step.solve_result().metadata
    assert _cube().execution_context.compute["reason"] == "observing_gpu"
    # A substantial CPU run still opens the device without a manual warm-up.
    timing([5000., 500., 70.])
    monkeypatch.setattr(auto, "_runtime_loaded", lambda resident: False)
    for _ in range(2):
        _cube(n=3).solve_result()
    assert _cube(n=3).execution_context.compute["selected"] == "gpu"


def test_learning_load_family_reuses_schedule_only(learning, monkeypatch):
    from agentfem import _gpu_probe
    from agentfem._compute_learning import _recent

    _, timing = learning
    checks = []
    original = _gpu_probe.probe

    def tracked(name):
        checks.append(name)
        return original(name)

    monkeypatch.setattr(_gpu_probe, "probe", tracked)
    for _ in range(8):
        _cube().solve_result()
    assert checks == ["nvidia_cudss"]
    assert _recent
    # Neither a changed mesh nor a new process can inherit warm-up.
    assert "reused_schedule" not in _cube(n=3).execution_context.compute
    timing([18., 3., 4., 18., 17., 4., 4., 18.])
    for i, expected in enumerate(("cpu", "gpu", "gpu", "cpu", "cpu", "gpu", "gpu")):
        step = _cube(load=2.)
        decision = step.execution_context.compute
        assert decision["observations"] == i and decision["reused_schedule"]
        assert decision["selected"] == expected
        assert _observable(step.solve_result())["energy"] == pytest.approx(.002)
    assert decision["reason"] == "verified_local_gain"
    assert checks == ["nvidia_cudss"]
    # A manual check never relies on process-local auto evidence.
    _cube("gpu")
    assert len(checks) == 2
    monkeypatch.setattr("agentfem._compute_learning._recent", {})
    assert "reused_schedule" not in _cube(load=3.).execution_context.compute


def test_learning_avoids_slow_family_and_ignores_close_races(learning):
    _, timing = learning
    for n, gpu, expected in [(2, 13., "similar_cpu_gain"), (3, 11., "uncalibrated")]:
        timing([60., 10., 100., gpu])
        for _ in range(4):
            _cube(n=n).solve_result()
        step = _cube(n=n, load=2.)
        assert step.execution_context.compute["reason"] == expected
        assert step.execution_context.compute["selected"] == "cpu"


def test_learning_default_pde_preserves_options_and_checks_load(local_device, monkeypatch):
    from pathlib import Path
    from agentfem import _compute_learning as auto
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu_transient as control

    monkeypatch.setattr(auto, "available", lambda resident: True)
    for i, expected in enumerate(("cpu", "cpu", "gpu")):
        problem = control.scalar_source(1.)
        with _cudss.measure() as stats:
            result = problem.solve_result(name="response")
        choice = result.metadata["execution_context"]["compute"]
        assert choice["observations"] == i and choice["selected"] == expected
        assert stats["solves"] == int(expected == "gpu")
        assert result.metadata["compute_observation"]["status"] == "recorded"
        assert problem.solver_options is None and problem.last_solve_info.converged
        np.testing.assert_allclose(problem._solution().x.array, 1.)
    problem = control.scalar_source(2.)
    assert problem.solve_result().metadata["execution_context"]["compute"]["observations"] == 0
    problem.solver_options = solvers.direct_solver()
    assert "compute_observation" not in problem.solve_result().metadata


def test_learning_nonlinear_cycle_covers_history_and_reactions(learning, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_gpu_transient as control
    for device in ("cpu", "cpu", "gpu"):
        step = control.plastic_cycle()
        assert step.execution_context.compute["selected"] == device
        with _cudss.measure() as stats:
            result = step.solve_result()
        assert (stats["solves"] > 0) == (device == "gpu")
        assert result.metadata["compute_observation"]["status"] == "recorded"
        control._checks("newton", step, result)


def test_learning_respects_checked_start(learning):
    for _ in range(2):
        _cube().solve_result()
    assert _cube().execution_context.compute["selected"] == "gpu"
    step = _cube(solver_options=solvers.LinearSolverOptions(
        ksp_type="cg", pc_type="jacobi", rtol=1e-10, atol=1e-12, max_it=1000
    ))
    with _cudss.measure() as stats:
        result = step.solve_result(start=solvers.LinearStart())
    assert result.status == "completed" and stats["solves"] == 0
    assert result.metadata["execution_context"]["compute"]["reason"] == "explicit_solver"
    assert _cube().execution_context.compute["observations"] == 2


def test_device_hint_requires_driver_and_correct_optional_module(tmp_path, monkeypatch):
    from agentfem import _compute_learning as auto
    monkeypatch.setattr(auto, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.delenv("AGENTFEM_AUTO_LEARN", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(auto, "find_spec", lambda name: object() if name == "nvmath" else None)
    assert not auto.available(False)
    (tmp_path / "System32").mkdir()
    (tmp_path / "System32" / "nvcuda.dll").touch()
    assert auto.available(False) and not auto.available(True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert not auto.available(False)


def test_stale_observations_and_failed_probe_cannot_promote(learning, monkeypatch):
    from agentfem import _compute_learning as auto, _gpu_probe
    for _ in range(2):
        _cube().solve_result()
    monkeypatch.setattr(_gpu_probe, "probe", lambda name: {name: {"status": "failed"}})
    with _cudss.measure() as stats:
        result = _cube().solve_result()
    assert stats["solves"] == 0
    assert result.metadata["execution_context"]["compute"]["reason"] == "device_probe_failed"
    assert "compute_observation" not in result.metadata
    now = auto.time()
    monkeypatch.setattr(auto, "time", lambda: now + 31 * 86400)
    assert _cube().execution_context.compute["observations"] == 0


def test_profile_timing_rejects_ties_noise_and_invalid_values():
    from agentfem import _compute_profile as p
    assert p._winner([10, 11, 12], [9, 8, 9]) == "gpu"
    assert p._winner([10, 11, 12], [9, 8, 9.6]) == "cpu"
    assert p._winner([10, 11, 12], [9, 8, 15]) == "cpu"
    for bad in ([], [0]*3, [True]*3, [2, 2, np.nan], [2, 2, np.inf], [1.]*4):
        with pytest.raises(ValueError):
            p._winner([1., 2., 3.], bad)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="JIT reference")
def test_profile_newton_and_capability_preserve_physics(local_device):
    from test_p1_platform import _j2_nonuniform_bending_patch
    from agentfem import steps

    def run(device):
        original, u = _j2_nonuniform_bending_patch()
        model = original.execution_context.model
        step = model.step(target=u, incrementation=steps.fixed(8),
                          progress=False, compute=device)
        with _cudss.measure() as stats:
            result = step.solve_result()
        assert step.execution_context.compute["selected"] == device
        assert bool(stats["solves"]) == (device == "gpu")
        assert stats["plans"] == stats["frees"]
        return (step.state.stress.values.copy(), result.histories["generalized_reaction"].values,
                result.histories["internal_energy"].values)

    for cpu, gpu in zip(run("cpu"), run("gpu"), strict=True):
        np.testing.assert_allclose(cpu, gpu, rtol=1.e-9, atol=1.e-8)


def test_profile_rejects_changed_mesh_before_comparison(local_device):
    from agentfem import _compute_profile, platforms
    with pytest.raises(ValueError, match="workload changed"):
        platforms.calibrate_compute(lambda d: _cube(d, n=2 if d == "cpu" else 3), observe=_observable)
    assert not _compute_profile._root().exists()


def test_profile_rejects_incomplete_solve(local_device, monkeypatch):
    from agentfem import _compute_profile, platforms
    klass = type(_cube("cpu"))
    solve = klass.solve_result

    def interrupted(step):
        result = solve(step)
        result.status = "interrupted"
        return result

    monkeypatch.setattr(klass, "solve_result", interrupted)
    with pytest.raises(ValueError, match="completed"):
        platforms.calibrate_compute(_cube, observe=_observable)
    assert not _compute_profile._root().exists()


def test_compute_uses_distributed_path_on_multiple_ranks(tmp_path, monkeypatch):
    from mpi4py import MPI
    from agentfem import _compute_profile, _gpu_probe
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("requires multiple ranks")
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    _compute_profile._root().mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(_gpu_probe, "probe", lambda *a: pytest.fail("Unexpected CUDA probe"))
    step = _cube()
    assert step.execution_context.compute["reason"] == "multiple_ranks"
    assert step.solve_result().quantity("strain_energy") == pytest.approx(.0005)
    with pytest.raises(ValueError, match="multiple_ranks"):
        _cube("gpu")
