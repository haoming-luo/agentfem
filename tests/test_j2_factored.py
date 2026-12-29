# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Consistency, lazy recovery, rejected attempts and bounded tensor storage."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from mpi4py import MPI
from agentfem import constitutive as c, mesh
from agentfem.constitutive import _j2_batch as batch
from agentfem.constitutive._device_batch import DeviceBatch
from agentfem.constitutive.quadrature import _j2_solver_state


def laws():
    yield c.J2LinearIsotropicHardening(2.e5, .29, 200., 0.)
    yield c.J2LinearIsotropicHardening(2.e5, .3, 200., 1200.)
    for mode in ("linear", "constant"):
        table = c.TabulatedIsotropicHardening(
            (0., .002, .005, .01), (200., 240., 240., 285.), extrapolation=mode)
        yield c.J2TabulatedIsotropicHardening(2.e5, .3, table)


def strains(n):
    x = np.random.default_rng(1053).normal(size=(n, 3, 3))
    x = .004 * (x + x.swapaxes(1, 2))
    x[0], x[1] = 0., .002 * np.eye(3)
    return x


@pytest.mark.parametrize("law", tuple(laws()))
def test_factored_action_scalar_oracle_reversals_and_directional_derivative(law):
    x = strains(2051)
    pe, p = np.zeros_like(x), np.zeros(len(x))
    for e in (x, -.6 * x, .3 * x):
        stress, z, trial, accum, dp = batch.integrate(law, e, pe, p, device="cpu", factored=True)
        assert z.shape == (len(x), 8)
        tensor = batch.expand_tangent(z, law.bulk_modulus)
        for i in (0, 1, 7, 128, 2047, 2048, -1):
            old = c.J2PlasticState(pe[i], p[i])
            ref = law.update(e[i], old)
            np.testing.assert_allclose(tensor[i], ref.algorithmic_tangent, rtol=2.e-12, atol=1.e-9)
            np.testing.assert_allclose(stress[i], ref.stress, rtol=2.e-12, atol=1.e-12)
            np.testing.assert_allclose(trial[i], ref.state.plastic_strain, atol=1.e-14)
            np.testing.assert_allclose(accum[i], ref.state.equivalent_plastic_strain, atol=1.e-14)
            np.testing.assert_allclose(dp[i], ref.plastic_multiplier_increment, atol=1.e-14)
            direction = np.array([[.2, .6, .4], [.6, -.1, -.3], [.4, -.3, .5]])
            plus, minus = (law.update(e[i] + h * direction, old).stress for h in (1.e-8, -1.e-8))
            np.testing.assert_allclose((plus - minus) / 2.e-8,
                                       np.einsum("ijkl,kl->ij", tensor[i], direction),
                                       rtol=2.e-7, atol=5.e-5)
        pe, p = trial, accum


def test_tangent_read_is_local_live_and_survives_response_restore():
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (4, 2, 2), cell_type="hexahedron", comm=MPI.COMM_WORLD)
    law = next(laws())
    state = _j2_solver_state(domain, law, degree=2)
    dense = c.J2QuadratureState.create(domain)
    tangent = state.tangent
    assert isinstance(tangent, c.QuadratureField)
    initial = state._response_snapshot()
    if domain.comm.size == 1:
        assert initial[1].shape[1:] == (8,) and initial[2] == 0.
    else:
        assert initial[1].shape[1:] == (3, 3, 3, 3) and initial[2] is None
    strain = strains(len(state.stress.values))
    for trial in (state, dense):
        trial.update(strain, law)
    old = state._response_snapshot()
    expected = dense.tangent.values
    np.testing.assert_allclose(tangent.values, expected, atol=1.e-9)
    if domain.comm.size == 1:
        assert tangent._function is None
    if domain.comm.rank == 0:
        live = tangent.function
        np.testing.assert_allclose(live.x.array, dense.tangent.function.x.array, atol=1.e-9)
    # Read only on rank 0. A refresh must never add a rank-local ghost exchange.
    state.update(strain * .01, c.J2LinearIsotropicHardening(1.e5, .2, 300.))
    state._set_response(*initial)
    assert not tangent.values.any()
    if domain.comm.rank == 0:
        assert not live.x.array.any()
    state._set_response(*old)
    np.testing.assert_allclose(tangent.values, expected, atol=1.e-9)
    if domain.comm.rank == 0:
        np.testing.assert_allclose(live.x.array, dense.tangent.function.x.array, atol=1.e-9)
    assert not hasattr(c.j2_quadrature_state(domain, law).tangent, "factors")


@pytest.mark.parametrize("resident", [True, False])
def test_tensor_reuse_inplace_history_edits_reverts_and_partial_tiles(resident):
    # Exercise the exact tensor code on a CPU-only test host, never report it as CUDA.
    torch = pytest.importorskip("torch")
    work = DeviceBatch(tile=8, history_bytes=8192 if resident else 0)
    x = strains(19)
    pe, p = np.zeros_like(x), np.zeros(len(x))
    law = list(laws())[-1]

    def evaluate():
        host = batch._factored_batch(work, torch, torch.device("cpu"), law, x, pe, p)
        cpu = batch.integrate(law, x, pe, p, device="cpu", factored=True)
        for actual, ref in zip(host, cpu, strict=True):
            np.testing.assert_allclose(actual, ref, rtol=1.e-11, atol=1.e-11)
        return host

    out = evaluate()
    saved = [field.copy() for field in out]
    pointers = [t.data_ptr() for t in (work.x, *work.history, work.result, *work.constants)]
    x *= -.5
    evaluate()
    assert work.stats["history_hits"] == int(resident)
    assert work.stats["input_bytes"] == x.nbytes * 2 + (pe.nbytes + p.nbytes) * (1 if resident else 2)
    pe[:], p[:] = out[2], out[3]
    evaluate()
    p[3] += .0002
    evaluate()
    pe[:] = p[:] = 0.
    evaluate()
    assert work.stats["downloads"] == 15 and work.stats["allocations"] == 1
    assert work.stats["history_uploads"] == (4 if resident else 15)
    assert pointers == [t.data_ptr() for t in (work.x, *work.history, work.result, *work.constants)]
    for actual, ref in zip(out, saved, strict=True):
        np.testing.assert_array_equal(actual, ref)
    law = next(laws())
    evaluate()
    assert work.stats["allocations"] == 2 and len(work.constants) == 4
    x, pe, p = x[:1], pe[:1], p[:1]
    evaluate()
    assert work.stats["allocations"] == 3


def test_factored_input_cannot_drop_an_asymmetric_component():
    x = strains(2)
    x[1, 0, 1] += 1.e-14
    args = (next(laws()), x, np.zeros_like(x), np.zeros(len(x)))
    with pytest.raises(ValueError, match="symmetric"):
        batch.integrate(*args, device="cpu", factored=True)
    # At this modulus even 1e-14 produces an inadmissible stress asymmetry.
    with pytest.raises(ValueError, match="lost tensor symmetry"):
        batch.integrate(*args, device="cpu")
    x[1, 0, 1] = 1.e-18
    assert batch.integrate(*args, device="cpu")[1].shape == (2, 3, 3, 3, 3)


def test_failed_transfer_cannot_reuse_partial_history(monkeypatch):
    torch = pytest.importorskip("torch")
    work = DeviceBatch(tile=8)
    x, law = strains(11), next(laws())
    pe, p = np.zeros_like(x), np.zeros(len(x))

    def evaluate():
        return batch._factored_batch(work, torch, torch.device("cpu"), law, x, pe, p)

    old = evaluate()
    pe[:] = old[2]
    with monkeypatch.context() as scoped:
        def partial(torch, dest, source):
            dest[0].copy_(torch.from_numpy(source[0]))
            raise RuntimeError("interrupted upload")
        scoped.setattr(work, "_upload", partial)
        with pytest.raises(RuntimeError, match="interrupted"):
            evaluate()
    pe[:] = 0.
    for actual, ref in zip(evaluate(), old, strict=True):
        np.testing.assert_array_equal(actual, ref)
    assert work.stats["history_hits"] == 0


def test_missing_optimization_uses_legacy_dense_form_without_masking_inventory_errors(monkeypatch):
    import dolfinx
    from dolfinx import fem
    import ufl
    from agentfem.backends import _compiled_forms
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (2, 1, 1), cell_type="hexahedron", comm=MPI.COMM_SELF)
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    test, trial = (ufl.sym(ufl.grad(f(space))) for f in (ufl.TestFunction, ufl.TrialFunction))
    state = _j2_solver_state(domain, next(laws()), degree=2)
    monkeypatch.setattr(dolfinx, "has_petsc", False)

    def damaged(_):
        raise RuntimeError("ABI mismatch")
    monkeypatch.setattr(_compiled_forms, "_manifest", damaged)
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        state._equilibrium(test, trial, 1.)
    assert state.summary()["tangent_storage"] == "isotropic_radial_return_8"
    monkeypatch.setattr(_compiled_forms, "_manifest", lambda root: ({}, {}))
    _, jacobian = state._equilibrium(test, trial, 1.)
    assert state.summary()["tangent_storage"] == "full"
    assert jacobian.coefficients() == (state.tangent.function,)


def test_direction_at_exact_table_knot_uses_right_derivative():
    law = list(laws())[-1]
    for p in (.002, .005, .01):
        q = law.current_yield_stress(p) + 3 * law.shear_modulus * p
        e = np.diag([q / (2 * law.shear_modulus), 0., 0.])[None]
        _, z, _, actual, _ = batch.integrate(
            law, e, np.zeros_like(e), np.zeros(1), device="cpu", factored=True)
        np.testing.assert_allclose(actual, p, rtol=1.e-14)
        ref = law.update(e[0])
        np.testing.assert_allclose(batch.expand_tangent(z, law.bulk_modulus)[0],
                                   ref.algorithmic_tangent, rtol=2.e-12, atol=1.e-9)


@pytest.mark.parametrize("permuted", [False, True])
def test_newton_history_borrow_is_local_and_never_mutates_accepted_state(permuted, monkeypatch):
    from agentfem.constitutive import quadrature as quad

    domain = mesh.cuboid((0.,)*3, (1.,)*3, (3, 1, 2), cell_type="hexahedron", comm=MPI.COMM_SELF)
    law = list(laws())[-1]
    state = _j2_solver_state(domain, law, degree=2)
    fields = (state.plastic_strain, state.equivalent_plastic_strain)
    if permuted:
        for field in fields:
            indices = field._array_indices().reshape(field.point_count, -1)
            field._array_indices_cache = indices[::-1].copy().reshape(-1)
            field._identity_layout_cache = False
    x = strains(state.stress.point_count)
    state.update(-.8*x, law)
    state.commit()
    snapshot = state.transaction.snapshot()
    original = quad._j2_trial
    borrowed = []

    def observe(material, points, strain, pe, p, *args, **kwargs):
        borrowed.append(tuple(np.shares_memory(a, f.function.x.array)
                              for a, f in zip((pe, p), fields, strict=True)))
        return original(material, points, strain, pe, p, *args, **kwargs)

    monkeypatch.setattr(quad, "_j2_trial", observe)
    state.update(x, law)
    expected = state.trial_plastic_strain.values
    state.rollback()
    invalid = x.copy()
    invalid[-1, 2, 1] = np.nan
    with pytest.raises(RuntimeError, match="finite"):
        state.update(invalid, law)
    state.update(x, law)
    np.testing.assert_array_equal(state.trial_plastic_strain.values, expected)
    for key, values in snapshot.items():
        np.testing.assert_array_equal(state.transaction.committed[key].values, values)
    assert borrowed == [(not permuted, not permuted)] * 3
    if not permuted:
        assert all(f._array_indices_cache is None for f in (*fields, state.tangent.factors))


@pytest.mark.parametrize("law", tuple(laws()))
def test_only_exact_validated_trial_can_become_history(law, monkeypatch):
    torch = pytest.importorskip("torch")
    work = DeviceBatch()
    x = strains(37)
    zero = (np.zeros_like(x), np.zeros(len(x)))

    def trial(e, history):
        fields = batch._factored_batch(work, torch, torch.device("cpu"), law, e, *history)
        for actual, expected in zip(fields, batch.integrate(law, e, *history, device="cpu",
                                                          factored=True), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=2.e-11, atol=2.e-11)
        return fields[2:4]

    updated = trial(x, zero)
    accepted = tuple(h.copy() for h in updated)
    updated[1][2] += .001  # user edits must not alter the snapshot
    second = trial(-x, accepted)
    assert work.stats["history_promotions"] == 1
    assert work.stats["promoted_bytes"] == sum(h.nbytes for h in accepted)
    assert work.stats["input_bytes"] == 2*x.nbytes + sum(h.nbytes for h in zero)
    second[0][0, 1, 1] = -0.
    trial(x, second)
    trial(x, zero)  # rolled back, no accidental acceptance
    assert work.stats["history_promotions"] == 1
    with monkeypatch.context() as patch:
        def invalid(packet):
            raise FloatingPointError("invalid trial")
        patch.setattr(batch, "_check_packet", invalid)
        with pytest.raises(FloatingPointError, match="invalid trial"):
            trial(x, zero)
    trial(x, accepted)
    assert work.stats["history_promotions"] == 1
    work.history_bytes = sum(h.nbytes for h in zero) + x.nbytes
    trial(-x, trial(x, zero))
    assert work._trial is None and work.stats["history_promotions"] == 1
