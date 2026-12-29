# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Material points against the scalar law, including reversal and rejected trials."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from mpi4py import MPI

from agentfem import constitutive, mesh
from agentfem.constitutive import _j2_batch as batch
from agentfem.constitutive.quadrature import QuadratureMaterialMap

J2 = constitutive.J2LinearIsotropicHardening


def _compare(law, strains, pe, peeq, values):
    for i, e in enumerate(strains):
        ref = law.update(e, constitutive.J2PlasticState(pe[i], peeq[i]))
        for actual, expected in zip(values, (ref.stress, ref.algorithmic_tangent,
                    ref.state.plastic_strain, ref.state.equivalent_plastic_strain,
                    ref.plastic_multiplier_increment), strict=True):
            np.testing.assert_allclose(actual[i], expected, rtol=2.e-12,
                                       atol=1.e-9 if actual.ndim == 5 else 1.e-12)


@pytest.mark.parametrize("h", [0., 1837.])
def test_j2_multiaxial_path_and_tensor_shear(h):
    law = J2(205000., .29, 199., h)
    raw = np.random.default_rng(16).normal(size=(43, 3, 3))
    strain = .002 * (raw + raw.transpose(0, 2, 1))
    strain[0] = .002 * np.eye(3)
    strain[1] = 0.
    strain[2] = np.diag([law.yield_stress / (2 * law.shear_modulus), 0., 0.])
    pe, p = np.zeros_like(strain), np.zeros(len(strain))
    for factor in (1., 0., -.7, .2):
        e = strain * factor
        out = batch.integrate(law, e, pe, p, device="cpu")
        _compare(law, e, pe, p, out)
        pe, p = out[2:4]
    d = np.zeros_like(e)
    d[:, 1, 0] = d[:, 0, 1] = .5
    # Avoid differentiating the nonsmooth unloading boundary.
    active = 1.5 * strain[3:]
    pe, p = pe[3:], p[3:]
    d = d[3:]
    plus, minus = (batch.integrate(law, active + eps * d, pe, p, device="cpu")[0]
                   for eps in (1.e-8, -1.e-8))
    tangent = batch.integrate(law, active, pe, p, device="cpu")[1]
    np.testing.assert_allclose((plus - minus) / 2.e-8, np.einsum("nijkl,nkl->nij", tangent, d),
                               rtol=2.e-6, atol=2.e-5)


def test_shared_tensor_expression_on_torch_cpu():
    torch = pytest.importorskip("torch")
    law = J2(2.e5, .3, 200., 1000.)
    x = np.random.default_rng(31).normal(size=(211, 3, 3))
    inputs = (.003 * (x + x.swapaxes(1, 2)), np.zeros_like(x), np.zeros(len(x)))
    output = batch._radial_return(torch, tuple(map(torch.from_numpy, batch._basis())),
                                  law, *map(torch.from_numpy, inputs))
    _compare(law, *inputs, tuple(v.numpy() for v in output))


def test_regions_owned_and_ghost_order_rollback_and_collective_rejection(monkeypatch):
    comm = MPI.COMM_WORLD
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (4, 2, 2), cell_type="hexahedron", comm=comm)
    state = constitutive.J2QuadratureState.create(domain)
    ids = domain.topology.original_cell_index
    material = QuadratureMaterialMap(domain, {0: J2(2.e5, .3, 200.), 1: J2(2.e5, .3, 1.e4)}, ids % 2)
    strains = np.zeros_like(state.stress.values)
    strains[:, 0, 0] = .006
    stats = state.update(strains, material)
    assert stats["plastic_points"] * 2 == stats["points"]
    state.rollback()
    assert not state.trial_equivalent_plastic_strain.values.any()
    state.update(strains, material)
    state.commit()
    p = state.equivalent_plastic_strain.values.copy()
    mask = np.repeat(ids % 2 == 0, len(state.stress.points))
    np.testing.assert_array_equal(p.reshape(-1) > 0, mask)
    old = state.stress.values.copy()
    if not comm.rank:
        strains[0] = np.nan
    with pytest.raises(RuntimeError, match="Rank 0"):
        state.update(strains * 2, material)
    np.testing.assert_array_equal(state.stress.values, old)
    np.testing.assert_array_equal(state.equivalent_plastic_strain.values, p)
    with pytest.raises(RuntimeError, match="Rank 0.*layouts"):
        state.update(strains[1:] if comm.rank == 0 else strains, material)
    monkeypatch.setenv("AGENTFEM_J2_DEVICE", "mps")
    with pytest.raises(RuntimeError, match="cpu or cuda"):
        state.update(np.zeros_like(strains), material)
    np.testing.assert_array_equal(state.equivalent_plastic_strain.values, p)


def test_device_request_does_not_downgrade(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    law = J2(2.e5, .3, 200.)
    a = np.zeros((2, 3, 3))
    with pytest.raises(RuntimeError, match="PyTorch"):
        batch.integrate(law, a, a, np.zeros(2), device="cuda")
    with pytest.raises(ValueError, match="float64"):
        batch.integrate(law, a.astype("f"), a, np.zeros(2), device="cpu")


@pytest.mark.parametrize("tail", ["constant", "linear"])
def test_tabulated_knots_crossings_plateau_and_reversal(tail):
    curve = constitutive.TabulatedIsotropicHardening(
        (0., .002, .005, .01), (200., 240., 240., 285.), extrapolation=tail)
    law = constitutive.J2TabulatedIsotropicHardening(210000., .3, curve)
    radii = np.array([0., .001, .002, .003, .005, .007, .01, .013])
    q = np.array([curve.value(p) for p in radii]) + 3 * law.shear_modulus * radii
    strain = np.diag([1., -.5, -.5]) * (q / (3 * law.shear_modulus))[:, None, None]
    pe, p = np.zeros_like(strain), np.zeros(len(strain))
    for factor in (1., .6, -1.5, 0., 4.):
        current = factor * strain
        result = batch.integrate(law, current, pe, p, device="cpu")
        _compare(law, current, pe, p, result)
        pe, p = result[2:4]
        np.testing.assert_allclose(law._hardening_storage(p),
                                   [curve.hardening_storage(v) for v in p], rtol=2.e-14)


def test_table_expression_torch_and_cpu_compact_tensor_match_scalar():
    torch = pytest.importorskip("torch")
    curve = constitutive.TabulatedIsotropicHardening(
        (0., .0001, .001, .002), (200., 202., 208., 220.), extrapolation="linear")
    law = constitutive.J2TabulatedIsotropicHardening(210000., .3, curve)
    x = np.random.default_rng(216).normal(size=(2077, 3, 3))
    strain = .003 * (x + x.swapaxes(1, 2))
    pe, p = batch.integrate(law, -.4 * strain, np.zeros_like(x), np.zeros(len(x)), device="cpu")[2:4]
    inputs = strain, pe, p
    result = batch.integrate(law, *inputs, device="cpu")
    tensors = tuple(map(torch.from_numpy, inputs))
    basis = tuple(map(torch.from_numpy, batch._basis(compact=True)))
    table = tuple(map(torch.from_numpy, batch._table(law)))
    out = batch._radial_return(torch, basis, law, *tensors, table=table)
    assert out[1].shape == (len(x), 6, 6)
    for actual, expected in zip(out, result, strict=True):
        value = actual.numpy()
        if expected.ndim == 5:
            value = value.reshape(-1, 36)[:, batch._EXPAND].reshape(expected.shape)
        np.testing.assert_allclose(value, expected, atol=1.e-9 if expected.ndim == 5 else 1.e-12,
                                   rtol=2.e-12)
    rows = [0, 12, 53, 2047, 2048, -1]
    _compare(law, *(v[rows] for v in inputs), tuple(y[rows] for y in result))


def test_region_dispatch_preserves_custom_table_and_law():
    from agentfem.constitutive.quadrature import _j2_trial

    class CustomTable(constitutive.TabulatedIsotropicHardening):
        def value(self, equivalent_plastic_strain):
            return super().value(equivalent_plastic_strain) + 1.e4

    class CustomLaw(J2):
        def current_yield_stress(self, equivalent_plastic_strain):
            return 1.e4

    table = CustomTable((0., .01), (200., 245.))
    for law in (constitutive.J2TabulatedIsotropicHardening(210000., .3, table), CustomLaw(2.e5, .3, 200.)):
        e = np.diag([.004, 0., 0.])[None]
        inputs = e, np.zeros_like(e), np.zeros(1)
        result = _j2_trial(law, 1, *inputs, "cpu")
        _compare(law, *inputs, result)
        assert not result[-1].any()
        with pytest.raises(ValueError, match="CUDA J2"):
            _j2_trial(law, 1, *inputs, "cuda")


@pytest.mark.parametrize("regional", [True, False])
def test_chaboche_device_refusal_is_collective(monkeypatch, regional):
    comm = MPI.COMM_WORLD
    domain = mesh.cuboid((0.,) * 3, (1.,) * 3, (2, 2, 2), cell_type="hexahedron", comm=comm)
    law = constitutive.chaboche(young=2.e5, poisson=.3, yield_stress=200.,
                                backstresses=((22.e3, 34.),), isotropic_saturation=2000.,
                                isotropic_rate=.25)
    if regional:
        ids = domain.topology.original_cell_index
        law = QuadratureMaterialMap(domain, {0: law, 1: law}, ids % 2)
    state = constitutive.ChabocheQuadratureState.create(domain, backstress_count=1)
    e = np.zeros_like(state.stress.values)
    e[:, 0, 0] = .004
    monkeypatch.setenv("AGENTFEM_J2_DEVICE", "cuda" if comm.rank == 0 else "cpu")
    with pytest.raises(RuntimeError, match="Rank 0:.*AGENTFEM_J2_DEVICE=cpu"):
        state.update(e, law)
    assert not state.stress.values.any() and not state.trial_equivalent_plastic_strain.values.any()
    monkeypatch.setenv("AGENTFEM_J2_DEVICE", "cpu")
    assert state.update(e, law)["plastic_points"] > 0


def test_tabulated_region_history_and_rejection(monkeypatch):
    comm = MPI.COMM_WORLD
    domain = mesh.cuboid((0.,) * 3, (1.,) * 3, (2, 2, 2), cell_type="hexahedron", comm=comm)
    state = constitutive.J2QuadratureState.create(domain)
    curve = constitutive.TabulatedIsotropicHardening((0., .001, .002), (200., 230., 260.))
    laws = {0: J2(2.e5, .3, 200., 100.), 1: constitutive.J2TabulatedIsotropicHardening(2.e5, .3, curve)}
    ids = domain.topology.original_cell_index % 2
    regions = QuadratureMaterialMap(domain, laws, ids)
    e = np.zeros_like(state.stress.values)
    e[:, 0, 0] = .01
    state.update(e, regions)
    state.commit()
    initial = state.equivalent_plastic_strain.values.copy()
    ref = [laws[i].update(e[0]).state.equivalent_plastic_strain for i in ids]
    np.testing.assert_allclose(initial.ravel(), np.repeat(ref, len(state.stress.points)), atol=1.e-15)
    state.update(-e, regions)
    state.rollback()
    np.testing.assert_array_equal(state.trial_equivalent_plastic_strain.values, initial)
    if comm.size > 1:
        monkeypatch.setenv("AGENTFEM_J2_DEVICE", "cuda" if comm.rank == 0 else "cpu")
        with pytest.raises(RuntimeError, match="Rank 0:.*one rank"):
            state.update(-e, regions)
        np.testing.assert_array_equal(state.equivalent_plastic_strain.values, initial)


def test_explicit_stress_only_return_matches_full_history():
    law = J2(2.e5, .3, 200., 1000.)
    x = np.random.default_rng(17).normal(size=(137, 3, 3))
    strain = .003 * (x + x.swapaxes(1, 2))
    pe, p = np.zeros_like(strain), np.zeros(len(x))
    for factor in (1., 0., -.6):
        inputs = (np, batch._basis(), law, factor * strain, pe, p)
        full = batch._radial_return(*inputs)
        explicit = batch._radial_return(*inputs, stress_only=True)
        assert explicit[1] is None
        for i in (0, 2, 3, 4):
            np.testing.assert_array_equal(explicit[i], full[i])
        pe, p = explicit[2:4]
    with pytest.raises(ValueError, match="tangent"):
        batch._radial_return(*inputs, stress_only=True, factored=True)
