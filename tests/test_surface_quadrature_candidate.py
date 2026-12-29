"""Private section state uses existing distributed quadrature and restart."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem.constitutive._surface_quadrature import SurfaceSectionQuadrature
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from test_linear_shell_foundation import roof


def test_refined_layers_share_layout_not_material_history():
    _, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    law = FiniteStrainJ2Logarithmic(young=1000., poisson=.3,
                                   yield_stress=15., hardening_modulus=200.)
    # A live assembly and its fresh restart target can coexist.
    runs = [SurfaceSectionQuadrature(W.mesh, law, thickness=.1, layers=31) for _ in range(2)]
    for run in runs:
        for name, source in run.layers[0].committed.items():
            last = run.layers[-1].committed[name]
            assert last.function.function_space is source.function.function_space
            assert not np.shares_memory(source.function.x.array, last.function.x.array)
            assert not np.shares_memory(last.function.x.array, run.layers[-1].trial[name].function.x.array)
            np.testing.assert_array_equal(source.values, last.values)


@pytest.mark.parametrize("law", ["J2", "Barlat89"])
def test_section_collective_failure_and_checkpoint(tmp_path, law):
    comm = MPI.COMM_WORLD
    _, W, _, _ = roof(2, flat=True, comm=comm)
    material = FiniteStrainJ2Logarithmic(young=210000., poisson=.3,
                                      yield_stress=250., hardening_modulus=1000.)
    if law == "Barlat89":
        from agentfem import constitutive, materials

        sheet = constitutive.BarlatLianPlasticity(
            young=210000., poisson=.3, r0=1.79, r45=1.51, r90=2.27,
            exponent=6, plastic_strain=(0., .1), yield_stress=(250., 350.))
        material = materials.oriented(sheet, materials.MaterialFrame.from_angle(20.))
    state = SurfaceSectionQuadrature(W.mesh, material, thickness=.2, layers=3)
    count = state.reference_field.point_count
    F = np.broadcast_to(np.diag([1.02, 1.005, 1.]), (count, 3, 3, 3)).copy()
    state.update(F, time=.1, dt=.1)
    state.commit()
    accepted = state.snapshot()
    next_F = F.copy(); next_F[:, :, 0, 0] += .002
    state.update(next_F, time=.2, dt=.1)
    change = np.linalg.norm(state.transaction.trial["resultants"].values-accepted["resultants"])
    assert comm.allreduce(change, op=MPI.SUM) > 0
    invalid = next_F.copy()
    owner = min(rank for rank, number in enumerate(comm.allgather(count)) if number)
    if comm.rank == owner:
        invalid[:] = np.nan
    with pytest.raises(RuntimeError, match="rejected collectively"):
        state.update(invalid, time=.2, dt=.1)
    for name, value in accepted.items():
        np.testing.assert_array_equal(state.transaction.committed[name].values, value)
        np.testing.assert_array_equal(state.transaction.trial[name].values, value)
    path = comm.bcast(str(tmp_path/"section.npz") if comm.rank == 0 else None, root=0)
    state.save(path)
    restored = SurfaceSectionQuadrature(W.mesh, material, thickness=.2, layers=3)
    restored.load(path)
    for name, value in accepted.items():
        np.testing.assert_array_equal(restored.snapshot()[name], value)
    state.update(next_F, time=.2, dt=.1)
    restored.update(next_F, time=.2, dt=.1)
    for name in state.transaction.trial:
        np.testing.assert_array_equal(state.transaction.trial[name].values,
                                      restored.transaction.trial[name].values)
    changed = SurfaceSectionQuadrature(W.mesh, material, thickness=.21, layers=3)
    with pytest.raises(ValueError, match="differs"):
        changed.load(path)


def test_collective_return_error_keeps_point_and_fatal_rank_wins(monkeypatch):
    from agentfem import constitutive
    from agentfem._trial_failures import MaterialReturnError
    from agentfem.constitutive._surface_quadrature import SectionReturnFailure, SectionTrialRejected

    comm = MPI.COMM_WORLD
    _, W, _, _ = roof(2, flat=True, comm=comm)
    material = constitutive.Hill48Plasticity(young=1000., poisson=.3, ratios=(1.,)*6,
                                            plastic_strain=(0., 1.), yield_stress=(20., 220.))
    state = SurfaceSectionQuadrature(W.mesh, material, thickness=.1, layers=3)
    n = state.reference_field.point_count
    ranks = [i for i, count in enumerate(comm.allgather(n)) if count]
    F = np.broadcast_to(np.eye(3), (n, 3, 3, 3)).copy()
    previous = state.snapshot()
    evaluate = material.update_array_batch
    def reject(request):
        if comm.rank == ranks[-1]:
            raise MaterialReturnError("return failed", {"residual_inf": .01}, point_id=2)
        return evaluate(request)
    monkeypatch.setattr(material, "update_array_batch", reject)
    with pytest.raises(SectionReturnFailure) as caught:
        state.update(F, time=.1, dt=.1)
    first, = caught.value.failures
    assert first["rank"] == ranks[-1] and first["section_point"] == 3
    if len(ranks) > 1:
        if comm.rank == ranks[0]:
            F[:, :, 0, 0] = -1.
        with pytest.raises(SectionTrialRejected, match="rejected collectively") as fatal:
            state.update(F, time=.1, dt=.1)
        assert not isinstance(fatal.value, SectionReturnFailure)
    for key, values in previous.items():
        np.testing.assert_array_equal(state.transaction.trial[key].values, values)


def test_section_output_distinguishes_gauss_points_from_surfaces():
    _, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.)
    section = SurfaceSectionQuadrature(W.mesh, law, thickness=.2, layers=3)
    name = "equivalent_plastic_strain"
    for i, layer in enumerate(section.layers, 1):
        layer.committed[name].assign(np.full_like(layer.committed[name].values, .01*i))
        layer.trial[name].assign(np.full_like(layer.trial[name].values, .9))
    for i, xi in enumerate((-np.sqrt(.6), 0., np.sqrt(.6)), 1):
        field, meta = section.accepted_section_field(name, point=i)
        assert field.name == f"{name}_SP{i}"
        assert meta["reference_offset"] == pytest.approx(.1*xi)
        np.testing.assert_allclose(field.x.array, .01*i)
    with pytest.raises(ValueError, match="Section point"):
        section.accepted_section_field(name, point=0)


def test_section_batched_and_scalar_j2_agree_after_reversal():
    _,W,_,_ = roof(1,flat=True,comm=MPI.COMM_WORLD)
    args = dict(young=210000.,poisson=.3,yield_stress=250.,hardening_modulus=1000.)
    class ScalarJ2(FiniteStrainJ2Logarithmic):
        update_batch = None
    batched,scalar = FiniteStrainJ2Logarithmic(**args),ScalarJ2(**args)
    runs = [SurfaceSectionQuadrature(W.mesh,law,thickness=.2,layers=3) for law in (batched,scalar)]
    count = runs[0].reference_field.point_count
    for t,shear in enumerate((.012,-.006),1):
        F = np.broadcast_to(np.eye(3),(count,3,3,3)).copy()
        F[:,:,0,1] = shear*np.array([.05,.525,1.])
        for run in runs:
            run.update(F,time=float(t),dt=1.)
            run.commit()
        ref = runs[1].snapshot()
        for key,x in runs[0].snapshot().items():
            np.testing.assert_allclose(x,ref[key],rtol=5e-8,atol=2e-7)


def test_late_batch_failure_cannot_publish_partial_layers(monkeypatch):
    from agentfem.constitutive._hill48 import HillPointMaterial
    _,W,_,_ = roof(2,flat=True,comm=MPI.COMM_WORLD)
    law = HillPointMaterial(young=210000.,poisson=.3,ratios=[1.]*6,
                            plastic_strain=[0.,.01],yield_stress=[250.,260.])
    section = SurfaceSectionQuadrature(W.mesh,law,thickness=.2,layers=5)
    accepted = section.snapshot()
    F = np.broadcast_to(np.diag([1.003,1.,1.]),(section.reference_field.point_count,5,3,3)).copy()
    method = law.update_batch
    calls = 0
    def fail_later(batch):
        nonlocal calls
        calls += 1
        if calls == 2 and W.mesh.comm.rank == 0:
            raise RuntimeError("second material batch rejected")
        return method(batch)
    monkeypatch.setattr(law,"update_batch",fail_later)
    with pytest.raises(RuntimeError,match="second material batch rejected"):
        section.update(F,time=1.,dt=1.)
    for name,values in accepted.items():
        np.testing.assert_array_equal(section.transaction.trial[name].values,values)
        np.testing.assert_array_equal(section.snapshot()[name],values)


@pytest.mark.parametrize("layers", [3, 7])
def test_native_sections_match_checked_plane_stress_through_reversal(layers):
    from concurrent.futures import ThreadPoolExecutor
    from agentfem import constitutive
    from agentfem.constitutive._surface_material import _section_rule, _flat_array_sections
    from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput

    native = pytest.importorskip("agentfem._hill_surface")
    if not hasattr(native, "_section_mask"):
        pytest.skip("Build has no fused section kernel")
    law = constitutive.Hill48Plasticity(young=200000., poisson=.31,
        ratios=(1., 1.04, 1.12, 1.09, 1., 1.), plastic_strain=(0., .002, .1),
        yield_stress=(220., 290., 480.))
    z, weights, _ = _section_rule(layers, .3, .015)
    count = 4096//layers + 3
    prev = np.broadcast_to(np.eye(3), (count*layers, 3, 3))
    old = np.zeros((count, layers, 10))
    old[:, :, [0, 4, 8]] = 1.
    g = np.zeros((count, 2, 3, 2))
    g[:, 0, 1, 1] = 1.
    g[:, 0, 2, 0] = np.linspace(-.011, .023, count)
    with ThreadPoolExecutor(3) as pool:
        for i, extension in enumerate((.0002, .003, .001, -.002)):
            g[:, 0, 0, 0] = 1.+extension
            g[:, 1, 0, 0] = 2.*extension
            g[:, 0, 0, 1] = .3*extension
            f = np.empty((count, layers, 3, 3))
            f[..., :2] = g[:, None, 0] + z[None, :, None, None]*g[:, None, 1]
            f[..., 2] = law._surface_normal_guess(f[..., :2], old)
            req = MaterialPointArrayBatchInput(prev, f.reshape(-1, 3, 3),
                old.reshape(-1, 10), law.state_schema, i+1., 1.)
            ref = _flat_array_sections(law, req, layers, .3, .015, 1.e-13)
            for actual in (law._affine_sections(g, old, z, weights),
                           law._affine_sections(g, old, z, weights, pool)):
                assert actual is not None
                for a, b in zip(actual, ref, strict=True):
                    np.testing.assert_allclose(a, b, rtol=2e-14, atol=1e-12)
            old = ref[3].copy()
            prev = ref[0].reshape(-1, 3, 3)
    assert old[..., 9].max() > 0.
    old[-1, -1, 5] = .001
    old[2, 0, 5] = -.001
    assert law._affine_sections(g, old, z, weights) is None
    f[..., 2] = law._surface_normal_guess(f[..., :2], old)

    def reference(ids):
        req = MaterialPointArrayBatchInput(
            prev.reshape(count, layers, 3, 3)[ids].reshape(-1, 3, 3),
            f[ids].reshape(-1, 3, 3), old[ids].reshape(-1, 10),
            law.state_schema, 5., 1.)
        return _flat_array_sections(law, req, layers, .3, .015, 1.e-13)

    repaired = []

    def repair(ids):
        repaired.extend(ids)
        return reference(ids)

    with ThreadPoolExecutor(3) as pool:
        mixed = law._affine_sections(g, old, z, weights, pool, repair=repair)
    assert repaired == [2, count-1]
    for a, b in zip(mixed, reference(slice(None)), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-14, atol=1e-12)
