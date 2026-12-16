# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import json
import shutil

import numpy as np
import pytest

from agentfem import constitutive as c, elements
from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput
from test_vumat_bridge import SOURCE


def manifest(tmp_path, ns=3, **changes):
    spec = dict(schema="agentfem.strain-history.v1", source="law.f90",
        property_names=["lambda", "mu"], state_count=ns,
        unused_channels=["coordinates", "characteristic_length", "relative_spin", "temperature",
            "stretch", "deformation_gradient", "fields", "absolute_time", "material_name", "old_energy_for_response"],
        kinematics="linear_right_stretch_path", energy="incremental_internal_work",
        maximum_stretch_increment=.01, increment_ceiling=.1, thread_safe=True)
    spec.update(changes)
    (tmp_path / "law.f90").write_text(SOURCE)
    path = tmp_path / "material.toml"
    path.write_text("\n".join(k + " = " + json.dumps(v) for k, v in spec.items()))
    return path


def runtime(path, **kw):
    pytest.importorskip("agentfem._body_pipeline")
    if shutil.which("gfortran") is None:
        pytest.skip("GNU Fortran unavailable")
    return c.StrainHistoryRuntime(path, parameters={"lambda": 4., "mu": 3.}, density=2.,
        cache_directory=path.parent/"cache", trusted=True, **kw)


def test_parallel_exact_repair_preserves_order_and_recovers(tmp_path):
    from threading import get_ident
    from agentfem.constitutive.compiled_corotational import CompiledCorotationalIncrement

    with runtime(manifest(tmp_path), workers=4) as rt:
        serial = CompiledCorotationalIncrement(rt._bundle, "kinematics")
        parallel = rt._kinematics
        old = np.tile(np.diag([1.55, 1., .95]), (1051, 1, 1))
        old[::17] = np.eye(3)
        new = old.copy()
        new[:, 0, 1] = np.linspace(.001, .003, len(old))
        new[::19] = old[::19]
        expected = serial(old, new)
        parallel(old[:10], new[:10])
        assert parallel._pool is None

        def check():
            result = parallel(old, new)
            for name in ("strain_increment", "frame_old", "frame_new"):
                got = getattr(result, name)
                assert got.tobytes() == getattr(expected, name).tobytes()
                assert not got.flags.writeable
            assert parallel._pool is not None

        check()
        caller = get_ident()

        def fail_worker(block):
            if get_ident() != caller:
                raise np.linalg.LinAlgError("repair failure")
            return np.linalg.svd(block)

        with pytest.raises(np.linalg.LinAlgError, match="repair failure"):
            parallel._decompose(fail_worker, old)
        assert parallel._pool is None
        check()
        rt.kernel.close()
        assert parallel._pool is None
    assert parallel._pool is None


def request(rt, n=11):
    old = np.tile(np.eye(3), (n, 1, 1))
    new = old.copy()
    new[:, 0, 0] += .001
    new[:, 0, 1] = .0003
    return MaterialPointArrayBatchInput(old, new, np.zeros((n, rt.state_schema.size)),
        rt.state_schema, .01, .001)


@pytest.mark.parametrize("ns", [0, 1, 7, 29])
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("tile_size", [None, 3])
def test_fused_generic_history_matches_reference(tmp_path, ns, workers, tile_size):
    with runtime(manifest(tmp_path, ns), workers=workers, tile_size=tile_size) as rt:
        r = request(rt)
        rt.increment_limit(r)
        expected = rt.update(r)
        rng = np.random.default_rng(15)
        g = elements.ExplicitHexGeometry(rng.normal(size=(11,8,3)),
            rng.normal(size=(11,8,4)), np.ones(11), np.full(11, .01))
        displacement = rng.normal(size=(11,8,3))
        actual = rt.kernel.evaluate(rt.material, r, g, displacement).material_response
        for key in ("cauchy_stress", "state_new", "internal_work_density_increment"):
            np.testing.assert_allclose(getattr(actual, key), getattr(expected, key), rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(r.state_old, 0)
        np.testing.assert_allclose(expected.state_new[:, :ns], np.tile(.001*np.arange(1, ns+1), (11, 1)))
        # Repeated trial evaluation must not advance hidden state.
        np.testing.assert_array_equal(rt.update(r).state_new, expected.state_new)
        assert rt.summary()["spec"]["state_count"] == ns


def test_constant_columns_are_local_and_do_not_share_view_metadata(tmp_path):
    with runtime(manifest(tmp_path), workers=2) as rt:
        def columns(n):
            r = request(rt, n)
            g = elements.ExplicitHexGeometry(np.zeros((n, 8, 3)), np.zeros((n, 8, 4)),
                                            np.ones(n), np.zeros(n))
            limit = rt.increment_limit(r)
            body = rt.kernel.evaluate(rt.material, r, g, np.zeros((n, 8, 3)))
            return limit.maximum_time_increment, body.material_response.requested_time_scale

        old = columns(12)
        for array in old:
            assert not array.flags.writeable
            array.shape = (3, 4)
        current = columns(12)
        other = columns(7)
        for i, value in enumerate((.1, 1.)):
            assert np.shares_memory(current[i], old[i])
            assert current[i].shape == (12,) and other[i].shape == (7,)
            assert not np.shares_memory(other[i], old[i])
            np.testing.assert_array_equal(other[i], value)
            np.testing.assert_array_equal(current[i], value)
        # Reuse of the ceiling must never skip a per-point stretch failure.
        bad = request(rt, 7)
        gradient = bad.deformation_gradient_new.copy()
        gradient[-1, 0, 0] = 1.5
        with pytest.raises(c.ExplicitMaterialCutbackRequest, match="point 6"):
            rt.increment_limit(replace(bad, deformation_gradient_new=gradient))
    assert not rt.kernel._scalar_columns
    np.testing.assert_array_equal(old[0], .1)
    np.testing.assert_array_equal(old[1], 1.)


@pytest.mark.parametrize("ns,tile", [(9, 17), (18, 32)])
def test_paired_history_retains_scalar_lanes_and_original_restart(tmp_path, monkeypatch, ns, tile):
    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_run_paired_history_checked"):
        pytest.skip("Native paired history is unavailable")
    path = manifest(tmp_path, ns=ns, maximum_stretch_increment=.9)
    reused, repaired, reference = [], [], []

    def observe(dispatch, result):
        def run(*args):
            if result is repaired:
                reused.append(args[-2] is not None)

            def repair(indices):
                result.append(np.frombuffer(indices, dtype=np.int64).tolist())
                return args[7](indices)

            return dispatch(*args[:7], repair, *args[8:])
        return run

    monkeypatch.setattr(native, "_run_paired_history_checked",
                        observe(native._run_paired_history_checked, repaired))
    monkeypatch.setattr(native, "run_checked", observe(native.run_checked, reference))
    n = 179
    rng = np.random.default_rng(4420)
    geometry = elements.ExplicitHexGeometry(rng.normal(size=(n,8,3)),
        rng.normal(size=(n,8,4)), np.ones(n), np.full(n, .01))
    disp = rng.normal(size=(n,8,3))
    with runtime(path) as scalar, runtime(path, workers=3, tile_size=tile) as pair:
        assert scalar.kernel.restart_identity == pair.kernel.restart_identity
        assert pair.kernel.identity["history_scheduling"] == "paired_binary64.v1"
        old = np.eye(3) + rng.normal(size=(n,3,3)) * .032
        new = old + rng.normal(size=old.shape) * .002
        old[0] = new[0] = np.eye(3)
        old[2] = np.eye(3)
        new[2] = np.diag([1.09, 1., 1.])  # original spectral branch
        old[5] = new[5] = np.diag([1.6, 1., 1.])  # exact point repair
        # Distinguish points and history columns, including the final partial tile.
        initial = rng.normal(size=(n, pair.state_schema.size))
        trial = replace(request(pair, n), deformation_gradient_old=old,
                        deformation_gradient_new=new, state_old=initial)

        def compare(r):
            expected = scalar.kernel.evaluate(scalar.material, r, geometry, disp)
            actual = pair.kernel.evaluate(pair.material, r, geometry, disp)
            for key in ("cauchy_stress", "state_new", "internal_work_density_increment"):
                np.testing.assert_array_equal(getattr(actual.material_response, key),
                                              getattr(expected.material_response, key))
            for key in ("first_piola_stress", "internal_force", "hourglass_energy"):
                np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
            return actual.material_response.state_new

        history = compare(trial)
        moved = new + rng.normal(size=old.shape)*.001
        follow = replace(trial, deformation_gradient_old=trial.deformation_gradient_new,
                         deformation_gradient_new=moved, state_old=history)
        compare(follow)
        compare(trial)  # rejection: cannot borrow the newer trial's stretch
        compare(follow)
        assert reused == [False, True, False, True]
        assert repaired == reference
        assert len(repaired) == 4 and all(5 in ids for ids in repaired)


def test_overlap_repairs_joins_on_failure_and_preserves_every_point(tmp_path, monkeypatch):
    from agentfem.diagnostics import PerformanceLedger

    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_run_staged_history_checked"):
        pytest.skip("Native paired history is unavailable")
    staged = native._run_staged_history_checked
    calls = []

    def observe(*args):
        calls.append([])

        def repair(indices):
            calls[-1].extend(np.frombuffer(indices, dtype=np.int64))
            if len(calls) == 1:
                with pytest.raises(RuntimeError, match="busy"):
                    args[8].close()
                raise ArithmeticError("reference calculation failed")
            return args[7](indices)

        return staged(*args[:7], repair, *args[8:])

    monkeypatch.setattr(native, "_run_staged_history_checked", observe)
    n = 8193  # odd final tile; include its last cell in the repair
    rng = np.random.default_rng(2026)
    geometry = elements.ExplicitHexGeometry(
        rng.normal(size=(n, 8, 3)), rng.normal(size=(n, 8, 4)), np.ones(n), np.full(n, .01))
    disp = np.frombuffer(rng.normal(size=(n, 8, 3)).tobytes()).reshape(n, 8, 3)
    with runtime(manifest(tmp_path, ns=9, maximum_stretch_increment=.9),
                 workers=3, tile_size=127) as rt:
        counts = PerformanceLedger().dispatch_counts

        def advance(r, u=disp):
            return rt.kernel.evaluate(rt.material, r, geometry, u, _counts=counts)

        trial = request(rt, n)
        moved = trial.deformation_gradient_new.copy()
        moved[::16, 0, 0] = 1.6
        trial = replace(trial, deformation_gradient_new=moved)
        first = advance(trial)
        follow = replace(trial, deformation_gradient_old=trial.deformation_gradient_new,
                         deformation_gradient_new=moved + np.eye(3)*.001,
                         state_old=first.material_response.state_new)
        assert not calls
        with pytest.raises(ArithmeticError, match="reference calculation failed"):
            advance(follow)
        assert counts["paired_history_batches"] == 1
        assert "staged_history_batches" not in counts
        repaired = counts["material_repaired_points"]
        actual = advance(follow)
        assert counts["staged_history_batches"] == 1
        assert counts["material_repaired_points"] == repaired + len(calls[-1])
        expected = advance(follow)  # cache miss: ordinary fused execution
        assert counts["paired_history_batches"] == 2
        assert calls == [list(range(0, n, 16))]*2
        for key in ("cauchy_stress", "state_new", "internal_work_density_increment"):
            assert getattr(actual.material_response, key).tobytes() == (
                getattr(expected.material_response, key).tobytes())
        for key in ("first_piola_stress", "internal_force", "hourglass_energy"):
            assert getattr(actual, key).tobytes() == getattr(expected, key).tobytes()

        # Read-only view of mutable storage must not admit concurrent repair.
        advance(trial)
        mutable = disp.copy()
        alias = mutable.view()
        alias.flags.writeable = False
        advance(follow, alias)
        assert len(calls) == 2

        # Last motion had many repairs; this one has none. The second pass
        # must still replace all of its staging space with real forces.
        back = replace(follow, deformation_gradient_new=trial.deformation_gradient_old)
        settled = advance(back)
        near = replace(request(rt, n), deformation_gradient_old=back.deformation_gradient_new,
                       state_old=settled.material_response.state_new)
        staged_near = advance(near)
        fused_near = advance(near)
        assert len(calls) == 3 and calls[-1] == []
        assert staged_near.internal_force.tobytes() == fused_near.internal_force.tobytes()
        assert staged_near.material_response.state_new.tobytes() == (
            fused_near.material_response.state_new.tobytes())


def test_reference_kinematics_still_advances_material_clock_and_warm_departure(tmp_path):
    n = 11
    geom = elements.ExplicitHexGeometry(np.zeros((n, 8, 3)), np.zeros((n, 8, 4)),
                                       np.ones(n), np.full(n, .01))
    with runtime(manifest(tmp_path), workers=2, tile_size=3, direct_stretch=True) as rt:
        r = request(rt, n)
        r = replace(r, deformation_gradient_new=r.deformation_gradient_old)
        for index in range(3):
            if index == 2:
                moved = r.deformation_gradient_new.copy()
                moved[0, 0, 1] = 1.e-6
                r = replace(r, deformation_gradient_new=moved)
            expected = rt.update(r)
            out = rt.kernel.evaluate(rt.material, r, geom, np.zeros((n, 8, 3))).material_response
            np.testing.assert_allclose(out.state_new, expected.state_new, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(out.state_new[:, 0], (index+1)*r.time_increment)
            np.testing.assert_allclose(out.cauchy_stress, expected.cauchy_stress, rtol=1e-12, atol=1e-14)
            r = replace(r, deformation_gradient_old=r.deformation_gradient_new,
                        state_old=out.state_new, time=r.time + r.time_increment)


@pytest.mark.parametrize("workers,tile", [(1, None), (3, None), (3, 7)])
def test_direct_stretch_integrates_noncoaxial_path_and_only_reuses_exact_owner(
        tmp_path, monkeypatch, workers, tile):
    native = pytest.importorskip("agentfem._body_pipeline")
    dispatch = native._run_stretch_checked
    hits = []

    def record(*args):
        hits.append(args[-1] is not None)
        return dispatch(*args)

    monkeypatch.setattr(native, "_run_stretch_checked", record)
    n = 37
    rng = np.random.default_rng(513)
    geom = elements.ExplicitHexGeometry(rng.normal(size=(n, 8, 3)),
        rng.normal(size=(n, 8, 4)), np.ones(n), np.full(n, .01))
    disp = rng.normal(size=(n, 8, 3))
    with runtime(manifest(tmp_path), workers=workers, tile_size=tile, direct_stretch=True) as rt:
        u = np.broadcast_to(np.diag([1.12, .93, .93]), (n, 3, 3)).copy()
        # Both the short root path and direct log must agree with
        # independent quadrature for non-coaxial increments.
        u[n//2:] = np.diag([1.0001, .99995, .99995])
        du = rng.normal(size=u.shape) * .001
        du += du.transpose(0, 2, 1).copy()
        du[0] = 0.  # pure change of frame
        rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        first = replace(request(rt, n), deformation_gradient_old=u, deformation_gradient_new=u)

        def run(r):
            rt.increment_limit(r)
            return rt.kernel.evaluate(rt.material, r, geom, disp)

        run(first)
        step = replace(first, deformation_gradient_old=first.deformation_gradient_new,
                       deformation_gradient_new=rot @ (u + du))
        warm = run(step)
        cold = run(step)  # a retry starts from the original U, not the last candidate
        run(first)
        run(replace(step, deformation_gradient_old=step.deformation_gradient_old.copy()))
        assert hits == [False, True, False, False, False]
        for key in ("internal_force", "first_piola_stress", "hourglass_energy"):
            np.testing.assert_array_equal(getattr(warm, key), getattr(cold, key))
        # Independent quadrature, including non-commuting U and dU.
        x, w = np.polynomial.legendre.leggauss(24)
        integral = sum(weight * du @ np.linalg.inv(u + (.5*t + .5)*du)
                       for t, weight in zip(x, w)) * .5
        strain = (integral + integral.transpose(0, 2, 1)) * .5
        stress = 6*strain + 4*np.trace(strain, axis1=1, axis2=2)[:, None, None]*np.eye(3)
        np.testing.assert_allclose(warm.material_response.cauchy_stress,
                                   rot @ stress @ rot.T, rtol=1e-12, atol=1e-14)
        packed = stress[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        expected = np.column_stack((np.tile([.001, .002, .003], (n, 1)), packed))
        jmid = (np.linalg.det(u) + np.linalg.det(u + du)) / 2
        work = .5*jmid*np.einsum("nij,nij->n", stress, strain)
        np.testing.assert_allclose(warm.material_response.state_new, expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(warm.material_response.internal_work_density_increment,
                                   work, rtol=1e-12, atol=1e-14)


def test_direct_stretch_retains_near_identity_arithmetic(tmp_path):
    path = manifest(tmp_path)
    with runtime(path) as baseline, runtime(path, direct_stretch=True) as fast:
        n = 29
        rng = np.random.default_rng(129)
        geom = elements.ExplicitHexGeometry(rng.normal(size=(n, 8, 3)),
            rng.normal(size=(n, 8, 4)), np.ones(n), np.full(n, .01))
        disp = rng.normal(size=(n, 8, 3))
        r = request(fast, n)
        for scale in (1.e-8, 1.e-7, 1.e-6):
            f = np.eye(3) + scale * rng.normal(size=(n, 3, 3))
            r = replace(r, deformation_gradient_new=f)
            fast.increment_limit(r)
            old, new = (rt.kernel.evaluate(rt.material, r, geom, disp) for rt in (baseline, fast))
            for key in ("internal_force", "first_piola_stress", "hourglass_energy"):
                np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
            for key in ("cauchy_stress", "state_new", "internal_work_density_increment"):
                np.testing.assert_array_equal(getattr(old.material_response, key),
                                              getattr(new.material_response, key))
            r = replace(r, deformation_gradient_old=r.deformation_gradient_new,
                        state_old=new.material_response.state_new)


def test_direct_stretch_repairs_only_rejected_points(tmp_path, monkeypatch):
    native = pytest.importorskip("agentfem._body_pipeline")
    dispatch = native._run_stretch_checked
    repaired = []

    def record(*args):
        def repair(indices):
            repaired.append(np.frombuffer(indices, dtype=np.int64).tolist())
            return args[7](indices)
        return dispatch(*args[:7], repair, *args[8:])

    monkeypatch.setattr(native, "_run_stretch_checked", record)
    with runtime(manifest(tmp_path, maximum_stretch_increment=.9), direct_stretch=True,
                 workers=3, tile_size=2) as rt:
        r = request(rt, n=8)
        new = r.deformation_gradient_new.copy()
        new[2] = np.diag([1.09, .99, 1.])  # congruence path
        new[4] = np.diag([1.6, 1., 1.])  # outside the native polar radius
        old = r.deformation_gradient_old.copy()
        old[7] = new[7] = np.diag([1.e-4, 1., 1.])  # exact repair; no saved stretch
        r = replace(r, deformation_gradient_old=old)
        g = elements.ExplicitHexGeometry(np.ones((8, 8, 3)), np.ones((8, 8, 4)),
                                        np.ones(8), np.full(8, .01))
        for f in (new, new * 1.0001, new * 1.0002):
            r = replace(r, deformation_gradient_new=f)
            rt.increment_limit(r)
            out = rt.kernel.evaluate(rt.material, r, g, np.zeros((8, 8, 3))).material_response
            ref = rt.update(r)
            for key in ("cauchy_stress", "state_new", "internal_work_density_increment"):
                np.testing.assert_allclose(getattr(out, key), getattr(ref, key), rtol=1e-12, atol=1e-14)
            r = replace(r, deformation_gradient_old=r.deformation_gradient_new, state_old=out.state_new)
        assert repaired == [[4, 7], [4, 7], [4, 7]]


def test_parallel_admission_preserves_first_failure_and_retry(tmp_path):
    path = manifest(tmp_path)
    with path.open("a") as f:
        f.write('\nstate_bounds = [{index=1, minimum=0.0, maximum=1.0, tolerance=0.0}]\n')
    with runtime(path, workers=3) as rt:
        r = request(rt, n=8201)
        state = r.state_old.copy()
        state[[2741, 8200], 1] = 2.
        with pytest.raises(ValueError, match="point 2741"):
            rt.increment_limit(replace(r, state_old=state))
        new = r.deformation_gradient_new.copy()
        new[-1, 0, 0] = 1.1
        with pytest.raises(c.ExplicitMaterialCutbackRequest, match="point 8200"):
            rt.increment_limit(replace(r, deformation_gradient_new=new))
        np.testing.assert_array_equal(rt.increment_limit(r).maximum_time_increment, .1)


def test_limits_channels_and_failure_do_not_change_state(tmp_path):
    with runtime(manifest(tmp_path)) as rt:
        r = request(rt)
        f = r.deformation_gradient_new.copy(); f[:, 0, 0] = 1.1
        with pytest.raises(c.ExplicitMaterialCutbackRequest, match="AFM-HISTORY-INCREMENT"):
            rt.increment_limit(replace(r, deformation_gradient_new=f))
        with pytest.raises(ValueError, match="AFM-HISTORY-CHANNELS"):
            rt.update(replace(r, temperature=np.ones(11)))
        np.testing.assert_array_equal(r.state_old, 0)
        np.testing.assert_allclose(rt.increment_limit(r).maximum_time_increment, .1)


@pytest.mark.parametrize("change", [dict(state_count=True), dict(unused_channels=[]),
    dict(property_names=["mu", "mu"]), dict(energy="stored_energy"), dict(source="../law.f90"),
    dict(maximum_stretch_increment=0), dict(increment_ceiling=-1), dict(thread_safe="yes")])
def test_bad_declaration_rejected_before_compilation(tmp_path, change):
    with pytest.raises(ValueError, match="AFM-HISTORY"):
        runtime(manifest(tmp_path, **change))


def test_trust_and_thread_safety(tmp_path):
    path = manifest(tmp_path, thread_safe=False)
    with pytest.raises(ValueError, match="AFM-HISTORY-TRUST"):
        c.StrainHistoryRuntime(path, parameters={}, density=1., cache_directory=tmp_path/"cache")
    with pytest.raises(ValueError, match="AFM-HISTORY-THREADS"):
        runtime(path, workers=2)
    with pytest.raises(ValueError, match="AFM-HISTORY-THREADS"):
        runtime(path, workers=1)


def test_history_screen_reuses_only_the_checked_payload(tmp_path, monkeypatch):
    path = manifest(tmp_path)
    with path.open('a') as f:
        f.write('\nstate_bounds = [{index=1, minimum=0.0, maximum=1.0, tolerance=0.0}]\n')
    with runtime(path) as rt:
        original = rt._state_screen
        calls = []
        def screen(*args):
            calls.append(args[0])
            original(*args)
        monkeypatch.setattr(rt, '_state_screen', screen)
        state = request(rt).state_old
        rt._check_state(state, remember=True)
        rt._check_state(state.view())
        assert len(calls) == 1
        rt._check_state(state[1:])
        rt._check_state(state[::-1])
        assert len(calls) == 3
        mutable = state.copy()
        view = mutable.view()
        view.flags.writeable = False
        rt._check_state(view, remember=True)
        mutable[0, 1] = 2.
        with pytest.raises(ValueError, match='outside declared domain'):
            rt._check_state(view)
        # Neither a failed trial nor a replacement changes the old values.
        rt._check_state(state)
        assert len(calls) == 6


def test_tiled_bounds_cover_final_repairs_and_retry(tmp_path, monkeypatch):
    from agentfem.diagnostics import PerformanceLedger

    native = pytest.importorskip("agentfem._body_pipeline")
    if not hasattr(native, "_run_paired_history_checked") or not hasattr(native, "_TILED_STATE_BOUNDS"):
        pytest.skip("Tiled native history checks are unavailable")
    path = manifest(tmp_path, maximum_stretch_increment=.9)
    with path.open("a") as f:
        f.write("\nstate_bounds = [{index=1, minimum=0.0, maximum=1.0, tolerance=0.0}]\n")
    n = 8193
    g = elements.ExplicitHexGeometry(np.zeros((n,8,3)), np.zeros((n,8,4)),
                                    np.ones(n), np.zeros(n))
    paired = native._run_paired_history_checked
    corrupt = True
    def observe(*args):
        assert len(args) == 14 and args[-1]
        def repair(ids):
            stress, state, work = args[7](ids)
            if corrupt:
                assert np.frombuffer(ids, dtype=np.int64)[-1] == n-1
                state = state.copy()
                state[-1, 1] = 2.
            return stress, state, work
        return paired(*args[:7], repair, *args[8:])
    monkeypatch.setattr(native, "_run_paired_history_checked", observe)
    with runtime(path, workers=3, tile_size=127) as rt:
        trial = request(rt, n)
        moved = trial.deformation_gradient_new.copy()
        moved[-1, 0, 0] = 1.6
        trial = replace(trial, deformation_gradient_new=moved)
        counts = PerformanceLedger().dispatch_counts

        def evaluate(r):
            return rt.kernel.evaluate(rt.material, r, g, np.zeros((n,8,3)),
                                      _counts=counts).material_response
        with pytest.raises(ValueError, match="outside declared domain at batch point 8192"):
            evaluate(trial)
        corrupt = False
        stale = trial.state_old.copy()
        stale[[151, 7000],1] = .999
        with pytest.raises(ValueError, match="outside declared domain at batch point 151"):
            evaluate(replace(trial, state_old=stale))
        assert rt._screened_payload is None
        assert not counts
        actual = evaluate(trial)
        assert counts["tiled_state_bounds_batches"] == 1
        np.testing.assert_array_equal(actual.state_new, rt.update(trial).state_new)
        np.testing.assert_array_equal(trial.state_old, 0.)

        # An older paired dispatcher accepts only the original 13 arguments.
        # Its full-batch validator must remain active, without a tiled hit.
        with monkeypatch.context() as prior:
            def legacy(*args):
                assert len(args) == 13
                return paired(*args)

            prior.delattr(native, "_TILED_STATE_BOUNDS")
            prior.setattr(native, "_run_paired_history_checked", legacy)
            np.testing.assert_array_equal(evaluate(trial).state_new, actual.state_new)
            with pytest.raises(ValueError, match="outside declared domain at batch point 151"):
                evaluate(replace(trial, state_old=stale))
            assert counts["tiled_state_bounds_batches"] == 1
            assert counts["native_material_batches"] == 2

        # A Python hook cannot be passed to a native worker. It still has
        # to see the final batch, including rows replaced during repair.
        monkeypatch.setattr(native, "_run_paired_history_checked", paired)
        original = rt._state_screen

        def reject_last(count, state, status):
            original(count, state, status)
            if count == n:
                np.testing.assert_array_equal(state, actual.state_new)
                status[-1] = 0

        monkeypatch.setattr(rt, "_state_screen", reject_last)
        with pytest.raises(ValueError, match="outside declared domain at batch point 8192"):
            evaluate(trial)
        assert counts["tiled_state_bounds_batches"] == 1


def test_bound_and_missing_work_reject_unpublished_response(tmp_path):
    path = manifest(tmp_path)
    with path.open("a") as f:
        f.write('\nstate_bounds = [{index=1, minimum=0.0, maximum=0.001, tolerance=0.0}]\n')
    with runtime(path) as rt:
        r = request(rt)
        with pytest.raises(ValueError, match="AFM-HISTORY-STATE"):
            rt.update(r)
        np.testing.assert_array_equal(r.state_old, 0)
    path = manifest(tmp_path)
    (tmp_path / "law.f90").write_text(SOURCE.replace(
        "enerinternnew(k)=enerinternold(k)+work/density(k)", "! unavailable"))
    with runtime(path) as rt:
        with pytest.raises(ValueError, match="AFM-HISTORY-ENERGY"):
            rt.update(request(rt))
        r = request(rt)
        geometry = elements.ExplicitHexGeometry(np.zeros((11,8,3)), np.zeros((11,8,4)),
                                               np.ones(11), np.zeros(11))
        with pytest.raises(ValueError):
            rt.kernel.evaluate(rt.material, r, geometry, np.zeros((11,8,3)))
        np.testing.assert_array_equal(r.state_old, 0)


def test_repair_and_resume_material_history(tmp_path):
    with runtime(manifest(tmp_path)) as rt:
        r = request(rt)
        # A far-from-identity accepted deformation forces the polar reference repair.
        old = np.tile(np.diag([2., 1., 1.]), (11,1,1))
        new = old.copy(); new[:, 0, 0] += .001
        r = replace(r, deformation_gradient_old=old, deformation_gradient_new=new)
        rng = np.random.default_rng(3)
        g = elements.ExplicitHexGeometry(rng.normal(size=(11,8,3)),
            rng.normal(size=(11,8,4)), np.ones(11), np.full(11,.01))
        u = np.zeros((11,8,3))
        actual = rt.kernel.evaluate(rt.material, r, g, u).material_response
        expected = rt.update(r)
        np.testing.assert_array_equal(actual.state_new, expected.state_new)
        np.testing.assert_array_equal(actual.cauchy_stress, expected.cauchy_stress)
        np.savez(tmp_path/"accepted.npz", state=actual.state_new, gradient=new)
        with np.load(tmp_path/"accepted.npz", allow_pickle=False) as data:
            resumed = replace(r, state_old=data["state"], deformation_gradient_old=data["gradient"])
        next_request = replace(r, state_old=expected.state_new, deformation_gradient_old=new)
        np.testing.assert_array_equal(rt.update(resumed).state_new, rt.update(next_request).state_new)


def test_mutated_metadata_rejected_before_native_pointer_call(tmp_path):
    with runtime(manifest(tmp_path)) as rt:
        r = request(rt)
        r.deformation_gradient_old.dtype = np.int64
        with pytest.raises(ValueError, match="AFM-HISTORY-STATE"):
            rt.increment_limit(r)
        r = request(rt)
        r.state_old.shape = (1, -1)
        with pytest.raises(ValueError, match="AFM-HISTORY-STATE"):
            rt.increment_limit(r)


def test_parameter_domain_is_declared_not_inferred(tmp_path):
    path = manifest(tmp_path)
    with path.open("a") as f:
        f.write('\nparameter_bounds = [{name="mu", maximum=3.0, exclusive_maximum=true}]\n')
    with pytest.raises(ValueError, match="AFM-HISTORY-PARAMETERS"):
        runtime(path)
