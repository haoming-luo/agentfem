# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker tuning is operational only for declared partition-invariant kernels."""
from contextlib import ExitStack
import json

import numpy as np
import pytest
from dolfinx import mesh
from mpi4py import MPI

from agentfem import elements, fields, models, studies
from test_strain_history_runtime import manifest, runtime


def build(rt, storage="owned_arrays", *, cells=(3, 2, 1)):
    domain = mesh.create_unit_cube(MPI.COMM_SELF, *cells, cell_type=mesh.CellType.hexahedron)
    model = models.create(study=studies.dynamic_solid(dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(rt.material)
    step = model.step(target=u, dt=1e-4, steps=4, time_increment_ceiling=1e-3,
        stress_free_initial_state=True, progress=False, material_storage=storage,
        execution_kernel=rt.kernel, element_policy=elements.uniform_strain_hex8(
            hourglass_modulus=1., hourglass_scale=.1, kinematics="finite_strain"),
        bulk_viscosity=elements.BulkViscosityPolicy(2., 2., .5))
    xyz = u.value.function_space.tabulate_dof_coordinates()
    step.state.v.value.x.array[:] = (.001 * xyz).ravel()
    return step


def test_native_dispatches_reach_both_project_records(tmp_path):
    from agentfem import project

    with runtime(manifest(tmp_path), workers=2, tile_size=32) as rt:
        # 4,335 DOFs enable independent row updates. Use the ordinary Step
        # without fused viscosity so the direct body callback is also covered.
        step = build(rt, cells=(16, 16, 4))
        run = project.current_run(project_root=tmp_path, project_name="native_evidence")
        project.execute_step(step, context=run, policy=project.RunPolicy(journal_every=1))
        report = json.loads((run.output_directory / "report.json").read_text())
        result = json.loads(run.manifest_path.read_text())
        counts = result["performance"]["solver"]["dispatch_counts"]
        from agentfem._result_menu import result_summary
        assert counts == result_summary(result, run.manifest_path)["dispatch_counts"]
        assert counts == report["summary"]["performance"]["dispatch_counts"]
        assert counts["central_predictor_fused"] == counts["central_corrector_fused"] == 4
        assert counts["native_material_batches"] == report["advanced_steps_this_run"] == 4
        assert counts["material_dispatched_points"] == 4 * 1024
        if "history_scheduling" in rt.kernel.identity:
            assert counts["paired_history_batches"] == 4
        assert "damping_native_batches" not in counts


def test_native_dispatch_counts_belong_to_one_step_and_not_restart(tmp_path):
    with runtime(manifest(tmp_path), workers=2, tile_size=2, fuse_viscosity=True) as rt:
        identity = rt.kernel.checkpoint_summary()
        first = build(rt)
        assert "dispatch_counts" not in first.performance.summary()
        first.run(until_step=2)
        partial = first.performance.summary()["dispatch_counts"]
        assert partial["native_material_batches"] == 2
        assert partial["material_dispatched_points"] == 12
        checkpoint = first.save_checkpoint(tmp_path / "accepted")
        resumed = build(rt)
        resumed.load_checkpoint(checkpoint)
        assert "dispatch_counts" not in resumed.performance.summary()
        result = resumed.solve_result()
        counts = result.performance["solver"]["dispatch_counts"]
        assert counts == resumed.performance.summary()["dispatch_counts"] == partial
        assert counts["damping_native_batches"] == 2
        assert "damping_fallback_batches" not in counts
        # The pool is available, but this tiny mesh is not eligible.
        assert not any(name.startswith("central_") for name in counts)
        assert rt.kernel.checkpoint_summary() == identity
        resumed.performance.reset()
        assert "dispatch_counts" not in resumed.performance.summary()
        assert result.performance["solver"]["dispatch_counts"] == partial
        assert first.performance.summary()["dispatch_counts"] == partial


def test_damping_fallback_is_not_a_second_material_batch(tmp_path, monkeypatch):
    native = pytest.importorskip("agentfem._body_pipeline")
    with runtime(manifest(tmp_path), fuse_viscosity=True) as rt:
        step = build(rt)
        name = "run_nodal_damped_checked" if rt.kernel.nodal_damping else "run_damped_checked"
        execute = getattr(native, name)

        def decline(*args):
            # One conditioning rejection replays damping for the entire batch.
            raw = execute(*args)
            status = np.frombuffer(raw[-1], dtype=np.int32).copy()
            status[-1] = 1
            return (*raw[:-1], status.tobytes())

        monkeypatch.setattr(native, name, decline)
        step.run(until_step=1)
        counts = step.performance.summary()["dispatch_counts"]
        assert counts["native_material_batches"] == counts["damping_fallback_batches"] == 1
        assert "damping_native_batches" not in counts


@pytest.mark.parametrize("storage", ["fields", "owned_arrays"])
@pytest.mark.parametrize("old,new", [
    (dict(workers=1, cell_workers=1), dict(workers=3, cell_workers=2, tile_size=2)),
    (dict(workers=3, cell_workers=2, tile_size=2), dict(workers=1, cell_workers=1)),
    (dict(workers=1), dict(workers=3, cell_workers=2, tile_size=2, fuse_viscosity=True)),
    (dict(workers=3, cell_workers=2, tile_size=2, fuse_viscosity=True), dict(workers=1)),
    (dict(workers=1, direct_stretch=True),
     dict(workers=3, tile_size=2, fuse_viscosity=True, direct_stretch=True)),
    (dict(workers=3, tile_size=2, fuse_viscosity=True, direct_stretch=True),
     dict(workers=1, direct_stretch=True)),
])
def test_native_worker_change_preserves_restart_and_actual_provenance(tmp_path, storage, old, new):
    if old.get('fuse_viscosity') or new.get('fuse_viscosity'):
        native = pytest.importorskip('agentfem._body_pipeline')
        if not hasattr(native, 'run_damped_checked'):
            pytest.skip('requires fused viscosity dispatcher')
    path = manifest(tmp_path)
    with ExitStack() as owners:
        a = owners.enter_context(runtime(path, **old))
        b = owners.enter_context(runtime(path, **new))
        assert a.kernel.summary() != b.kernel.summary()
        assert a.kernel.checkpoint_summary() == b.kernel.checkpoint_summary()
        reference = build(a, storage)
        reference.run()
        partial = build(a, storage)
        partial.run(until_step=2)
        checkpoint = partial.save_checkpoint(tmp_path / "accepted")
        resumed = build(b, storage)
        assert resumed.material_residual.identity != partial.material_residual.identity
        resumed.load_checkpoint(checkpoint)
        resumed.run()
        for field in ("u", "v", "a"):
            np.testing.assert_array_equal(getattr(resumed.state, field).value.x.array,
                                          getattr(reference.state, field).value.x.array)
        actual = resumed.material_residual.snapshot()
        expected = reference.material_residual.snapshot()
        assert actual.pop("identity") != expected.pop("identity")
        assert actual == expected


def test_stretch_arithmetic_change_rejects_legacy_restart(tmp_path):
    path = manifest(tmp_path)
    with runtime(path) as a, runtime(path, direct_stretch=True) as b:
        partial = build(a)
        partial.run(until_step=2)
        checkpoint = partial.save_checkpoint(tmp_path / "legacy")
        target = build(b)
        with pytest.raises(ValueError, match="identity mismatch"):
            target.load_checkpoint(checkpoint)
        assert target.completed_steps == 0


def test_legacy_native_checkpoint_remains_exact_and_can_be_resaved(tmp_path, monkeypatch):
    path = manifest(tmp_path)
    with ExitStack() as owners:
        a = owners.enter_context(runtime(path, workers=1))
        b = owners.enter_context(runtime(path, workers=3, cell_workers=2))
        partial = build(a)
        partial.run(until_step=2)
        legacy_record = partial.material_residual.snapshot()
        legacy_record["schema"] = "agentfem.private-response-hex.v4"
        legacy_record.pop("restart_identity")
        with monkeypatch.context() as patch:
            patch.setattr(partial.material_residual, "checkpoint_snapshot", lambda: legacy_record)
            checkpoint = partial.save_checkpoint(tmp_path / "legacy")
        different = build(b)
        with pytest.raises(ValueError, match="identity mismatch"):
            different.load_checkpoint(checkpoint)
        assert different.completed_steps == 0
        np.testing.assert_array_equal(different.state.u.value.x.array, 0.)
        original = build(a)
        original.load_checkpoint(checkpoint)
        upgraded = original.save_checkpoint(tmp_path / "upgraded")
        different.load_checkpoint(upgraded)
        different.run()
        original.run()
        np.testing.assert_array_equal(different.state.u.value.x.array, original.state.u.value.x.array)
        for name in ("state", "cauchy_stress"):
            np.testing.assert_array_equal(different.accepted_material_fields()[name],
                                          original.accepted_material_fields()[name])


def test_compatibility_declaration_is_optional_frozen_and_keeps_numerical_identity():
    from agentfem.elements import ExplicitHexBodyKernel
    declaration = {"implementation": {"revision": 1}}
    kernel = ExplicitHexBodyKernel(lambda *a: None, {"provider": "custom", "workers": 1},
                                   restart_identity=declaration)
    before = kernel.checkpoint_summary()
    declaration["implementation"]["revision"] = 2
    assert kernel.checkpoint_summary() == before
    assert ExplicitHexBodyKernel(lambda *a: None, {"provider": "custom"}).checkpoint_summary() is None
    with pytest.raises(TypeError, match="restart_identity"):
        ExplicitHexBodyKernel(lambda *a: None, {"provider": "custom"}, restart_identity={})


@pytest.mark.parametrize("changes", [{"maximum_stretch_increment": .02},
                                    {"property_names": ["mu", "lambda"]}])
def test_native_restart_rejects_changed_scientific_identity_before_acceptance(tmp_path, changes):
    path = manifest(tmp_path)
    with runtime(path) as original:
        partial = build(original)
        partial.run(until_step=2)
        checkpoint = partial.save_checkpoint(tmp_path / "accepted")
    # Numerical increment policy or material parameter encoding is not tuning.
    changed_path = manifest(tmp_path, **changes)
    with runtime(changed_path, workers=3) as changed:
        target = build(changed)
        with pytest.raises(ValueError, match="identity mismatch"):
            target.load_checkpoint(checkpoint)
        assert target.completed_steps == 0
        np.testing.assert_array_equal(target.state.u.value.x.array, 0.)


@pytest.mark.parametrize("change", [{"schema": "unknown"}, {"restart_identity": "0" * 64},
                                   {"identity": "not-a-digest"}])
def test_invalid_compatibility_record_does_not_mutate_state(tmp_path, change):
    with runtime(manifest(tmp_path)) as rt:
        step = build(rt)
        before = step.material_residual.snapshot()
        invalid = {**before, **change}
        with pytest.raises(ValueError, match="identity mismatch"):
            step.material_residual.restore(invalid)
        assert step.material_residual.snapshot() == before


def test_builtin_cell_workers_resume_but_arithmetic_backend_change_rejects(tmp_path):
    pytest.importorskip("agentfem._body_pipeline")
    from test_response_material_step import contact_step
    options = {"bulk_viscosity": elements.BulkViscosityPolicy(1., 10., .5)}
    original = contact_step(execution_kernel=elements.explicit_hex_kernel(
        backend="native", cell_workers=1), **options)
    original.run(until_step=2)
    checkpoint = original.save_checkpoint(tmp_path / "cell_workers")
    tuned = contact_step(execution_kernel=elements.explicit_hex_kernel(
        backend="native", cell_workers=3), **options)
    tuned.load_checkpoint(checkpoint)
    original.run()
    tuned.run()
    np.testing.assert_array_equal(tuned.state.u.value.x.array, original.state.u.value.x.array)
    assert tuned.material_residual.viscosity_work == original.material_residual.viscosity_work
    different = contact_step(execution_kernel=elements.explicit_hex_kernel(backend="numpy"), **options)
    with pytest.raises(ValueError, match="identity mismatch"):
        different.load_checkpoint(checkpoint)
    assert different.completed_steps == 0
