# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json
import os
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import diagnostics, fields, mesh, models, studies
from agentfem import _resource_budget as resources


def model():
    d = mesh.rectangle((0., 0.), (2., 1.), (4, 2), comm=MPI.COMM_WORLD)
    m = models.create(mesh=d, study=studies.dynamic_solid(dimension=2, assumption='plane_stress'))
    u = m.field(fields.displacement(d))
    return m,u


def test_payload_budget_is_not_file_or_solver_memory_prediction(tmp_path):
    m,u = model()
    before = u.value.x.array.copy(), dict(os.environ)
    path = tmp_path/'not created'/'outputs'
    report = diagnostics.resource_budget(m, target=u, fields=(u, 'S'),
        step_options={'steps': 6, 'save_every': 3}, output_directory=path)
    assert report['discretization']['registered_scalar_dofs'] == 30
    assert report['target'] == {'name': u.name, 'status': 'declared', 'global_scalar_dofs': 30}
    out = report['output']
    assert out['planned_frames'] == 3
    assert out['coefficient_payload_bytes'] == 3 * 30 * u.value.x.array.dtype.itemsize
    assert out['payload_complete'] is False
    assert out['fields'][1]['bytes_per_frame'] is None
    assert out['file_size_bytes'] is None and report['solver']['peak_memory_bytes'] is None
    assert len(report['rank_resources']) == MPI.COMM_WORLD.size
    assert not path.exists() and not m.steps
    assert dict(os.environ) == before[1]
    np.testing.assert_array_equal(u.value.x.array, before[0])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('frames', [0, -1, True, 1.5])
def test_invalid_frames_fail_without_solve(frames):
    m,u = model()
    with pytest.raises((ValueError, RuntimeError), match='positive integer'):
        diagnostics.resource_budget(m, fields=(u,), frames=frames)


def test_campaign_handoff_counts_only_declared_payload(tmp_path):
    from agentfem import campaigns, datasets, _handoff
    source = tmp_path / "source"
    source.mkdir()
    (source / "agentfem.toml").write_text('[project]\nname="sample"')
    (source / "case.py").write_text("raise RuntimeError('inspection executed case')")
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("load", 0., 3.))
    campaign = campaigns.create(name="sample", parameter_space=space,
                                outputs=(datasets.Quantity("u"),), evaluate=lambda _: None)
    plan = campaign.plan(campaigns.explicit(space, [{"load": float(i)} for i in range(3)]))
    requests = {c.case_id: ["--load", str(c.parameters["load"])] for c in plan.cases}
    first, second, third = requests
    m, u = model()
    estimates = {
        first: diagnostics.resource_budget(m, fields=(u,), frames=2),
        second: diagnostics.resource_budget(m, fields=(u, "S"), frames=3),
    }
    target = tmp_path / "target"
    report = _handoff.preview(source, target, requests, budgets=estimates)
    assert report["requested_runs"] == report["new_runs"] == 3
    assert report["known_new_coefficient_bytes"] == 5 * 30 * u.value.x.array.dtype.itemsize
    assert report["incomplete_payloads"] == [second, third]
    assert report["new_result_file_bytes"] is None and not target.exists()
    with pytest.raises(ValueError, match="BUDGET"):
        _handoff.submit_batch(source, target, requests, max_new_runs=2)
    assert not target.exists() and not m.steps


def test_unknown_output_payload_and_explicit_frames():
    m,_ = model()
    report = diagnostics.resource_budget(m, fields=('S',), frames=np.int64(4))
    assert report['output']['planned_frames'] == 4
    assert report['output']['coefficient_payload_bytes'] is None
    assert report['solver']['selection'] == 'provider_default_not_built'
    # Different providers have different retention defaults; never guess one.
    unknown = diagnostics.resource_budget(m, step_options={'steps': 6})
    assert unknown['output']['planned_frames'] is None


def test_nested_cgroup_limit_includes_parent_when_child_unlimited(monkeypatch):
    files = {'/proc/self/cgroup': '0::/jobs/run\n',
        '/proc/self/mountinfo': '1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n',
        '/sys/fs/cgroup/jobs/run/memory.max': 'max',
        '/sys/fs/cgroup/jobs/memory.max': '1000', '/sys/fs/cgroup/jobs/memory.current': '800',
        '/sys/fs/cgroup/memory.max': '2000', '/sys/fs/cgroup/memory.current': '1500'}
    monkeypatch.setattr(resources.environment, '_read', lambda p: files.get(str(p), ''))
    records = resources.memory_limits()['cgroups']
    assert len(records) == 2
    assert min(r['remaining_bytes'] for r in records) == 200
    assert min(r['limit_bytes'] for r in records) == 1000


def test_missing_and_malformed_limits_do_not_claim_infinite_memory(monkeypatch):
    monkeypatch.setattr(resources.environment, '_read', lambda _: '')
    assert resources.memory_limits()['cgroups'] == []
    assert resources.cpu_quota() is None


@pytest.mark.parametrize("version", [1, 2])
def test_cpu_quota_keeps_fractional_parent_limit(monkeypatch, version):
    files = {
        '/proc/self/cgroup': '0::/app\n' if version == 2 else '5:cpu,cpuacct:/app\n',
        '/proc/self/mountinfo': '1 0 0:1 / /limits rw - ' + (
            'cgroup2 cgroup rw\n' if version == 2 else 'cgroup cgroup rw,cpu,cpuacct\n'),
        '/limits/app/cpu.max': 'max 100000', '/limits/cpu.max': '150000 100000',
        '/limits/app/cpu.cfs_quota_us': '-1', '/limits/app/cpu.cfs_period_us': '100000',
        '/limits/cpu.cfs_quota_us': '150000', '/limits/cpu.cfs_period_us': '100000',
    }
    monkeypatch.setattr(resources.environment, '_read', lambda path: files.get(str(path), ''))
    assert resources.cpu_quota() == 1.5
    monkeypatch.setattr(resources.environment, 'execution_environment', lambda **kw: {
        'visible_cpus': 10, 'findings': [], 'memory_bytes': {}})
    snapshot = resources.capacity('.', '.')
    assert snapshot['cpu_quota'] == 1.5 and snapshot['visible_cpus'] == 10
    assert snapshot['findings'][0]['code'] == 'AFM-PERF-CPU-QUOTA'
    assert snapshot['available_memory_ceiling_bytes'] is None
    assert resources.memory_limits()['cgroups'] == []


@pytest.mark.parametrize('version', [1, 2])
def test_namespaced_memory_limit_and_zero_remaining(monkeypatch, version):
    files = {'/proc/self/cgroup': ('0::/\n' if version == 2 else '5:memory:/\n'),
        '/proc/self/mountinfo': ('1 0 0:1 /host/container /limits rw - cgroup2 cgroup rw\n' if version == 2 else
                               '1 0 0:1 /host/container /limits rw - cgroup cgroup rw,memory\n'),
        '/limits/memory.max': '0', '/limits/memory.current': '10',
        '/limits/memory.limit_in_bytes': '0', '/limits/memory.usage_in_bytes': '10'}
    monkeypatch.setattr(resources.environment, '_read', lambda p: files.get(str(p), ''))
    report = resources.memory_limits()['cgroups']
    assert len(report) == 1 and report[0]['remaining_bytes'] == 0


def test_frame_declarations_must_agree_across_ranks():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip('requires multiple ranks')
    m,u = model()
    with pytest.raises(RuntimeError, match='differs across MPI ranks'):
        diagnostics.resource_budget(m, fields=(u,), frames=1+MPI.COMM_WORLD.rank)


def test_budget_target_must_be_on_the_model_mesh():
    m,_ = model()
    other = mesh.rectangle((0.,0.), (1.,1.), (4,2), comm=MPI.COMM_WORLD)
    target = fields.displacement(other)
    with pytest.raises((ValueError, RuntimeError), match='target must belong'):
        diagnostics.resource_budget(m, target=target)
