# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline controller tests. No hardware, credentials or network required."""

import base64
import hashlib
import io
import json
import subprocess
import zlib

import pytest

from validation.portability import run_colab_gpu as runner

IDLE = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"


def test_dispatch_receipt_requires_real_calls_and_stable_gain():
    rows = [
        dict(dofs=n, operation=kind, cpu_ms=[4.]*3, gpu_ms=[2.]*3, selected="gpu", checked=9,
             calls=1, reason="verified_local_gain", max_error=1.e-16, auto_ms=2.)
        for n, kind in ((192, "sparse_solve"), (6591, "sparse_solve"),
                        (14739, "sparse_solve"), (14739, "resident_dynamics"))
    ]
    for row in rows:
        row.update(actual=dict(solver="nvidia_cudss_direct", plans=1, frees=1, backward_error=1.e-16),
                   max_vs_cpu=dict(displacement=0., reaction=0., energy=0.))
    rows[0].update(selected="cpu", calls=0, reason="no_stable_gain", gpu_ms=[4.]*3,
                   actual=dict(solver="linear_solve_info", backend="petsc", plans=0, frees=0, backward_error=0.))
    graph = dict(device="cuda", completed=128, windows=2, graph_windows=2, rejected=0, captures=2)
    rows[-1].update(actual=graph, calls=122, max_vs_cpu=dict(displacement=0., reaction=0., stress=0.))
    runner._check_dispatch(rows)
    for change in (dict(calls=0), dict(checked=8), dict(max_error=float("nan")),
                   dict(calls=121), dict(actual=graph | {"device": "cpu"}), dict(actual=graph | {"completed": 127}),
                   dict(actual=graph | {"rejected": 1}), dict(max_vs_cpu={}), dict(auto_ms=True),
                   dict(gpu_ms=[1., 2., 3.9]), dict(operation="other")):
        with pytest.raises(ValueError):
            runner._check_dispatch([*rows[:-1], rows[-1] | change])
    for bad in ({"frees": 0}, {"solver": "linear_solve_info"}, {"backward_error": 1.}):
        with pytest.raises(ValueError, match="sparse"):
            runner._check_dispatch([rows[0], rows[1] | {"actual": rows[1]["actual"] | bad}, *rows[2:]])
    job = dict(dispatch_only=True, files={})
    base = dict(environment=dict(device="Tesla T4", cuda="13.0"), dispatch=rows)
    report = dict(job=job, runs=dict(base=base))
    assert runner.receipt(wire(report), job) == report
    base["environment"]["device"] = "cpu"
    with pytest.raises(ValueError, match="T4"):
        runner.receipt(wire(report), job)


def test_focused_dispatch_job_excludes_other_controls(tmp_path):
    archive = tmp_path / "public"
    archive.write_bytes(b"archive")
    source = runner.prepare("a" * 40, archive, [], dispatch_only=True)
    assert "'dispatch_only': True" in source and "PDE = " in source and "SCALE = " not in source
    assert "'learn': True" in runner.prepare("a" * 40, archive, [], dispatch_only=True, learn=True)
    with pytest.raises(ValueError, match="dispatch-only"):
        runner.prepare("a" * 40, archive, [], learn=True)
    with pytest.raises(ValueError, match="learn"):
        runner.prepare("a" * 40, archive, [], dispatch_only=True, extended=True)
    source = runner.prepare("a" * 40, archive, [], dispatch_only=True, learn=True, extended=True)
    assert "'extended': True" in source and 'cmd.append("--extended")' in source
    for name in ("scale", "implicit_only", "pde"):
        with pytest.raises(ValueError, match="dispatch-only"):
            runner.prepare("a" * 40, archive, [], dispatch_only=True, **{name: True})


def _ordinary_run(n, *, wave=False, gain=True):
    history = []
    for i, gpu in enumerate([False, False, True, True, True, False, False, True, True] if gain
                            else [False, False, True, True, False]):
        if wave:
            actual = dict(device="cuda" if gpu else "cpu", completed=128, windows=2, rejected=0,
                          graph_windows=int(gpu)*2, captures=int(gpu)*2)
        else:
            actual = dict(solver="nvidia_cudss_direct" if gpu else "scipy_sparse_direct",
                          plans=int(gpu), frees=int(gpu), backward_error=1.e-16)
        last = i == (8 if gain else 4)
        reason = ("verified_local_gain" if gain else "no_stable_gain") if last else (
            "observing_gpu" if gpu else "uncalibrated")
        obs = None if last and not gain else dict(status="confirmed" if last else "recorded",
                                                  elapsed_ms=1. if gpu and gain else 4.)
        history.append(dict(index=i, actual=actual, selected="gpu" if gpu else "cpu", calls=(122 if wave else 1)*gpu,
                            observation=obs, reason=reason, auto_ms=5., free_before_auto=1000))
    keys = {"displacement", "reaction", "stress" if wave else "energy"}
    return dict(history=history, checked=len(history), max_error=0., max_vs_cpu=dict.fromkeys(keys, 0.), dofs=n,
                operation="resident_dynamics" if wave else "sparse_solve")


def test_extended_history_requires_fields_calls_and_independent_load():
    rows = [dict(name=n, history=_ordinary_run(1, gain=False)["history"], values=24, max_abs=0.)
            for n in ("newton", "mixed", "material", "contact", "scalar")]
    rows[-1]["changed_load"] = "similar_cpu_gain"
    runner._check_extended(rows)
    for patch in (dict(max_abs=float("nan")), dict(changed_load="verified_local_gain"), dict(values=0)):
        with pytest.raises(ValueError):
            runner._check_extended(rows[:-1]+[rows[-1] | patch])
    rows[2]["history"][2]["calls"] = 0
    with pytest.raises(ValueError, match="execution"):
        runner._check_extended(rows)


def test_cold_deferral_never_counts_as_a_device_trial():
    history = _ordinary_run(1, gain=False)["history"]
    skipped = dict(index=2, selected="cpu", reason="cold_start_budget", calls=0, observation=None,
                   auto_ms=4., qualification_probe_ms=850.)
    runner._check_history(history[:2]+[skipped]+history[2:], False, False, extended=True)
    for patch in (dict(selected="gpu"), dict(calls=1), dict(qualification_probe_ms=0.)):
        with pytest.raises(ValueError, match="cold-start"):
            runner._check_history(history[:2]+[skipped | patch]+history[2:], False, False, extended=True)


def test_native_windows_report_requires_native_cpu_cuda_and_all_observed_steps():
    host = dict(system="Windows", build="test", target="win-amd64", petsc=False, under_wsl=False,
                forms=dict(modules=1, kernels=1), learner_sha256="1"*64,
                gpu=dict(name="mock", status="visible", free_bytes=1000, total_bytes=2000))
    rows = [_ordinary_run(192, gain=False), _ordinary_run(6591),
            _ordinary_run(14739), _ordinary_run(14739, wave=True)]
    report = dict(windows=host, environment=dict(device="mock", cuda="test"), dispatch=rows)
    runner.check_windows(report)
    for change in (dict(under_wsl=True), dict(system="Linux"), dict(target="win32"),
                   dict(petsc=True), dict(forms=dict(modules=0, kernels=1))):
        with pytest.raises(ValueError):
            runner.check_windows(report | dict(windows=host | change))
    for idx, i, change in (
        (0, 0, dict(actual=dict(solver="linear_solve_info", backend="petsc"))),
        (0, 2, dict(calls=0)), (1, 3, dict(observation=None)), (1, 4, dict(index=3)),
        (2, 5, dict(observation=dict(status="recorded", elapsed_ms=.5))),
        (2, 8, dict(reason="requested")), (3, 4, dict(calls=121)),
    ):
        history = rows[idx]["history"]
        modified = [*history[:i], history[i] | change, *history[i+1:]]
        with pytest.raises(ValueError):
            runner.check_windows(report | dict(dispatch=[*rows[:idx], rows[idx] | dict(history=modified), *rows[idx+1:]]))


@pytest.mark.parametrize(
    "reply",
    [
        "",
        IDLE.replace("0.00 compute", "1.00 compute"),
        IDLE.replace("0.00/hr", "1.32/hr"),
        IDLE.replace("assignments: 0", "assignments: 1"),
        IDLE + "\nFuture format",
    ],
)
def test_colab_preflight_never_reserves_on_ambiguous_or_busy_account(reply, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, reply))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("VM request"))
    with pytest.raises(RuntimeError, match="No VM requested"):
        runner.execute(None, {})


def test_preview_contains_only_digest_without_opt_in_and_rejects_external_files(tmp_path):
    archive = tmp_path / "example"
    archive.write_bytes(b"sentinel-test-private-data")
    revision = "a" * 40
    preview = runner.prepare(revision, archive, [])
    assert revision in preview and hashlib.sha256(archive.read_bytes()).hexdigest() in preview
    assert archive.read_text() not in preview
    with pytest.raises(ValueError, match="comparison source"):
        runner.prepare(revision, archive, [], candidate_only=True)
    for path in ("case.py", "/absolute.py", "src/agentfem/../../test.py", "src/agentfem/data.csv"):
        with pytest.raises(ValueError, match="explicitly named"):
            runner.prepare(revision, archive, [path])


def wire(report):
    data = json.dumps(report, allow_nan=False).encode()
    encoded = base64.b64encode(zlib.compress(data)).decode()
    return f"AFM_OUT {encoded[:16]}\nAFM_OUT {encoded[16:]}\nAFM_OUT {hashlib.sha256(data).hexdigest()}\n"


def test_scale_does_not_extrapolate_a_break_even_or_count_the_first_run(tmp_path):
    archive = tmp_path / "public"
    archive.write_bytes(b"archive")
    source = runner.prepare("a" * 40, archive, [], scale=True)
    assert "SCALE = " in source
    with pytest.raises(ValueError, match="both implicit and explicit"):
        runner.prepare("a" * 40, archive, [], scale=True, implicit_only=True)

    def row(n, times):
        return dict(cells=n, runs=dict(cpu=[dict(wall_ms=10)] * 7,
                                      graph=[dict(wall_ms=t) for t in [1000, *times]]))
    rows = [row(1, [12]*6), row(2, [8, 9.9, 8, 8, 8, 8]), row(3, [8]*6), row(4, [11]*6)]
    assert not runner._brackets(rows[:2], "graph")
    assert runner._brackets(rows, "graph") == [
        dict(cells=[1, 3], winners=["cpu", "graph"]),
        dict(cells=[3, 4], winners=["graph", "cpu"]),
    ]
    rows[0]["runs"]["graph"].pop()
    with pytest.raises(ValueError, match="six paired"):
        runner._brackets(rows, "graph")


def test_scale_binds_codes_and_measured_dispatch():
    sample = dict(device="cpu", wall_ms=2., graphs=0)
    rows = [dict(cells=cells, runs=dict(cpu=[sample]*7,
                 graph=[dict(sample, device="cuda", graphs=2, wall_ms=1.) for _ in range(7)]))
            for cells in runner.SWEEPS["wave"][0]]
    report = dict(job={}, wheel="wheel")
    result = dict(environment=dict(device="cuda", gpu="Tesla T4"), repeats=6, wave=rows)
    digests = {k: hashlib.sha256((runner.HERE / k).read_bytes()).hexdigest()
               for k in runner.SCALE_FILES}
    data = dict(**report, result=result, controls=digests)
    assert runner.check_scale(data, report, "wave") == {"graph": []}
    with pytest.raises(ValueError, match="sources"):
        runner.check_scale(dict(data, controls={}), report, "wave")
    rows[1]["runs"]["graph"][3]["graphs"] = 0
    with pytest.raises(ValueError, match="graph"):
        runner.check_scale(data, report, "wave")


@pytest.fixture
def report():
    job = dict(files={}, revision="a" * 40, digest="0" * 64)
    combined = dict(
        integration_device="cuda",
        algebra="nvmath.sparse.advanced.DirectSolver",
        iterations=[2, 1, 5, 3, 1, 5, 1, 1],
        rejected_iterations=5,
        right_reaction_N=list(range(8)),
        internal_energy_J=list(range(8)),
        cudss=dict(solves=24, plans=3, frees=3, factorizations=23, numeric_reuses=1, refinements=0),
    )
    cycle = dict(checks=dict(combined=combined), increments=8, rollback="rejected")
    case = dict(physics=dict(force=1.0), measurements=dict(graph_windows=3), restart_exact=True)
    rows = []
    for cells in [128, 8192]:
        runs = {}
        for mode in ("ordinary", "resident", "eager", "cuda"):
            execution = dict(
                executed_device="cpu" if mode == "resident" else "cuda",
                completed=128,
                elements=cells,
                measurements=dict(graph_windows=2 if mode == "cuda" else 0),
            )
            runs[mode] = [dict(verified=True, wall_ms=i, execution=execution) for i in (10, 1, 2, 3)]
        rows.append(dict(cells=cells, runs=runs, median_ms=dict.fromkeys(runs, 2)))
    run = dict(
        implicit=dict(nvidia_verified=True, environment=dict(gpu="Tesla T4"), j2=cycle, j2_table=cycle),
        wave=dict(device="cuda", increments=128, save_every=64, rows=rows),
        project=dict(
            steps=24,
            interrupted_after=13,
            execution=dict(device="cuda", capture=True),
            cases=dict(elastic_hex8=case, j2_tet4=case, impact_hex8=case),
        ),
    )
    return dict(job=job, runs=dict(base=run))


def test_colab_receipt_rejects_truncation_changes_and_cpu_fallback(report):
    job = report["job"]
    run = report["runs"]["base"]
    raw = wire(report)
    assert runner.receipt(raw, job) == report and runner.free_slot(IDLE)
    with pytest.raises(ValueError, match="Incomplete"):
        runner.receipt(raw[:-2], job)
    with pytest.raises(ValueError, match="digest"):
        runner.receipt(raw[:-65] + "1" * 64, job)
    with pytest.raises(ValueError, match="sources"):
        runner.receipt(raw, dict(job, revision="b" * 40))
    pair = json.loads(json.dumps(report))
    pair["job"]["files"] = {"a.py": "modified"}
    pair["runs"]["candidate"] = json.loads(json.dumps(run))
    pair["runs"]["candidate"]["implicit"]["j2"]["checks"]["combined"]["right_reaction_N"][2] += 0.01
    with pytest.raises(ValueError, match="history changed"):
        runner.receipt(wire(pair), pair["job"])
    run["implicit"]["j2"]["checks"]["combined"]["integration_device"] = "cpu"
    with pytest.raises(ValueError, match="nonlinear"):
        runner.receipt(wire(report), job)


def test_joint_pde_checks_require_reassembly_recovery_and_fresh_numerics(report, tmp_path):
    archive = tmp_path / "archive"
    archive.write_bytes(b"public revision")
    assert "PDE = " in runner.prepare("a" * 40, archive, [], pde=True)
    job = report["job"]
    job["pde_sha256"] = "b" * 64
    rows = {}
    for name, components in dict(euler=1, newmark=3, generalized_alpha=3, coupled=2,
                                  fourth=2, wave=3, exchange=3, stokes=2).items():
        plans = 3 if name == "exchange" else 1
        rows[name] = dict(max_abs=[0.] * components, sparse=dict(
            plans=plans, frees=plans, factorizations=4, numeric_reuses=4,
            rhs_bytes=8, result_bytes=8, max_backward_error=0.,
            solves=17 if name == "wave" else 8, refinements=0))
    report["runs"]["base"]["pde"] = rows
    runner.receipt(wire(report), job)
    for name, field, bad in (("wave", "solves", 16), ("exchange", "solves", 4),
                             ("euler", "numeric_reuses", 0), ("coupled", "plans", 0)):
        old = rows[name]["sparse"][field]
        rows[name]["sparse"][field] = bad
        with pytest.raises(ValueError):
            runner.receipt(wire(report), job)
        rows[name]["sparse"][field] = old
    del rows["stokes"]
    with pytest.raises(ValueError, match="Incomplete PDE"):
        runner.receipt(wire(report), job)


def test_wave_cannot_pass_with_eager_substitution_or_warmup_claimed_as_median(report):
    row = report["runs"]["base"]["wave"]["rows"][1]
    row["median_ms"]["cuda"] = 10
    with pytest.raises(ValueError, match="timing"):
        runner.receipt(wire(report), report["job"])
    row["median_ms"]["cuda"] = 2
    row["runs"]["cuda"] = row["runs"]["eager"]
    with pytest.raises(ValueError, match="backend"):
        runner.receipt(wire(report), report["job"])


def test_restart_requires_new_gpu_work_and_all_state_fields(report):
    report["job"]["restart_sha256"] = "b" * 64
    restart = report["runs"]["base"]["restart"] = {}
    for stage in ("write", "read"):
        restart[stage] = {
            law: dict(
                device="cuda",
                stage=stage,
                solves=7,
                plans=3,
                frees=3,
                max_abs=dict.fromkeys(("U", "RF", "S", "PE", "PEEQ", "energy"), 0.0)
                if stage == "read"
                else {},
            )
            for law in ("linear", "table")
        }
    assert runner.receipt(wire(report), report["job"]) == report
    reopened = restart["read"]["table"]
    reopened["plans"] = 0
    with pytest.raises(ValueError, match="restart"):
        runner.receipt(wire(report), report["job"])
    reopened["plans"] = 3
    del reopened["max_abs"]["PE"]
    with pytest.raises(ValueError, match="restart"):
        runner.receipt(wire(report), report["job"])


def test_candidate_retest_cannot_be_claimed_as_paired(report):
    report["job"]["files"] = {"operator.py": "modified"}
    report["runs"]["candidate"] = report["runs"].pop("base")
    with pytest.raises(ValueError, match="sources"):
        runner.receipt(wire(report), report["job"])
    report["job"]["candidate_only"] = True
    assert runner.receipt(wire(report), report["job"]) == report


@pytest.mark.parametrize("exit_code", [0, 1])
def test_single_invocation_and_exit_status_required_for_complete_receipt(
    report, tmp_path, monkeypatch, exit_code
):
    path = tmp_path / "qualify.py"
    calls = []

    def usage(cmd, **kwargs):
        assert cmd == ["colab", "usage"]
        return subprocess.CompletedProcess(cmd, 0, IDLE)

    class Invocation:
        def __init__(self, command, **kwargs):
            calls.append(command)
            assert kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
            self.stdout = io.StringIO("unrelated output\n" + wire(report))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stdout.close()

        def wait(self):
            return exit_code

    monkeypatch.setattr(subprocess, "run", usage)
    monkeypatch.setattr(subprocess, "Popen", Invocation)
    if exit_code:
        with pytest.raises(RuntimeError, match="job failed"):
            runner.execute(path, report["job"])
    else:
        assert runner.execute(path, report["job"]) == report
    assert calls == [["colab", "run", "--gpu", "T4", "--timeout", "1200", str(path)]]
    assert path.with_suffix(".log").read_text() == wire(report)
