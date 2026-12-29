# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare an auditable synthetic T4 test. Only --run allocates a VM."""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE_FILES = ("verify_gpu_scale.py", "j2.py", "nonlinear_verification.py",
               "history_verification.py", "maxwell.py")
SWEEPS = {
    "wave": ([128, 432, 1024, 2000, 3456, 8192], ["graph"]),
    "implicit": ([12, 96, 324, 768, 1500, 2592], ["solve_only", "combined"]),
    "linear": ([216, 512, 1000, 1728, 2744, 4096], ["solve_only"]),
}


def free_slot(usage):
    # Fail closed on a changed CLI format, a paid balance or another VM.
    return usage.splitlines() == [
        "Current balance: 0.00 compute units",
        "Usage rate: 0.00/hr",
        "Active assignments: 0",
    ]


def prepare(revision, archive, files, *, implicit_only=False, candidate_only=False, scale=False, pde=False,
            dispatch_only=False, learn=False, extended=False):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Supply a full public commit ID.")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    overlays = {}
    for name in files:
        if not re.fullmatch(r"src/agentfem/(?:[a-zA-Z_0-9]+/)*[a-zA-Z_0-9]+\.py", name):
            raise ValueError("Only explicitly named AgentFEM Python operators can be compared.")
        path = ROOT / name
        if path.resolve() != path:
            raise ValueError("No symlinks in the comparison.")
        exists = subprocess.check_output(["git", "ls-tree", revision, "--", name], cwd=ROOT)
        old = subprocess.check_output(["git", "show", revision + ":" + name], cwd=ROOT) if exists else None
        source = path.read_bytes()
        if source == old:
            raise ValueError(f"Unchanged comparison source: {name}")
        compile(source, name, "exec")
        overlays[name] = (
            hashlib.sha256(old).hexdigest() if old is not None else None,
            base64.b64encode(zlib.compress(source)).decode(),
        )
    setup = dict(revision=revision, digest=digest, overlays=overlays)
    if extended:
        if not learn:
            raise ValueError("Use --learn with --extended.")
        setup["extended"] = True
    if learn:
        if not dispatch_only:
            raise ValueError("Use --dispatch-only with --learn.")
        setup["learn"] = True
    if dispatch_only:
        if implicit_only or scale or pde:
            raise ValueError("The dispatch-only check is independent of PDE, implicit and scale sweeps.")
        setup["dispatch_only"] = True
    if candidate_only:
        if not overlays:
            raise ValueError(
                "Candidate-only qualification requires at least one comparison source."
            )
        setup["candidate_only"] = True
    if implicit_only:
        setup["implicit_only"] = True
    restart = HERE.joinpath("verify_gpu_restart.py").read_text(encoding="utf-8")
    compile(restart, "verify_gpu_restart.py", "exec")
    header = "JOB = " + repr(setup) + "\nRESTART = " + repr(restart) + "\n"
    if pde or dispatch_only:
        transient = HERE.joinpath("verify_gpu_transient.py").read_bytes()
        compile(transient, "verify_gpu_transient.py", "exec")
        header += "PDE = " + repr(base64.b64encode(zlib.compress(transient)).decode()) + "\n"
    if scale:
        if implicit_only:
            raise ValueError("The scale sweep requires both implicit and explicit controls.")
        controls = {}
        for name in SCALE_FILES:
            data = (HERE / name).read_bytes()
            compile(data, name, "exec")
            controls[name] = base64.b64encode(zlib.compress(data)).decode()
        header += "SCALE = " + repr(controls) + "\n"
    script = header + HERE.joinpath("_colab_worker.py").read_text(encoding="utf-8")
    compile(script, "<T4 qualification>", "exec")
    return script


def _check_wave(wave):
    """Only accept a complete, measured CPU/eager/graph comparison."""
    sizes = [row["cells"] for row in wave["rows"]]
    if (
        wave["device"] != "cuda"
        or (wave["increments"], wave["save_every"]) != (128, 64)
        or sizes != [128, 8192]
    ):
        raise ValueError("Missing wave comparison.")
    for row in wave["rows"]:
        if set(row["runs"]) != {"ordinary", "resident", "eager", "cuda"}:
            raise ValueError("Missing wave control.")
        for mode, samples in row["runs"].items():
            if len(samples) != 4 or not all(
                s["verified"] and 0 < s["wall_ms"] < math.inf for s in samples
            ):
                raise ValueError("Incomplete wave measurements.")
            if row["median_ms"][mode] != median(s["wall_ms"] for s in samples[1:]):
                raise ValueError("Invalid wave timing.")
            if mode == "ordinary":
                continue
            for sample in samples:
                execution = sample["execution"]
                if (
                    execution["executed_device"] != ("cpu" if mode == "resident" else "cuda")
                    or execution["completed"] != wave["increments"]
                    or execution["elements"] != row["cells"]
                    or bool(execution["measurements"]["graph_windows"]) != (mode == "cuda")
                ):
                    raise ValueError("Wave execution differs from requested backend.")


def _check_pde(rows):
    sizes = dict(euler=1, newmark=3, generalized_alpha=3, coupled=2, fourth=2, wave=3, exchange=3, stokes=2)
    if rows.keys() != sizes.keys():
        raise ValueError("Incomplete PDE set.")
    for name, row in rows.items():
        stats = row["sparse"]
        errors = row["max_abs"]
        if (len(errors) != sizes[name] or not all(0 <= x < 1.e-7 for x in errors)
                or not 0 < stats["plans"] == stats["frees"] <= stats["factorizations"]
                or not 0 <= stats["max_backward_error"] <= 1.e-9
                or not stats["solves"] - stats["refinements"] >= stats["factorizations"]
                or not stats["rhs_bytes"] == stats["result_bytes"] > 0):
            raise ValueError(f"Invalid PDE evidence for {name}.")
        if name == "exchange" and (stats["plans"] < 3 or stats["solves"] < 5):
            raise ValueError("Missing rejected and resumed nonlinear solves.")
        if name == "wave" and stats["solves"] - stats["refinements"] != 17:
            raise ValueError("Missing initial acceleration or wave increments.")
        if name in ("euler", "newmark", "generalized_alpha") and (
                stats["plans"], stats["factorizations"], stats["numeric_reuses"],
                stats["solves"] - stats["refinements"]) != (1, 4, 4, 8):
            raise ValueError(f"Unexpected refresh or reuse for {name}.")


def _check_backend(sample, wave, native_windows):
    actual, calls = sample["actual"], sample["calls"]
    if (type(calls) is not int or calls < 0 or sample["selected"] != ("gpu" if calls else "cpu")
            or type(sample["auto_ms"]) not in (float, int) or not 0 < sample["auto_ms"] < math.inf):
        raise ValueError("Inconsistent device execution.")
    if wave:
        # Each captured 64-increment window has three real warm-up increments.
        captures = 2 if calls else 0
        if (actual["device"] != ("cuda" if calls else "cpu") or actual["completed"] != 128
                or actual["windows"] != 2 or actual["rejected"] != 0
                or actual["graph_windows"] != captures or actual["captures"] != captures
                or (calls and calls + 3 * captures != actual["completed"])):
            raise ValueError("Incomplete explicit graph execution.")
        return
    if calls:
        valid = calls == 1 and actual["solver"] == "nvidia_cudss_direct"
    elif native_windows:
        valid = actual["solver"] in {"scipy_sparse_direct", "mumps_direct"} and actual.get("backend") != "petsc"
    else:
        valid = actual["solver"] == "linear_solve_info" and actual["backend"] == "petsc"
    if (not valid or actual["plans"] != calls or actual["frees"] != actual["plans"]
            or not 0 <= actual["backward_error"] <= 1.e-9):
        raise ValueError("Inconsistent sparse solve or plan lifetime.")


def _check_history(history, wave, native_windows, *, extended=False):
    # Reconstruct the decision independently from actual executions.
    order = ("cpu", "cpu", "gpu", "gpu", "gpu", "cpu", "cpu", "gpu")
    times = {"cpu": [], "gpu": []}
    if len(history) >= 3 and history[2]["reason"] == "cold_start_budget":
        skipped = history[2]
        if not extended:
            _check_backend(skipped, wave, native_windows)
        if (skipped["selected"] != "cpu" or skipped["calls"] != 0 or skipped["index"] != 2
                or skipped["observation"] is not None or not 0 < skipped["auto_ms"] < math.inf
                or not 0 < skipped.get("qualification_probe_ms", 0) < math.inf
                or not 0 < history[1]["observation"]["elapsed_ms"] < 125):
            raise ValueError("Unconfirmed cold-start decision.")
        history = history[:2] + history[3:]
    if not 5 <= len(history) <= 9:
        raise ValueError("Missing ordinary Step observations.")
    for index, sample in enumerate(history):
        if extended:
            calls = sample["calls"]
            if (type(calls) is not int or calls < 0 or sample["selected"] != ("gpu" if calls else "cpu")
                    or not 0 < sample["auto_ms"] < math.inf):
                raise ValueError("Missing real execution of the selected backend.")
        else:
            _check_backend(sample, wave, native_windows)
        if sample["index"] != index:
            raise ValueError("Observation counter did not advance.")
        device, observed = sample["selected"], sample["observation"]
        if times["gpu"] and max(times["gpu"]) * 1.05 >= min(times["cpu"]):
            if (index != len(history)-1 or observed or device != "cpu"
                    or sample["reason"] != "no_stable_gain"):
                raise ValueError("Failed to stop learning when timing intervals overlap.")
            return
        if index == len(order):
            if (device == "cpu" and not observed and sample["reason"] == "less_free_memory"
                    and sample["free_before_auto"] < min(s["free_before_auto"] for s in history[:-1]
                                                         if s["selected"] == "gpu")):
                return
            if (device != "gpu" or sample["reason"] != "verified_local_gain" or not observed
                    or not 0 < observed["elapsed_ms"] < math.inf
                    or observed["status"] != ("confirmed" if observed["elapsed_ms"] * 1.05 < min(times["cpu"])
                                              else "slow")):
                raise ValueError("Missing confirmed GPU execution.")
            return
        if (not observed or observed["status"] != "recorded" or device != order[index]
                or sample["reason"] != ("observing_gpu" if device == "gpu" else "uncalibrated")
                or type(observed["elapsed_ms"]) not in (float, int) or not 0 < observed["elapsed_ms"] < math.inf):
            raise ValueError("Missing, invalid or unexpected learning sample.")
        if index not in (0, 2):
            times[device].append(observed["elapsed_ms"])
    raise ValueError("Missing independent decision after learning.")


def _check_extended(rows):
    if [r["name"] for r in rows] != ["newton", "mixed", "material", "contact", "scalar"]:
        raise ValueError("Incomplete nonlinear, material, contact or PDE controls.")
    for row in rows:
        if row["values"] <= 0 or not 0 <= row["max_abs"] <= 1.e-8:
            raise ValueError("Unqualified field comparison.")
        _check_history(row["history"], False, False, extended=True)
    if rows[-1]["changed_load"] not in ("uncalibrated", "similar_cpu_gain"):
        raise ValueError("A different load requires a new reference.")


def _check_dispatch(rows, *, learn=False, native_windows=False):
    if ([(r["dofs"], r["operation"]) for r in rows] !=
            [(192, "sparse_solve"), (6591, "sparse_solve"), (14739, "sparse_solve"), (14739, "resident_dynamics")]):
        raise ValueError("Missing compute size control.")
    for row in rows:
        wave = row["operation"] == "resident_dynamics"
        errors = row["max_vs_cpu"]
        if (set(errors) != {"displacement", "reaction", "stress" if wave else "energy"}
                or not all(0 <= v <= 2.e-9 for v in errors.values()) or not 0 <= row["max_error"] < 1.e-11
                or row["checked"] != (len(row["history"]) if learn else 9)):
            raise ValueError("Missing or inconsistent CPU field comparison.")
        if learn:
            _check_history(row["history"], wave, native_windows)
            continue
        _check_backend(row, wave, native_windows)
        cpu, gpu = row["cpu_ms"], row["gpu_ms"]
        if (not len(cpu) == len(gpu) == 3
                or not all(type(v) in (int, float) and 0 < v < math.inf for v in cpu + gpu)):
            raise ValueError("Invalid compute timings or numerical evidence.")
        gain = max(gpu) * 1.05 < min(cpu)
        if ((row["selected"] == "gpu" and (not gain or row["reason"] != "verified_local_gain"))
                or (row["selected"] == "cpu" and row["reason"] != ("less_free_memory" if gain else "no_stable_gain"))):
            raise ValueError("Invalid automatic device decision.")


def check_windows(report):
    """Check a hardware receipt without loading any GPU libraries on the reviewer."""
    host, env = report["windows"], report["environment"]
    gpu, forms = host["gpu"], host["forms"]
    if (host["system"] != "Windows" or host["target"] != "win-amd64" or host["under_wsl"] is not False
            or host["petsc"] is not False or not host["build"]
            or not re.fullmatch("[a-f0-9]{64}", host["learner_sha256"])
            or not all(type(forms[k]) is int and forms[k] > 0 for k in ("kernels", "modules"))
            or gpu["status"] != "visible" or not env["cuda"] or not env["device"]
            or gpu["name"] != env["device"] or not 0 < gpu["free_bytes"] <= gpu["total_bytes"]):
        raise ValueError("Missing native Windows x64 CUDA evidence.")
    _check_dispatch(report["dispatch"], learn=True, native_windows=True)


def check_results(report, job):
    required = {"base", "candidate"} if job["files"] else {"base"}
    if job.get("candidate_only"):
        required = {"candidate"}
    if report["job"] != job or set(report["runs"]) != required:
        raise ValueError("Run and requested sources differ.")
    baseline = report["runs"]["candidate" if job.get("candidate_only") else "base"]
    for run in report["runs"].values():
        if job.get("dispatch_only"):
            if "T4" not in run["environment"]["device"] or not run["environment"]["cuda"]:
                raise ValueError("Missing T4 environment for dispatch.")
            if job.get("extended"):
                _check_extended(run["dispatch"])
                _check_dispatch(run["anchors"], learn=True)
            else:
                _check_dispatch(run["dispatch"], learn=job.get("learn", False))
            continue
        if "pde_sha256" in job:
            _check_pde(run["pde"])
            if "dispatch" in run or (run is report["runs"].get("candidate")
                                     and "src/agentfem/_compute_policy.py" in job["files"]):
                _check_dispatch(run["dispatch"])
        if "restart_sha256" in job:
            for law in ("linear", "table"):
                for stage in ("write", "read"):
                    record = run["restart"][stage][law]
                    if (
                        record["device"] != "cuda"
                        or record["stage"] != stage
                        or not 0 < record["plans"] == record["frees"] <= record["solves"]
                        or (
                            stage == "read"
                            and set(record["max_abs"]) != {"U", "RF", "S", "PE", "PEEQ", "energy"}
                        )
                    ):
                        raise ValueError("Missing fresh-process CUDA restart evidence.")
        implicit = run["implicit"]
        if implicit["nvidia_verified"] is not True or implicit["environment"]["gpu"] != "Tesla T4":
            raise ValueError("CUDA verification missing.")
        for key in ("j2", "j2_table"):
            case = implicit[key]
            checks = case["checks"]["combined"]
            stats = checks["cudss"]
            corrections = sum(checks["iterations"]) + checks["rejected_iterations"]
            if (
                case["increments"] != 8
                or len(checks["iterations"]) != case["increments"]
                or not checks["rejected_iterations"]
                or not case["rollback"]
                or checks["integration_device"] != "cuda"
                or checks["algebra"] != "nvmath.sparse.advanced.DirectSolver"
                or not 0 < stats["plans"] == stats["frees"] <= stats["factorizations"]
                or stats["solves"] - stats["refinements"] != corrections
                or stats["factorizations"] + stats["numeric_reuses"] != corrections
            ):
                raise ValueError("Missing nonlinear accelerator evidence.")
            expected = baseline["implicit"][key]["checks"]["combined"]
            for field in ("iterations", "rejected_iterations"):
                if checks[field] != expected[field]:
                    raise ValueError(f"Nonlinear control flow changed: {key}/{field}")
            for field in ("right_reaction_N", "internal_energy_J"):
                if len(checks[field]) != case["increments"] or not all(
                    math.isclose(
                        a, b, rel_tol=1.0e-10, abs_tol=1.0e-7 if field.endswith("_N") else 1.0e-10
                    )
                    for a, b in zip(checks[field], expected[field], strict=True)
                ):
                    raise ValueError(f"Nonlinear history changed: {key}/{field}")
        if job.get("implicit_only"):
            continue
        project = run["project"]
        if (
            project["execution"]["device"] != "cuda"
            or not project["execution"]["capture"]
            or (project["steps"], project["interrupted_after"]) != (24, 13)
            or set(project["cases"]) != {"elastic_hex8", "j2_tet4", "impact_hex8"}
        ):
            raise ValueError("Missing explicit accelerator evidence.")
        _check_wave(run["wave"])
        for name, case in project["cases"].items():
            expected = baseline["project"]["cases"][name]["physics"]
            if (
                not case["restart_exact"]
                or not case["measurements"]["graph_windows"]
                or case["physics"].keys() != expected.keys()
                or any(
                    not math.isclose(case["physics"][k], v, rel_tol=1.0e-10, abs_tol=1.0e-12)
                    for k, v in expected.items()
                )
            ):
                raise ValueError(f"Explicit control changed: {name}")
    return report


def _decode(output, marker):
    parts = [line[len(marker) :] for line in output.splitlines() if line.startswith(marker)]
    if not parts or len(parts[-1]) != 64:
        raise ValueError("Incomplete Colab output.")
    raw = zlib.decompress(base64.b64decode("".join(parts[:-1]), validate=True))
    if hashlib.sha256(raw).hexdigest() != parts[-1]:
        raise ValueError("Colab report digest mismatch.")
    return json.loads(raw)


def receipt(output, job):
    return check_results(_decode(output, "AFM_OUT "), job)


def _brackets(rows, mode):
    """Keep all observed reversals. Never extrapolate a hardware threshold."""
    decisive = []
    for row in rows:
        cpu, other = (row["runs"][k] for k in ("cpu", mode))
        if len(cpu) != 7 or len(other) != 7 or not all(
            0 < s["wall_ms"] < math.inf for s in cpu + other
        ):
            raise ValueError("Need one warm-up and six paired timings.")
        ratios = [a["wall_ms"] / b["wall_ms"] for a, b in zip(cpu[1:], other[1:], strict=True)]
        if min(ratios) > 1.05:
            decisive.append((row["cells"], mode))
        elif max(ratios) < 1 / 1.05:
            decisive.append((row["cells"], "cpu"))
    return [dict(cells=[a, b], winners=[m, n])
            for (a, m), (b, n) in zip(decisive, decisive[1:]) if m != n]


def check_scale(data, report, name):
    sources = {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in SCALE_FILES}
    if (data["job"] != report["job"] or data["wheel"] != report["wheel"]
            or data["controls"] != sources):
        raise ValueError("Measurement and acceptance sources differ.")
    result = data["result"]
    env = result["environment"]
    rows = result[name]
    sizes, modes = SWEEPS[name]
    if (env["device"] != "cuda" or env["gpu"] != "Tesla T4" or result["repeats"] != 6
            or [r["cells"] for r in rows] != sizes):
        raise ValueError("Incomplete T4 scaling sweep.")
    if name == "implicit":
        paths = result["histories"]
        if len(paths) != 7 or any(
            x["increments"] != 8 or not 0 < x["sparse"]["plans"] == x["sparse"]["frees"]
            for x in paths.values()
        ):
            raise ValueError("Incomplete coupled material histories.")
    for row in rows:
        if set(row["runs"]) != {"cpu", *modes}:
            raise ValueError("Missing scaling control.")
        for mode, samples in row["runs"].items():
            for sample in samples:
                cuda = mode != "cpu"
                if name == "wave":
                    if sample["device"] != ("cuda" if cuda else "cpu") or bool(sample["graphs"]) != cuda:
                        raise ValueError("Wave graph was not executed as requested.")
                else:
                    stats = sample.get("sparse" if name == "implicit" else "cudss")
                    if cuda != bool(stats) or (stats and not (
                        stats["plans"] == stats["frees"] == 1 and stats["solves"] > 0
                    )):
                        raise ValueError("Sparse dispatch differs from requested backend.")
                    if name == "implicit" and (
                        sample["material"] != ("cuda" if mode == "combined" else "cpu")
                        or len(sample["iterations"]) != 8
                    ):
                        raise ValueError("Missing nonlinear material or increment evidence.")
    return {mode: _brackets(rows, mode) for mode in modes}


def execute(path, job):
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="30")
    check = subprocess.run(
        ["colab", "usage"], capture_output=True, env=env, text=True, stdin=subprocess.DEVNULL, timeout=90
    )
    if check.returncode or not free_slot(check.stdout.strip()):
        raise RuntimeError("Check 'colab usage' manually. Need a free, idle account. No VM requested.")
    with (
        path.with_suffix(".log").open("x", encoding="utf-8") as log,
        subprocess.Popen(
            ["colab", "run", "--gpu", "T4", "--timeout", "1200", str(path)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
        ) as run,
    ):
        for line in run.stdout:
            if line.startswith("AFM_"):
                log.write(line)
                log.flush()
                if not line.startswith(("AFM_OUT ", "AFM_STEP_", "AFM_SCALE_")):
                    print(line[:600], flush=True)
        if run.wait():
            raise RuntimeError("T4 job failed. Keep partial evidence separate from full acceptance.")
    return receipt(path.with_suffix(".log").read_text(encoding="utf-8"), job)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision", required=True)
    p.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="Local copy of codeload tar.gz for its digest",
    )
    p.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Include one operator file per flag",
    )
    p.add_argument("--output", type=Path, required=True, help="New evidence directory")
    p.add_argument("--run", action="store_true")
    p.add_argument(
        "--candidate-only",
        action="store_true",
        help="Keep CPU controls but skip the unmodified wheel comparison",
    )
    p.add_argument("--implicit-only", action="store_true", help="Skip the explicit controls")
    p.add_argument("--pde", action="store_true", help="Include 0.6.2 mixed and transient controls")
    p.add_argument("--dispatch-only", action="store_true", help="Only verify automatic CPU/CUDA scheduling")
    p.add_argument("--extended", action="store_true", help="Run the nonlinear, material, contact and PDE controls")
    p.add_argument("--learn", action="store_true", help="Observe repeated normal solves with no calibration")
    p.add_argument(
        "--scale",
        action="store_true",
        help="After qualification, measure mesh scaling on this VM",
    )
    args = p.parse_args()
    source = prepare(
        args.revision,
        args.archive,
        args.compare,
        implicit_only=args.implicit_only,
        candidate_only=args.candidate_only,
        scale=args.scale,
        pde=args.pde,
        dispatch_only=args.dispatch_only, learn=args.learn, extended=args.extended,
    )
    job = dict(
        revision=args.revision,
        restart_sha256=hashlib.sha256(
            HERE.joinpath("verify_gpu_restart.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
        digest=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        files={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in args.compare},
    )
    if args.implicit_only:
        job["implicit_only"] = True
    if args.dispatch_only:
        job["dispatch_only"] = True
    if args.learn:
        job["learn"] = True
    if args.extended:
        job["extended"] = True
    if args.pde or args.dispatch_only:
        job["pde_sha256"] = hashlib.sha256((HERE / "verify_gpu_transient.py").read_bytes()).hexdigest()
    if args.candidate_only:
        job["candidate_only"] = True
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "qualify.py"
    path.write_text(source, encoding="utf-8")
    print(json.dumps(job, indent=2), flush=True)
    if args.run:
        report = execute(path, job)
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if args.scale:
            log = path.with_suffix(".log").read_text(encoding="utf-8")
            for name in SWEEPS:
                data = _decode(log, "AFM_SCALE_" + name + " ")
                data["brackets"] = check_scale(data, report, name)
                (args.output / (name + ".json")).write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
