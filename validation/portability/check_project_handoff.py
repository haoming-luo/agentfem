# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise installed, serial two-directory handoff; use a fresh scratch directory."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

import agentfem
from agentfem import _handoff as transfer
from agentfem.provenance import runtime_manifest
from agentfem.results import inspect_visualization, read_visualization_frame


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cli(root, *args, timeout=120):
    command = [sys.executable, "-I", "-X", "utf8", "-m", "agentfem.cli", *args]
    run = subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8", timeout=timeout)
    require(run.returncode == 0, run.stdout[-500:] + run.stderr[-500:])


def compare_outputs(baseline, returned, template):
    a, b = (json.loads(path.read_text(encoding="utf-8")) for path in (baseline, returned))
    for key in ("history_records", "quantity_records"):
        require(len(a[key]) == len(b[key]), "Changed number of measurements")
        for first, second in zip(a[key], b[key]):
            for name in ("name", "unit", "abscissa_name", "abscissa_unit", "abscissa"):
                require(first.get(name) == second.get(name), f"Changed {name}")
            values = "values" if key == "history_records" else "value"
            np.testing.assert_allclose(first[values], second[values], rtol=1e-12, atol=1e-12,
                                       equal_nan=False)
    if template == "heat-campaign":
        with np.load(baseline.parent / a["artifacts"]["dataset_arrays"]) as x, np.load(
                returned.parent / b["artifacts"]["dataset_arrays"]) as y:
            require(set(x.files) == set(y.files) == {"X", "Y"}, "Dataset schema mismatch")
            for key in x.files:
                require(len(x[key]) == 6, "Missing sample")
                np.testing.assert_allclose(x[key], y[key], rtol=1e-12, atol=1e-12, equal_nan=False)
        return {"samples": 6}

    role = "field_history" if template == "nonlinear-results" else "fields_xdmf"
    paths = (baseline.parent / a["artifacts"][role], returned.parent / b["artifacts"][role])
    left, right = map(inspect_visualization, paths)
    require(left["frame_count"] == right["frame_count"] and left["saved_times"] == right["saved_times"],
            "Missing frames or changed coordinates")
    errors = {}
    for frame in range(left["frame_count"]):
        first, second = (read_visualization_frame(path, frame=frame) for path in paths)
        np.testing.assert_array_equal(first.points, second.points)
        np.testing.assert_array_equal(first.cells, second.cells)
        np.testing.assert_array_equal(first.celltypes, second.celltypes)
        for association in ("point_data", "cell_data"):
            original, copy = getattr(first, association), getattr(second, association)
            require(set(original) == set(copy), "Field inventory mismatch")
            for name in original:
                np.testing.assert_allclose(original[name], copy[name], rtol=1e-12, atol=1e-12,
                                           equal_nan=False)
                key = association + "/" + name
                error = float(np.max(np.abs(original[name] - copy[name])))
                errors[key] = max(error, errors.get(key, 0.))
    return {"frames": left["frame_count"], "field_differences": errors,
            **(thermal_check(second) if template == "steady-heat" else {})}


def thermal_check(data):
    x, y = data.points[:, :2].T
    temperature = data.point_data["Temperature"].reshape(-1)
    flux = 100 / (1 / 45 + 1 / 25)
    error = float(np.max(np.abs(temperature - (400 - x * flux / 45))))
    require(error < 1e-8, "Unexpected wall temperature")
    # Coincident x values differ by roundoff after element coordinate mapping.
    columns = np.argsort(x).reshape(31, 7)
    xx = x[columns].mean(axis=1)
    np.testing.assert_allclose(x[columns], np.repeat(xx[:, None], 7, axis=1), rtol=0, atol=1e-12)
    yy = np.sort(y[columns], axis=1)
    np.testing.assert_allclose(yy, np.tile(np.linspace(0, 0.2, 7), (31, 1)), rtol=0, atol=1e-12)
    powers = []
    for i, j in [(0, 1), (-1, -2)]:
        boundary, inside = (temperature[columns[k][np.argsort(y[columns[k]])]] for k in (i, j))
        fluxes = -45 * (boundary - inside) / abs(xx[i] - xx[j])
        powers.append(float(np.sum(np.diff(yy[i]) * (fluxes[1:] + fluxes[:-1]) / 2)))
    np.testing.assert_allclose(powers, [-flux * 0.2, flux * 0.2], rtol=0, atol=1e-7)
    return {"max_error_K": error, "outward_power_W": powers}


def exercise(root, template, field):
    local = root / "本机 A"
    target = root / "计算 B"
    local.mkdir(parents=True)
    cli(local, "init", "sample", "--template", template)
    project = local / "sample"
    outputs = project / "outputs"
    requests = {"first": []}
    require(transfer.preview(project, target, requests)["new_runs"] == 1 and not target.exists(),
            "Preview created files or incorrectly reused a result")
    start = perf_counter()
    # Freeze a numerical target, not the identity of a read-only Python process.
    from agentfem.platforms import runtime_report
    runtime_report(initialize_numerics=True)
    lock = runtime_manifest()
    result = transfer.submit_batch(project, target, requests, max_new_runs=1, expected_runtime=lock)
    submit_seconds = perf_counter() - start
    receipt = result["first"]
    require(transfer.submit_batch(project, target, requests, max_new_runs=0,
                                  expected_runtime=lock) == result,
            "Lost submission reply caused another solve")
    cli(local, "run", "--project", str(project), "--json")
    latest = (outputs / "latest.json").read_bytes()
    baseline, = outputs.glob("*/result.json")
    copy = transfer.copy_files
    attempts = []

    def interrupt_once(origin, staging, names):
        if not attempts:
            largest = max(names - {"execution.json", "result.json"},
                          key=lambda name: (origin / name).stat().st_size)
            attempts.append(largest)
            copy(origin, staging, [largest])
            raise InterruptedError("interrupted")
        require(attempts[0] not in names, "Re-copied an unchanged payload")
        copy(origin, staging, names)

    with patch.object(transfer, "copy_files", side_effect=interrupt_once):
        try:
            transfer.fetch(target, receipt, outputs)
        except InterruptedError:
            require(not (outputs / receipt["run_id"]).exists(), "Partial result exposed")
        else:
            raise ValueError("Did not exercise transfer failure")
        start = perf_counter()
        returned = transfer.fetch(target, receipt, outputs)
        return_seconds = perf_counter() - start
    require(not list(outputs.glob(".transfer-*")), "Transfer scratch was retained")
    require(transfer.fetch(target, receipt, outputs) == returned, "Repeated download")
    summary = transfer.run(project, target, "first", max_new_runs=0, expected_runtime=lock)
    require(summary["run_id"] == receipt["run_id"] and not summary["missing_files"],
            "Retry did not select the intended run")
    summary_bytes = len(json.dumps(summary, ensure_ascii=False).encode("utf-8"))
    target.rename(root / "offline")
    require((outputs / "latest.json").read_bytes() == latest, "Overwrote latest")
    saved = returned / "result.json"
    record = json.loads(saved.read_text(encoding="utf-8"))
    actual = (record["performance"].get("solver") or {}).get("convergence", {})
    if template not in {"heat-campaign", "nonlinear-results"}:
        require(actual["converged"] and actual.get("backend") == "petsc" and actual.get("ksp_type"),
                f"Missing actual PETSc solve evidence: {actual}")
        require(summary["solver"]["ksp_type"] == actual["ksp_type"], "Lost solver identity")
    start = perf_counter()
    info = subprocess.run([sys.executable, "-I", "-X", "utf8", "-m", "agentfem.cli",
                           "inspect", str(saved), "--json"], check=True, capture_output=True, cwd=local)
    inspect_seconds = perf_counter() - start
    require(json.loads(info.stdout)["metadata"]["run"]["run_id"] == receipt["run_id"],
            "Inspect returned the wrong run")
    require(summary_bytes < len(info.stdout), "Summary is larger than full inspection")
    check = Path(__file__).with_name("check_returned_run.py")
    cli(local, "verify", str(saved), "--json")
    if template == "nonlinear-results":
        from agentfem.viewer import build_viewer
        app = build_viewer(saved, field="UMAG", association="point")
        app.state.ready()
        try:
            app.controller.on_server_ready()
            require(not app.state.error and app.state.legend_title == "UMAG",
                    f"Could not view returned history: {app.state.error}")
        finally:
            app.controller.on_server_exited()
    if field:
        subprocess.run([sys.executable, "-I", "-X", "utf8", str(check), str(saved),
                        "--case-sha256", transfer.inputs(project)["files"]["case.py"]["sha256"],
                        "--seal", record["provenance_seal"]["seal_id"], "--field", field],
                       check=True, timeout=120, cwd=local)
    return {"template": template, "run_id": receipt["run_id"], "solver": actual.get("kind"),
            "submit_s": submit_seconds, "return_s": return_seconds,
            "inspect_s": inspect_seconds, "inspect_bytes": len(info.stdout), "summary_bytes": summary_bytes,
            "recovered_bytes": (returned / attempts[0]).stat().st_size,
            "returned_bytes": sum(f.stat().st_size for f in returned.rglob("*") if f.is_file()),
            **compare_outputs(baseline, saved, template)}


if __name__ == "__main__":
    require(Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "Use an installed package")
    with TemporaryDirectory() as tmp:
        for name, scalar in [("nonlinear-results", None), ("heat-campaign", None),
                             ("steady-heat", "Temperature"), ("static-solid", "MISES"),
                             ("static-results", "UMAG"), ("dynamic-results", "UMAG"),
                             ("structural-dynamics", "UMAG")]:
            print(json.dumps(exercise(Path(tmp).resolve() / name, name, scalar)), flush=True)
