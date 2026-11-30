# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Sequential A/B/B/A confirmation of two isolated AgentFEM installations.

Run on an otherwise idle POSIX host with the scientific Python environment.
This is an opt-in experiment, not an installation or default test-suite step.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def run_bounded(command, *, directory, environment, output, timeout, memory_bytes):
    """Retain logs and process status; stop only the child started here."""
    started = time.monotonic()
    peak, stop = 0, None
    with output.with_suffix(".log").open("w", encoding="utf-8") as stream:
        child = subprocess.Popen(command, cwd=directory, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                sampled = subprocess.run(["ps", "-o", "rss=", "-p", str(child.pid)],
                                         capture_output=True, text=True, check=False)
                if sampled.returncode == 0 and sampled.stdout.strip():
                    peak = max(peak, int(sampled.stdout.strip()) * 1024)
                elapsed = time.monotonic() - started
                if elapsed > timeout or peak > memory_bytes:
                    stop = "timeout" if elapsed > timeout else "memory_limit"
                    break
                time.sleep(min(1., timeout))
        except BaseException:
            stop = "controller_interrupted"
            raise
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            record = {"returncode": child.returncode, "stop": stop,
                      "elapsed_seconds": time.monotonic()-started,
                      "peak_sampled_rss_bytes": peak,
                      "command": list(map(str, command))}
            output.with_suffix(".process.json").write_text(
                json.dumps(record, indent=2)+"\n", encoding="utf-8")
    if child.returncode or stop:
        raise RuntimeError(f"{output.name}: process failed; see retained log and process record")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Isolated site-packages directory containing baseline agentfem.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory.")
    parser.add_argument("--mesh-sizes", type=int, nargs="+", default=[8, 20],
                        help="Cells per edge, not total cell counts.")
    parser.add_argument("--factor-solver", help="Existing explicit direct-backend policy.")
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("This resource sampler requires POSIX ps (Linux, WSL or macOS).")
    if any(size < 1 for size in args.mesh_sizes):
        parser.error("Mesh sizes must be positive.")
    packages = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    for package in packages.values():
        if not (package / "agentfem/__init__.py").is_file():
            parser.error(f"No AgentFEM installation found at {package}")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    tool = root / "tools/measure_thermal_creep.py"
    environment = dict(os.environ, FI_PROVIDER="tcp", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    extra = [] if args.factor_solver is None else ["--factor-solver", args.factor_solver]

    def execute(label, version, arguments, timeout):
        print(f"Starting {label}", flush=True)
        record = run_bounded([sys.executable, *map(str, arguments)], directory=root,
                             environment=dict(environment, PYTHONPATH=str(packages[version])),
                             output=args.output / label, timeout=timeout, memory_bytes=8*1024**3)
        print(json.dumps({"label": label, **record}), flush=True)

    # One solve, using the same measurement implementation; no extra pilot law.
    execute("pilot", "B", [tool, "--cells", max(args.mesh_sizes), "--increments", "16",
                            "--repeats", "0", "--output", args.output / "pilot.json", *extra], 600)
    for cells in args.mesh_sizes:
        for label in ("A1", "B1", "B2", "A2"):
            name = f"{cells**3}-{label}"
            execute(name, label[0], [tool, "--cells", cells, "--increments", "16", "--repeats", "3",
                                    "--output", args.output / f"{name}.json", *extra], 2400)
        for version in ("A", "B"):
            name = f"{cells**3}-path-{version}"
            execute(name, version, [tool, "--cells", cells, "--increments", "16", "--path-only",
                                   "--continuous-path", "--output", args.output / f"{name}.json", *extra], 600)
        execute(f"{cells**3}-compare", "B", [root / "tools/compare_thermal_creep_paths.py",
                args.output / f"{cells**3}-path-A.json", args.output / f"{cells**3}-path-B.json",
                "--output", args.output / f"{cells**3}-comparison.json", "--strict-state"], 120)
    print("All scale checks finished", flush=True)


if __name__ == "__main__":
    main()
