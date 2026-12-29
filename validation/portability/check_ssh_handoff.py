# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run two installed copies over an authorized OpenSSH target; use a fresh remote directory."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import agentfem
from agentfem._handoff_ssh import Target
from agentfem._handoff_files import inputs
from agentfem.provenance import verify_manifest
from agentfem.results import read_visualization_frame

support = runpy.run_path(str(Path(__file__).with_name("check_project_handoff.py")))
cli, require = support["cli"], support["require"]
compare = runpy.run_path(str(Path(__file__).with_name("compare_installed.py")))["compare"]


def cut_return(target, receipt, out):
    """Transfer the HDF5, break the SFTP batch, recover without transferring it again."""
    real = Target._transfer
    copied = []

    def interrupt(self, direction, folder, remote, names):
        if not copied:
            require(direction == "get", "Unexpected upload")
            h5, = [n for n in names if n.endswith(".h5")]
            copied.append(h5)
            # The second read must fail on the actual SFTP server.
            real(self, direction, folder, remote, [h5, "zzz-not-published.h5"])
            raise ValueError("SFTP did not report a missing file")
        require(copied[0] not in names, "Duplicate payload transfer")
        return real(self, direction, folder, remote, names)

    with patch.object(Target, "_transfer", interrupt):
        try:
            target.fetch(receipt, out, wait=120)
        except ConnectionError as error:
            require("AFM-SFTP" in str(error), str(error))
            require(not (out / receipt["run_id"]).exists(), "Uncommitted run visible")
            require(any(out.glob(".transfer-*/*")), "No completed payload recovered")
        else:
            raise ValueError("Failed transfer marked complete")
        key = receipt["request"]
        plan = target.preview(out.parent, {key: []})
        retained, = out.glob(".transfer-*/*")
        remaining = plan["download_bytes"][key]
        require(plan["new_runs"] == 0 and plan["recoverable_bytes"][key] == retained.stat().st_size
                and remaining == plan["unreturned_bytes"][key] - retained.stat().st_size,
                "Wrong remaining download plan")
        try:
            replace(target, max_download_bytes=remaining - 1).fetch(receipt, out, wait=30)
        except ValueError as error:
            require("AFM-HANDOFF-BUDGET" in str(error), str(error))
        else:
            raise ValueError("One byte short should block the transfer")
        result = replace(target, max_download_bytes=remaining).fetch(receipt, out, wait=30)
        require(not list(out.glob(".transfer-*")), "Cache not consumed")
        return result


def exercise(target, work, template, catalog=None, *, timeout=120):
    ref, local = work / "reference", work / "receiver"
    ref.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    project = local / template
    if catalog is None:
        cli(local, "init", template, "--template", template)
        assets = ()
    else:
        examples, names, ignore = catalog["reviewed_projects"]()
        require(template in names, "Only reviewed standard projects may run")
        assets = catalog["project_inputs"](examples / template)
        shutil.copytree(examples / template, project, ignore=ignore)
        require(catalog["project_inputs"](project) == assets, "Copied inputs changed")
    source = inputs(project, assets)
    for name in source["files"]:
        dest = ref / template / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, dest)
    request = "check-" + template.replace("/", "-")
    before = target.preview(project, {request: []}, assets=assets)
    require(before["new_runs"] == 1, "Use a fresh request namespace")
    start = perf_counter()
    receipt = target.submit(project, request, assets=assets, timeout=timeout)
    # Each call closes its own connection. Drop the first receipt deliberately.
    repeated = target.submit(project, request, assets=assets, max_new_runs=0)
    require(receipt == repeated and receipt["digest"] == source["digest"], "Wrong target binding")
    output = project / "outputs"
    if template == "steady-heat":
        returned = cut_return(target, repeated, output)
    else:
        returned = target.fetch(repeated, output, wait=timeout + 30)
    elapsed = perf_counter() - start
    require(receipt["run_id"] == returned.name, "Wrong returned run ID")
    record = returned / "result.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    require(data["runtime"]["fingerprint"] == receipt["runtime_lock"], "Runtime lock mismatch")
    require(verify_manifest(record).verified, "Wrong seal")
    # No payload fetch should be necessary just to answer a numerical question.
    from agentfem._result_menu import result_summary
    quantities = result_summary(data, record)["key_quantities"]
    names = [item["name"] for item in quantities[:1]]
    query = replace(target, max_download_bytes=0).inspect(receipt, names=names)
    require(query["summary"]["key_quantities"] == quantities[:1],
            "Selected target quantity differs from local result")
    cli(local, "verify", str(record), "--json")
    cli(ref, "run", "--project", str(ref / template), "--json", timeout=timeout)
    row = {"project": template, "verified": True, "scope": "full",
           "case_sha256": source["files"]["case.py"]["sha256"]}
    if catalog:
        row["input_sha256"] = assets
    difference = compare(ref, local, [row])[template]
    summary = {"template": template, "run": returned.name, "observables": len(difference),
               "target": data["runtime"]["identity"]["platform"]["system"],
               "seconds_including_reconnect": round(elapsed, 3),
               "verification": "passed", "seal": data["provenance_seal"]["seal_id"],
               "resources": query["resources"], "target_quantity": names,
               "case_sha256": row["case_sha256"]}
    if template == "steady-heat":
        summary.update(support["thermal_check"](read_visualization_frame(
            returned / data["artifacts"]["fields_xdmf"])))
    return summary


if __name__ == "__main__":
    require(Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "Run from an installed wheel")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("python")
    parser.add_argument("target_root")
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--threads", type=int, help="Requested target numerical-library threads")
    parser.add_argument("--timeout", type=int, default=120, help="Per-solve seconds")
    parser.add_argument("--projects", nargs="+", help="Reviewed full examples instead of templates")
    args = parser.parse_args()
    target = Target(args.alias, args.python, args.target_root, args.config, threads=args.threads)
    failures = []
    catalog = (runpy.run_path(str(Path(__file__).with_name("audit_installed.py")))
               if args.projects else None)
    for template in args.projects or ("steady-heat", "static-solid", "static-results",
                                     "structural-dynamics", "dynamic-results", "nonlinear-results",
                                     "heat-campaign"):
        try:
            report = exercise(target, args.work.resolve(), template, catalog, timeout=args.timeout)
            print(json.dumps(report), flush=True)
        except (ValueError, RuntimeError, AssertionError, OSError, subprocess.SubprocessError) as exc:
            failures.append(template)
            print(json.dumps({"template": template, "error": str(exc)[:550]}), flush=True)
    require(not failures, f"Failed: {failures}")
