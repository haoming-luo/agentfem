# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate Windows first-use test. No example belongs in the installer."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

FIELDS = {"steady-heat": ("Temperature", "point"), "static-solid": ("MISES", "cell")}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def desktop_host():
    import winreg
    host = sys.getwindowsversion()
    require(host.product_type == 1 and host.major == 10 and host.build >= 22000,
            "Requires a Windows 11 client; Server Core and Server are separate controls.")
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as k:
        require(winreg.QueryValueEx(k, "PROCESSOR_ARCHITECTURE")[0] == "AMD64", "Native x64 only.")
    require(not ctypes.windll.shell32.IsUserAnAdmin(), "Use a fresh non-elevated account.")
    for name in ("python", "py", "cl", "msbuild", "conda", "mpiexec", "agentfem"):
        path = shutil.which(name)
        require(not path or (name in ("python", "py") and
                Path(path).parent == Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WindowsApps"),
                f"Unexpected {name} on PATH.")
    for base in ("ProgramFiles", "ProgramFiles(x86)"):
        for name in ("Windows Kits", "Microsoft Visual Studio"):
            require(not (Path(os.environ[base]) / name).exists(), f"Found {name}.")
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Lxss") as key:
            require(winreg.QueryInfoKey(key)[0] == 0, "Found WSL distributions.")
    except FileNotFoundError:
        pass
    return dict(client_build=host.build, architecture="AMD64", elevated=False)


def invoke(*args):
    result = subprocess.run(args, capture_output=True, timeout=2100)
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr).decode("utf8", "replace")[-800:])
    return json.loads(result.stdout)


def interactive(kit, channel, work):
    host = desktop_host()
    confirm = input("Fresh Windows 11 x64 standard account without WSL or SDK? Type YES to install and test: ")
    require(confirm == "YES", "Clean image not confirmed.")
    setup = kit / "Install-AgentFEM.exe"
    receipt = invoke(setup, "-Channel", channel, "-Json")
    require(receipt["status"] == "ready" and not receipt["project_executed"] and not receipt["reused"],
            "Expected a fresh installation without a solve.")
    print("Installation complete.", receipt["launcher"])
    require(input("Disconnect the test VM from the network, then type OFFLINE to run the examples: ") == "OFFLINE",
            "Offline phase not confirmed.")
    second = invoke(setup, "-Channel", channel, "-Offline", "-Json")
    require(second["reused"] and second["launcher"] == receipt["launcher"], "Offline launch changed.")
    launcher = receipt["launcher"]
    require(invoke(launcher, "doctor", "--json")["solver_ready"], "Doctor failed.")
    results = []
    for template, (field, assoc) in FIELDS.items():
        project = work / (template + " 中文")
        invoke(launcher, "init", project, "--name", template, "--template", template, "--json")
        original = (project / "case.py").read_bytes()
        invoke(launcher, "check", "--project", project, "--runtime", "--local-runtime", "--json")
        start = time.monotonic()
        for name in ("first", "second"):
            invoke(launcher, "run", "--project", project, "--name", name, "--local-runtime", "--json")
        elapsed = time.monotonic() - start
        target = project / "outputs/001-first/result.json"
        seal = invoke(launcher, "verify", target, "--json")
        require(seal["verified"], "Initial verify failed.")
        flag = "--node" if assoc == "point" else "--cell"
        sample = invoke(launcher, "inspect", target, "--field", field, flag, "0", "--json")
        print(f"Inspect {field} in 001-first, then close the last viewer tab.")
        subprocess.run([receipt["viewer"], target, "--field", field, "--association", assoc,
                        "--idle-timeout", "15"], timeout=300, check=True)
        require(input(f"Saw {field} in the browser? Type YES: ") == "YES", "Visual review incomplete.")
        checked = invoke(launcher, "verify", target, "--json")
        require(checked["verified"] and checked["seal_id"] == seal["seal_id"] and
                (project / "case.py").read_bytes() == original, "Result or case changed.")
        results.append(dict(template=template, field=field, first_value=sample["value"],
                            seal=seal["seal_id"], two_runs_seconds=elapsed, viewer_closed=True))
    return dict(host=host, channel=channel, version=receipt["version"], install_seconds=receipt["seconds"],
                warm_seconds=second["seconds"], payload=receipt["payload_sha256"],
                offline_and_display="operator confirmed", results=results)


def browser_control(root, viewer=None, channel="msedge"):
    """Exercise the installed viewer locally or on a receiving host."""
    from playwright.sync_api import sync_playwright

    def snapshot(project):
        return {p.relative_to(project): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in project.rglob("*") if p.is_file()}

    data = json.loads((root / "checks.json").read_text("utf-8-sig"))
    with sync_playwright() as api:
        browser = api.chromium.launch(channel=channel)
        for item in data["projects"]:
            field, assoc = FIELDS[item["template"]]
            project = root / "new user" / item["path"]
            target = project / "outputs/001-first/result.json"
            require((project / "outputs/002-second/result.json").is_file(), "Missing newer run")
            before = snapshot(project)
            log = root / (field + ".log")
            idle = 8
            cmd = [viewer or root / "af/agentfem-view.cmd", target, "--field", field, "--association", assoc,
                   "--no-browser", "--idle-timeout", str(idle)]
            with log.open("wb") as stream:
                process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                           env=os.environ | {"AGENTFEM_TELEMETRY": "off", "PYVISTA_OFF_SCREEN": "true",
                                                             "PYTHONUNBUFFERED": "1"})
                try:
                    for _ in range(240):
                        output = log.read_text("utf8", errors="replace")
                        url = re.search(r"http://(?:localhost|127\.0\.0\.1):[0-9]+", output)
                        if url or process.poll() is not None:
                            break
                        time.sleep(.25)
                    require(url, output[-750:])
                    context = browser.new_context()
                    first, second = context.new_page(), context.new_page()
                    for page in (first, second):
                        page.goto(url.group())
                        page.wait_for_function("labels => labels.every(s => document.body.innerText.includes(s)) && "
                                               "document.querySelectorAll('canvas').length > 0",
                                               arg=[field, target.parent.name])
                    first.close()
                    time.sleep(idle + 1)
                    require(process.poll() is None, "Viewer exited with a tab still open.")
                    second.screenshot(path=root / (field + ".png"))
                    context.close()
                    require(process.wait(timeout=60) == 0, "Viewer did not exit successfully.")
                    require(before == snapshot(project), "Reading changed the project.")
                    print(field, "rendered in two tabs, viewer exited after last disconnect")
                finally:
                    if process.poll() is None:
                        process.terminate()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", choices=["tuna", "conda-forge"], default="conda-forge")
    parser.add_argument("--server-control", type=Path)
    parser.add_argument("--viewer", type=Path, help="Installed agentfem-view on the receiving host")
    parser.add_argument("--browser-channel", choices=["msedge", "chrome"], default="msedge")
    args = parser.parse_args()
    if args.server_control:
        browser_control(args.server_control, args.viewer, args.browser_channel)
    else:
        if getattr(sys, "frozen", False):
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        folder = Path(tempfile.mkdtemp(prefix="AgentFEM review "))
        print("Review folder:", folder)
        try:
            os.chdir(folder)
            record = interactive(Path(sys.executable).parent, args.channel, folder)
            (folder / "review.json").write_text(json.dumps(record, indent=2), encoding="utf8")
            print("Verified. Evidence:", folder / "review.json")
        finally:
            if sys.stdin.isatty():
                input("Press Enter to close.")
