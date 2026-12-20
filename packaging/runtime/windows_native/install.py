# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-user Windows bootstrap. No Python, shell profile or WSL required on the target."""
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
import time
import uuid


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def payload(kit):
    manifest = kit / "payload.json"
    files = json.loads(manifest.read_bytes())
    for name, expected in files.items():
        path = (kit / name).resolve(strict=True)
        if not path.is_relative_to(kit) or digest(path) != expected:
            raise ValueError(f"Damaged installation file {name}. Extract a fresh trusted kit.")
    wheel, = [n for n in files if n.startswith("agentfem-") and n.endswith(".whl")]
    required = {"bootstrap.tar.bz2", "agentfem.cmd.in", "win-64.txt", "forms-v1/manifest.json"}
    if not required.issubset(files) or not any(n.startswith("viewer/") for n in files):
        raise ValueError("Incomplete desktop payload. Extract a fresh trusted kit.")
    return files, wheel, digest(manifest).upper()


def environment():
    env = {key.upper(): value for key, value in os.environ.items()}
    for name in list(env):
        if name.startswith(("PYTHON", "CONDA", "MAMBA", "PIP_", "MPI_", "I_MPI_", "_PYI_")) or name in {
            "VIRTUAL_ENV", "MSMPI_BIN", "LIB", "INCLUDE", "LIBPATH", "CC", "CXX", "VSINSTALLDIR", "VCINSTALLDIR"
        }:
            del env[name]
    win = Path(env["SYSTEMROOT"])
    env.update(PATH=os.pathsep.join(map(str, [win / "System32", win])), PYTHONUTF8="1",
               PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1", PIP_CONFIG_FILE="NUL", AGENTFEM_TELEMETRY="off")
    return env


def run(args, env, timeout=180, *, capture=False):
    result = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                            stdout=subprocess.PIPE, timeout=timeout)
    text = result.stdout.decode("utf-8", errors="replace").strip()
    if result.returncode:
        if "doctor" in args:
            try:
                details = json.loads(text)
                errors = [f"{key}: {value.get('error') or value.get('code')}"
                          for key, value in details["required"].items() if not value.get("available")]
                text = "; ".join(errors)[:640] or "Doctor rejected the runtime."
            except (KeyError, ValueError, AttributeError):
                pass
        raise RuntimeError(f"{Path(args[0]).name} exited {result.returncode}. {text[-700:]}")
    if capture:
        return text


def select_root(root, env, short):
    if root:
        path = Path(root).absolute()
        if path.resolve() != path:
            raise ValueError("Use a direct path to an installation directory.")
        return path
    home = Path(env["USERPROFILE"])
    local = Path(env["LOCALAPPDATA"])
    for previous in (local / "AgentFEM", home / "AgentFEM", local / "AgentFEM-Q1", home / "AF056"):
        if (previous / "agentfem.cmd").is_file():
            return previous.resolve()
    return ((home if short else local) / "AgentFEM").resolve()


def check_root(home, short):
    if short and len(str(home).encode("utf-16-le")) // 2 > 32:
        raise ValueError("Choose a short writable -Root (at most 32 characters). Projects can be elsewhere.")
    if not home.is_absolute() or home == home.parent or "%" in str(home) or str(home).startswith("\\\\"):
        raise ValueError("Choose a local per-user folder without percent signs.")
    for child in ("r", "t", "c", ".install.lock", "agentfem.cmd", "agentfem-view.cmd"):
        path = home / child
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Redirected path: {child}. Choose a fresh -Root.")


VIEW = b'@setlocal DisableDelayedExpansion\r\n@set "_AGENTFEM_VIEW_ENTRY=1"\r\n@"%~dp0agentfem.cmd" %*\r\n'


def launcher_text(template, identity, generation):
    return f"@rem AgentFEM-Q1 {identity}\r\n" + template.replace("@GENERATION@", generation)


def existing(text, identity, template, repair):
    marker = re.match(r"^@rem AgentFEM-Q1 ([0-9A-F]{64})\r?\n", text)
    if not marker:
        raise ValueError("Unmanaged launcher. Choose a fresh -Root.")
    if marker[1] != identity or repair:
        return None
    tag = re.search(r'AF_ROOT=%~dp0r\\([0-9a-f]{12})"', text)
    if not tag or text != launcher_text(template, identity, tag[1]):
        raise ValueError("Changed launcher. Retry with -Repair.")
    return tag[1]


def check_runtime(prefix, env):
    python = prefix / "python.exe"
    env = env | {"PATH": os.pathsep.join([str(prefix), str(prefix / "Scripts"), str(prefix / "Library/bin"),
                                          str(prefix / "Library/usr/bin"), env["PATH"]])}
    raw = run([python, "-I", "-X", "utf8", "-m", "agentfem.cli", "doctor", "--json"], env, capture=True)
    doctor = json.loads(raw)
    forms = doctor["required"]["precompiled_forms"]
    if not doctor["solver_ready"] or not forms["available"] or not forms.get("scopes"):
        raise RuntimeError("Doctor rejected the runtime or precompiled_forms.")
    for name in ("hex_arithmetic", "hill_surface"):
        if not doctor["execution"]["accelerators"][name]["available"]:
            raise RuntimeError(f"Missing {name}.")
    run([python, "-I", "-c", "import pyvista, trame.app, trame.ui.vuetify3, trame.widgets.vtk, agentfem.viewer"], env)
    return doctor["execution"]["distribution_version"], forms["scopes"]


def provision(kit, files, wheel, home, prefix, options, env, report):
    cache = home / ("t" if options.channel == "tuna" else "c")
    packages = cache / "pkgs"
    packages.mkdir(parents=True, exist_ok=True)
    env.update(MAMBA_ROOT_PREFIX=str(cache), CONDA_PKGS_DIRS=str(packages))
    tool = cache / "Library/bin/micromamba.exe"
    run([Path(env["SYSTEMROOT"]) / "System32/tar.exe", "-xjf", kit / "bootstrap.tar.bz2",
         "-C", cache, "Library/bin/micromamba.exe"], env)
    for name in files:
        if name.startswith(("archives/", "bootstrap/")):
            destination = packages if name.startswith("archives/") else tool.parent
            shutil.copyfile(kit / name, destination / Path(name).name)
    if run([tool, "--version"], env, capture=True) != "2.5.0":
        raise ValueError("Unexpected bootstrap version.")
    spec = cache / "explicit.txt"
    lock = (kit / "win-64.txt").read_text("ascii")
    if options.channel == "tuna":
        lock = lock.replace("https://conda.anaconda.org/conda-forge/",
                            "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/")
    spec.write_text(lock, encoding="ascii")
    report("environment")
    cmd = [tool, "create", "-y", "--no-rc", "-p", prefix, "-f", spec]
    run(cmd + (["--offline"] if options.offline else []), env, timeout=1800)
    report("package")
    wheels = [kit / n for n in files if n.startswith("viewer/") and n.endswith(".whl")]
    env["PATH"] = os.pathsep.join([str(prefix), str(prefix / "Library/bin"), env["PATH"]])
    run([prefix / "python.exe", "-I", "-m", "pip", "--isolated", "install", "--no-index",
         "--no-deps", "--no-input", kit / wheel, *wheels], env)
    # Native forms are platform-specific data outside the Python wheel.
    for name in files:
        if name.startswith("forms-v1/"):
            target = prefix / "share/agentfem" / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(kit / name, target)



def install(options, kit, report):
    import msvcrt
    import winreg
    if os.environ.get("PROCESSOR_ARCHITECTURE") != "AMD64":
        raise ValueError("Use native x64 Windows.")
    short = True
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
        try:
            short = winreg.QueryValueEx(key, "LongPathsEnabled")[0] != 1
        except FileNotFoundError:
            pass
    env = environment()
    report("payload")
    files, wheel, identity = payload(kit)
    report("destination")
    home = select_root(options.root, env, short)
    check_root(home, short)
    home.mkdir(exist_ok=True, parents=True)
    launcher = home / "agentfem.cmd"
    template = (kit / "agentfem.cmd.in").read_bytes().decode("ascii")
    with (home / ".install.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        viewer = home / "agentfem-view.cmd"
        if viewer.exists() and viewer.read_bytes() != VIEW:
            raise ValueError("Unmanaged viewer. Choose a fresh -Root.")
        old = launcher.read_bytes() if launcher.exists() else None
        tag = None
        if old is not None:
            report("existing")
            tag = existing(old.decode("ascii"), identity, template, options.repair)
        reuse = tag is not None
        tag = tag or uuid.uuid4().hex[:12]
        prefix = home / "r" / tag
        if reuse and prefix.resolve() != prefix:
            raise ValueError("Redirected runtime. Use a fresh -Root.")
        if not reuse:
            report("bootstrap")
            if prefix.exists():
                raise ValueError("Runtime generation already exists.")
            provision(kit, files, wheel, home, prefix, options, env, report)
            report("readiness")
        version, scopes = check_runtime(prefix, environment())
        if not viewer.exists():
            with viewer.open("xb") as stream:
                stream.write(VIEW)
        if not reuse:
            report("publish")
            pending = home / (tag + ".cmd")
            with pending.open("xb") as stream:
                stream.write(launcher_text(template, identity, tag).encode("ascii"))
            if old is not None:
                with (home / (tag + ".previous.cmd")).open("xb") as stream:
                    stream.write(old)
            os.replace(pending, launcher)
    return dict(status="ready", launcher=str(launcher), version=version, channel=options.channel,
                offline=options.offline, reused=reuse, payload_sha256=identity, scopes=scopes,
                viewer=str(viewer), project_executed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-Root", "--root")
    parser.add_argument("-Channel", "--channel", default="conda-forge", choices=["conda-forge", "tuna"])
    for name in ("Repair", "Offline", "Json"):
        parser.add_argument("-" + name, "--" + name.lower(), action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    stage = "host"

    def report(name):
        nonlocal stage
        stage = name
        if not args.json:
            print(f"AgentFEM setup: {name} ...", flush=True)

    try:
        # Restore ordinary Windows DLL lookup for external processes after freezing.
        if getattr(sys, "frozen", False):
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        result = install(args, Path(sys.executable).resolve().parent, report)
        message = f"Ready: AgentFEM {result['version']}\n{result['launcher']}\nViewer: {result['viewer']}"
    except Exception as exc:
        hint = {
            "existing": "Check precompiled_forms and retry this kit with -Repair.",
            "environment": "Use a complete offline kit or restore the channel cache." if args.offline
                           else "Check network, free space and channel access. Retry the same command.",
            "payload": "Extract a fresh trusted kit.",
            "destination": "Check the path, write access and concurrent installations.",
        }.get(stage, "Check the installation directory and retry.")
        result = dict(status="failed", code="AFM-INSTALL-" + stage.upper(), error=str(exc), next_action=hint)
        message = f"{result['code']}: {exc} {hint}"
    result["seconds"] = round(time.monotonic() - start, 3)
    if args.json:
        print(json.dumps(result, ensure_ascii=True))
    else:
        print(message, file=sys.stdout if result["status"] == "ready" else sys.stderr)
        if not sys.argv[1:] and sys.stdin.isatty():
            input("Press Enter to close.")
    return int(result["status"] != "ready")


if __name__ == "__main__":
    sys.exit(main())
