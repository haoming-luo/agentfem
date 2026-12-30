# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Guard the source hand-off and the two Conda targets without installing anything."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tarfile
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]
STAGE = runpy.run_path(str(ROOT / "packaging/conda/stage.py"))["recipe"]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def _source(folder, *, omit=None, version=None):
    root = "agentfem-" + PROJECT["version"]
    path = folder / (root + ".tar.gz")
    with tarfile.open(path, "w:gz") as archive:
        project = dict(name="agentfem", version=version or PROJECT["version"])
        files = {"pyproject.toml": ("[project]\n" + "".join(
            f'{key} = "{value}"\n' for key, value in project.items()
        )).encode()}
        files["packaging/conda/launch.cmd"] = b""
        for file in (ROOT / "validation/portability").glob("*forms.py"):
            if file.name != omit:
                files[file.relative_to(ROOT).as_posix()] = b""
        for name, content in files.items():
            info = tarfile.TarInfo(root + "/" + name)
            info.size = len(content)
            archive.addfile(info, BytesIO(content))
    return path


def test_only_source_location_differs_between_candidate_and_feedstock(tmp_path):
    archive = _source(tmp_path)
    local, public = STAGE(archive, local=True), STAGE(archive)
    changes = [(a, b) for a, b in zip(local.splitlines(), public.splitlines(), strict=True) if a != b]
    (src, dest), = changes
    assert src.strip() == "url: " + archive.as_uri()
    assert dest.strip().startswith("url: https://pypi.org/packages/source/")
    assert sha256(archive.read_bytes()).hexdigest() in public
    assert f'version: "{PROJECT["version"]}"' in public
    assert "include validation/portability/*.py" in (ROOT / "MANIFEST.in").read_text().splitlines()
    for name in ("finite_history_forms", "thermal_block_forms", "affine_trace_forms"):
        with pytest.raises(KeyError, match=name):
            STAGE(_source(tmp_path, omit=f"{name}.py"))
    with pytest.raises(ValueError, match="version"):
        STAGE(_source(tmp_path, version="0.0.0"))


def test_native_installed_acceptance_requires_every_shipped_template():
    package = ROOT / "src/agentfem"
    contract = json.loads((package / "release" / (PROJECT["version"] + ".json")).read_text())
    templates = sorted(path.parent.name for path in (package / "templates").glob("*/case.py"))
    assert templates and contract["installed_templates"] == templates
    native = contract["native_windows_candidate"]
    manifest = json.loads((ROOT / "docs/agentfem.json").read_text())
    assert native["platform"] == manifest["installation"]["windows_native_candidate"]["platform"]
    assert f'"{native["python"]}.*"' in (ROOT / "packaging/conda/recipe.yaml.in").read_text()


def test_windows_instructions_match_the_machine_readable_install_contract():
    native = json.loads((ROOT / "docs/agentfem.json").read_text())["installation"]["windows_native_candidate"]
    section = (ROOT / "docs/windows_agent_installation.md").read_text().split(
        "## Native Windows Conda\n", 1
    )[1].split("\n## ", 1)[0]
    for url in native["sources"].values():
        assert url in section
    for filename, digest in native["bootstrap_sha256"].items():
        assert f"'{filename}' = '{digest}'" in section
    assert section.index("Get-FileHash") < section.index("tar.exe")
    assert "& $mm " + " ".join(native["setup"]).replace("{source}", "$source") in section
    exe, *args = native["check"]
    assert '& "' + exe.replace("{prefix}", "$prefix") + '" ' + " ".join(args) in section
    assert section.index("env list --json") < section.index("& $mm create")
    assert "include packaging/conda/launch.cmd" in (ROOT / "MANIFEST.in").read_text()
    launcher = (ROOT / "packaging/conda/launch.cmd").read_text()
    assert "setlocal" in launcher and "exit /b %errorlevel%" in launcher
    assert r"%SystemRoot%\System32\OpenSSH" in launcher and "%PATH%" not in launcher
    assert "activate" not in launcher and "%~dp0Scripts" in launcher
    assert "agentfem run" not in section and "Install-AgentFEM.exe" not in section
    for path in ("AGENT_GUIDE.md", "skills/agentfem/SKILL.md", "INSTALL.md", "README.md"):
        assert "Install-AgentFEM.exe" not in (ROOT / path).read_text()


@pytest.mark.skipif(not shutil.which("rattler-build"), reason="feedstock renderer unavailable")
@pytest.mark.parametrize("target", ["win-64", "linux-64", "linux-aarch64", "osx-arm64", "osx-64"])
def test_rendered_recipe_separates_platform_requirements(tmp_path, target):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(STAGE(_source(tmp_path)))
    if target == "win-64":
        variants = ["python=3.13", "c_compiler=vs", "c_compiler_version=2022",
                    "cxx_compiler=vs", "cxx_compiler_version=2022", "c_stdlib=vs"]
    elif target.startswith("osx"):
        variants = ["python=3.11", "c_stdlib=macosx_deployment_target", "c_stdlib_version=11.0"]
    else:
        variants = ["python=3.11", "c_stdlib=sysroot", "c_stdlib_version=2.17"]
    raw = subprocess.check_output([
        "rattler-build", "build", "--render-only", "-r", str(recipe),
        "--build-platform", target, "--target-platform", target,
        *(arg for value in variants for arg in ("--variant", value)),
        "--output-dir", str(tmp_path / "out"),
    ], text=True, timeout=30)
    output, = json.loads(raw)
    requirements = output["recipe"]["requirements"]
    build = output["recipe"]["build"]
    deps = requirements["run"]
    commands = str(output["recipe"]["tests"])
    assert "UCX_TLS" not in str(build)
    if target.startswith("linux"):
        assert commands.index("export UCX_TLS=") < commands.index("agentfem.fields")
    else:
        assert "UCX_TLS" not in commands
    assert "noarch" not in build
    assert "python" in requirements["host"] and "python" in deps
    assert not any(d.startswith(("pip", "vs_", "vs2022")) for d in deps)
    assert output["recipe"]["package"]["name"] == "agentfem"
    if target == "win-64":
        assert "gmp" not in requirements["host"] and "_conda_native_v1" not in str(build)
        assert "__unix" not in deps and "petsc4py" not in deps
        assert any(d.startswith("python-mumps ") for d in deps)
        assert "build_forms.py" in str(build["script"])
        assert set(PROJECT["optional-dependencies"]["viewer"]) <= {d.replace(" ", "") for d in deps}
    else:
        assert "gmp" in requirements["host"] and "gmp" in deps
        assert "AGENTFEM_BUILD_NATIVE=required" in str(build["script"])
        assert "_conda_native_v1" in str(build["script"])
        assert "_q1_native" in str(output["recipe"]["tests"])
        assert {"__unix", "petsc4py"} <= set(deps)
        assert "build_forms.py" not in str(build["script"])
        assert not any(d.startswith("python-mumps") for d in deps)


def test_runtime_checkout_survives_windows_line_endings(tmp_path):
    """A Windows-built sdist must pass the Unix wheel's byte identity check."""
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("Requires a checkout")
    # Write only a few index entries into an isolated directory. The real
    # Windows-to-wheel acceptance checks every packaged file.
    names = ["src/agentfem/__init__.py", "src/agentfem/_hill_surface.cpp",
             "src/agentfem/release/" + PROJECT["version"] + ".json"]
    prefix = tmp_path.as_posix() + "/"
    subprocess.run(["git", "-c", "core.autocrlf=true", "checkout-index",
                    "--prefix=" + prefix, "--", *names], cwd=ROOT, check=True)
    for name in names:
        data = (tmp_path / name).read_bytes()
        assert b"\r\n" not in data and b"\n" in data


def test_feedstock_matrix_requires_both_arm_targets_and_tested_python(tmp_path):
    check = runpy.run_path(str(ROOT / "packaging/conda/stage.py"))["check_matrix"]
    matrix = tmp_path / ".ci_support"
    matrix.mkdir()
    for target in ("linux_64", "osx_64", "linux_aarch64", "osx_arm64"):
        (matrix / f"{target}_python3.11.____cpython.yaml").touch()
    (matrix / "win_64_python3.13.____cp313.yaml").touch()
    check(tmp_path)
    (matrix / "osx_arm64_python3.11.____cpython.yaml").unlink()
    (matrix / "osx_arm64_python3.110.yaml").touch()
    with pytest.raises(ValueError, match="osx_arm64"):
        check(tmp_path)


def test_unix_acceptance_rejects_an_upgrade_to_the_same_build(monkeypatch):
    script = ROOT / "packaging/conda/verify_unix.py"
    monkeypatch.setattr("sys.argv", [str(script), "--channel", "conda-forge",
                                     "--upgrade-from", PROJECT["version"], "--output", "."])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2


def test_unix_acceptance_cannot_pass_with_a_stale_or_unverified_install(tmp_path):
    verify = runpy.run_path(str(ROOT / "packaging/conda/verify_unix.py"))
    version = PROJECT["version"]
    records = {key: dict(available=True, identity="verified") for key in
               ("hex_arithmetic", "hill_surface", "material_body_pipeline", "q1_geometry")}
    execution = dict(accelerators=records, environment_consistent=True,
                     runtime_version=version, distribution_version=version)
    report = dict(solver_ready=True, execution=execution)
    verify["check"](report, version, True)
    with pytest.raises(AssertionError):
        verify["check"](report, "wrong-version", True)
    records["q1_geometry"]["identity"] = "rejected"
    with pytest.raises(AssertionError):
        verify["check"](report, version, True)
    meta = tmp_path / "conda-meta"
    meta.mkdir()
    candidate = tmp_path / "channel"
    (meta / "agentfem.json").write_text(json.dumps(dict(
        name="agentfem", version=version, url=candidate.as_uri() + "/linux-64/a.conda")))
    verify["sources"](tmp_path, version, "https://example.org", candidate)
    with pytest.raises(RuntimeError, match="source"):
        verify["sources"](tmp_path, version, "https://example.org", None)
    (meta / "lib.json").write_text(json.dumps(dict(name="lib", url="https://example.org.evil/file")))
    with pytest.raises(RuntimeError, match="source"):
        verify["sources"](tmp_path, version, "https://example.org", candidate)
