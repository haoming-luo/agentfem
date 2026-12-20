# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Packaging checks, independent of the numerical runtime and host OS."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import zipfile

import pytest


BUILDER = runpy.run_path(str(Path(__file__).parents[1] / "packaging/runtime/windows_native/prepare.py"))
PREPARE = BUILDER["prepare"]


def artifact(tmp_path, *, channel="conda-forge", binary=b"fixture", expression=False):
    archive = tmp_path / "native.zip"
    name = "libffcx_expressions_abc" if expression else "libffcx_forms_123"
    signature = "expression:key" if expression else "key"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("agentfem-0.5.5-py3-none-any.whl", b"wheel")
        z.writestr("bootstrap.tar.bz2", b"archive")
        z.writestr("win-64.txt", f"@EXPLICIT\nhttps://conda.anaconda.org/{channel}/win-64/p-1!2.conda#" + hashlib.sha256(b"locked").hexdigest())
        z.writestr("forms-v1/manifest.json", json.dumps({
            "runtime": {"platform": "win32", "machine": "AMD64", "extension": ".cp313-win_amd64.pyd"},
            "forms": {signature: {"module": name, "sha256": hashlib.sha256(b"fixture").hexdigest()}},
        }))
        z.writestr(f"forms-v1/{name}.cp313-win_amd64.pyd", binary)
        z.writestr("Test-AgentFEM.cmd", b"example")
        z.writestr("verify_installed.py", b"example")
        z.writestr("../extra", b"excluded")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def test_install_kit_excludes_test_runner_and_extras(tmp_path):
    destination = tmp_path / "new kit"
    PREPARE(*artifact(tmp_path), destination)
    hashes = json.loads((destination / "payload.json").read_text())
    assert set(hashes) == {"agentfem-0.5.5-py3-none-any.whl", "bootstrap.tar.bz2",
                           "win-64.txt", "forms-v1/manifest.json", "forms-v1/libffcx_forms_123.cp313-win_amd64.pyd",
                           "agentfem.cmd.in", "Install-AgentFEM.ps1", "Install-AgentFEM.cmd"}
    assert not (tmp_path / "extra").exists()
    for name, digest in hashes.items():
        assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("change", ["archive", "form", "channel"])
def test_wrong_artifact_is_rejected_before_writing(tmp_path, change):
    archive, digest = artifact(tmp_path, channel="other" if change == "channel" else "conda-forge",
                               binary=b"broken" if change == "form" else b"fixture")
    with pytest.raises(ValueError):
        PREPARE(archive, "a"*64 if change == "archive" else digest, tmp_path / "kit")
    assert not (tmp_path / "kit").exists()


def test_seed_uses_only_exact_locked_archives(tmp_path):
    inputs = artifact(tmp_path)
    seed = tmp_path / "seed"
    seed.mkdir()
    part = seed / "p-1!2.conda"
    part.write_bytes(b"locked")
    PREPARE(*inputs, tmp_path / "good", seed=seed)
    assert (tmp_path / "good" / "archives" / part.name).read_bytes() == b"locked"
    part.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="runtime lock"):
        PREPARE(*inputs, tmp_path / "damaged", seed=seed)
    part.rename(seed / "other.conda")
    with pytest.raises(ValueError, match="Unexpected"):
        PREPARE(*inputs, tmp_path / "extra", seed=seed)


def test_offline_kit_requires_all_archives_even_in_nested_caches(tmp_path):
    complete = BUILDER["complete_offline_kit"]
    kit = tmp_path / "kit"
    PREPARE(*artifact(tmp_path), kit)
    cache = tmp_path / "cache"
    nested = cache / "https" / "conda-forge" / "win-64"
    nested.mkdir(parents=True)
    archive = nested / "p-1!2.conda"
    with pytest.raises(ValueError, match="Incomplete archive"):
        complete(kit, cache)
    archive.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="runtime lock"):
        complete(kit, cache)
    archive.write_bytes(b"locked")
    complete(kit, cache)
    assert (kit / "archives" / archive.name).read_bytes() == b"locked"
    hashes = json.loads((kit / "payload.json").read_text())
    assert hashes["archives/" + archive.name] == hashlib.sha256(b"locked").hexdigest()


def test_only_builder_fetches_missing_original_archive(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    PREPARE(*artifact(tmp_path), kit)

    def fetch(command, *, check):
        assert command[-1] == "https://conda.anaconda.org/conda-forge/win-64/p-1!2.conda"
        assert check
        Path(command[-2]).write_bytes(b"locked")

    monkeypatch.setattr(BUILDER["subprocess"], "run", fetch)
    BUILDER["complete_offline_kit"](kit, tmp_path / "empty", fetch_missing=True)
    assert (kit / "archives" / "p-1!2.conda").read_bytes() == b"locked"


@pytest.mark.parametrize("error,attempts", [(3221225477, 2), (-11, 2), (22, 1), (60, 1)])
def test_offline_transfer_failure_leaves_no_partial_archive(tmp_path, monkeypatch, error, attempts):
    kit, cache = tmp_path / "kit", tmp_path / "cache"
    PREPARE(*artifact(tmp_path), kit)
    manifest = (kit / "payload.json").read_bytes()
    transfers = []

    def interrupt(command, *, check):
        part = Path(command[-2])
        assert check and not part.exists()
        transfers.append(part)
        part.write_bytes(b"partial")
        raise subprocess.CalledProcessError(error, command)

    monkeypatch.setattr(subprocess, "run", interrupt)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        BUILDER["complete_offline_kit"](kit, cache, fetch_missing=True)
    assert failure.value.returncode == error and len(transfers) == attempts
    assert not list(cache.iterdir()) and (kit / "payload.json").read_bytes() == manifest


def test_offline_retry_verifies_download_before_cache_publish(tmp_path, monkeypatch):
    kit, cache = tmp_path / "kit", tmp_path / "cache"
    PREPARE(*artifact(tmp_path), kit)
    transfers = iter([b"bad digest", b"interrupted", b"locked"])

    def fetch(command, *, check):
        part = Path(command[-2])
        assert check and not part.exists() and not (cache / part.name).exists()
        content = next(transfers)
        part.write_bytes(content)
        if content == b"interrupted":
            raise subprocess.CalledProcessError(0xC0000005, command)

    monkeypatch.setattr(subprocess, "run", fetch)
    with pytest.raises(ValueError, match="runtime lock"):
        BUILDER["complete_offline_kit"](kit, cache, fetch_missing=True)
    assert not list(cache.iterdir())
    BUILDER["complete_offline_kit"](kit, cache, fetch_missing=True)
    assert (cache / "p-1!2.conda").read_bytes() == (kit / "archives/p-1!2.conda").read_bytes() == b"locked"


def test_pinned_bootstrap_excludes_unverified_substitutions(tmp_path):
    bootstrap = tmp_path / "wrong.tar.bz2"
    bootstrap.write_bytes(b"substitute")
    with pytest.raises(ValueError, match="bootstrap digest"):
        PREPARE(*artifact(tmp_path), tmp_path / "kit", bootstrap=bootstrap)
    assert not (tmp_path / "kit").exists()

def test_installed_expression_pack_and_matching_candidate(tmp_path):
    kit = tmp_path / "kit"
    wheel = tmp_path / "agentfem-0.5.5-py3-none-any.whl"
    wheel.write_bytes(b"branch wheel")
    args = artifact(tmp_path, expression=True)
    PREPARE(*args, kit, wheel=wheel)
    assert (kit / wheel.name).read_bytes() == wheel.read_bytes()
    assert (kit / "forms-v1/libffcx_expressions_abc.cp313-win_amd64.pyd").read_bytes() == b"fixture"
    with pytest.raises(ValueError, match="matching"):
        PREPARE(*args, tmp_path / "kit2", wheel=tmp_path / "agentfem-0.6-py3-none-any.whl")
    with pytest.raises(ValueError, match="digest"):
        PREPARE(*artifact(tmp_path, expression=True, binary=b"changed"), tmp_path / "kit3")


def test_integrated_wheel_keeps_client_and_verified_native_sources(tmp_path):
    import io
    from wheel.wheelfile import WheelFile

    client = tmp_path / "agentfem-0.5.5-py3-none-any.whl"
    root = "agentfem-0.5.5.dist-info/"
    extension = ".cp313-win_amd64.pyd"
    sources = {"agentfem/_hex_native.c": b"hex", "agentfem/_hill_surface.cpp": b"hill"}
    with WheelFile(client, "w") as package:
        for name, data in sources.items():
            package.writestr(name, data)
        package.writestr("agentfem/client.py", b"new")
        package.writestr(root + "WHEEL", b"Root-Is-Purelib: true\nTag: py3-none-any\n")

    def compiled(*, stale=False, missing=False):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as package:
            for name, data in sources.items():
                package.writestr(name, b"stale" if stale else data)
            package.writestr("agentfem/client.py", b"old")
            package.writestr(root + "WHEEL", b"Root-Is-Purelib: false\nTag: cp313-cp313-win_amd64\n")
            package.writestr("agentfem/_hex_native" + extension, b"hex bin")
            if not missing:
                package.writestr("agentfem/_hill_surface" + extension, b"hill bin")
        return content.getvalue()

    merge = BUILDER["accelerated_candidate"]
    filename, data = merge(client, compiled(), extension)
    assert filename == "agentfem-0.5.5-cp313-cp313-win_amd64.whl"
    path = tmp_path / filename
    path.write_bytes(data)
    with WheelFile(path) as package:
        assert package.read("agentfem/client.py") == b"new"
        assert package.read("agentfem/_hill_surface" + extension) == b"hill bin"
        assert package.read("agentfem/_hex_native" + extension) == b"hex bin"
        assert b"cp313-cp313-win_amd64" in package.read(root + "WHEEL")
        assert b"_hill_surface.cp313-win_amd64.pyd,sha256=" in package.read(root + "RECORD")
    with pytest.raises(ValueError, match="Native sources"):
        merge(client, compiled(stale=True), extension)
    with pytest.raises(ValueError, match="accelerators"):
        merge(client, compiled(missing=True), extension)
    with pytest.raises(ValueError, match="accelerators"):
        merge(client, compiled(), ".cp312-win_amd64.pyd")
