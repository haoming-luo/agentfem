# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Operator requests and install transactions, without an actual compiler."""
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest
import ufl

from agentfem import fields, mesh
from agentfem.backends import _compiled_forms as runtime, _form_builder, precompiled as pc


def entry(folder, name):
    module = "libffcx_forms_" + name
    binary = folder / (module + runtime.identity()["extension"])
    binary.write_bytes(name.encode())
    return {"module": module, "symbol": "form_" + name, "sha256": sha256(name.encode()).hexdigest()}


@pytest.fixture
def target(tmp_path, monkeypatch):
    root = tmp_path / "installed"
    root.mkdir()
    monkeypatch.setattr(runtime, "directory", lambda: root)
    monkeypatch.setattr(runtime, "_import_module", Mock())
    u = fields.scalar_unknown(mesh.rectangle((0., 0.), (1., 1.), (2, 2)))
    standard = u.test * ufl.dx
    fresh = u.trial * u.test * ufl.dx
    key = standard.signature()
    record = {"runtime": runtime.identity(), "forms": {key: entry(root, "a")},
              "groups": {g: [key] for g in runtime.SCOPES}}
    (root / "manifest.json").write_text(json.dumps(record))
    source = tmp_path / "reviewed"
    source.mkdir()
    payload = pc._record({fresh.signature(): entry(source, "b")})
    (source / "manifest.json").write_bytes(payload)
    return root, source, sha256(payload).hexdigest(), [fresh, standard, fresh]


def test_request_build_and_reuse(target, monkeypatch):
    root, source, pin, terms = target
    original = (root / "manifest.json").read_bytes()
    request = json.loads(json.dumps(pc.plan(terms)))
    assert request["missing"] == [terms[0].signature()]
    runtime._import_module.assert_not_called()

    def compile_once(batches, folder, cache):
        batch, = batches
        assert list(batch) == request["missing"]
        return {terms[0].signature(): entry(folder, "b")}

    builder = Mock(side_effect=compile_once)
    monkeypatch.setattr(_form_builder, "compile_batches", builder)
    with pytest.raises(ValueError, match="reviewed integrals"):
        pc.build(request, terms[:1], root / "out", cache=root)
    assert pc.build(request, reversed(terms), root / "out", cache=root) == pin
    assert pc.install(request, source, manifest_sha256=pin) == {"installed": 1, "reused": 0}
    assert pc.install(request, source, manifest_sha256=pin) == {"installed": 0, "reused": 1}
    assert runtime.probe(load=False) == {"kernels": 2, "modules": 2}
    assert pc.build(pc.plan(terms), terms, root / "unused", cache=root) is None
    assert builder.call_count == runtime._import_module.call_count == 1
    assert (root / "manifest.json").read_bytes() == original
    (root / "manifest.json").write_bytes(original + b" ")
    assert pc.plan(terms)["missing"] == request["missing"]
    with pytest.raises(ValueError, match="plan again"):
        pc.install(request, source, manifest_sha256=pin)


@pytest.mark.parametrize("fault", ["pin", "file", "abi", "collision", "wrong-key", "busy"])
def test_refuse_before_loading(target, fault):
    root, source, pin, terms = target
    request = pc.plan(terms)
    if fault == "pin":
        pin = "0"*64
    elif fault == "file":
        next(source.glob("libffcx*")).write_bytes(b"x")
    elif fault == "abi":
        request["runtime"]["platform"] = "other"
    elif fault == "collision":
        next_path = next(source.glob("libffcx*"))
        (root / next_path.name).write_bytes(b"unmanaged")
    elif fault == "wrong-key":
        request["missing"] = [terms[1].signature()]
    else:
        (root / ".supplement-install").mkdir()
    with pytest.raises((ValueError, RuntimeError), match="AFM-FORM-"):
        pc.install(request, source, manifest_sha256=pin)
    runtime._import_module.assert_not_called()
    assert runtime.probe(load=False)["kernels"] == 1


def test_failed_activation_preserves_coverage_and_can_retry(target):
    root, source, pin, terms = target
    request = pc.plan(terms)
    runtime._import_module.side_effect = RuntimeError("export mismatch")
    with pytest.raises(RuntimeError, match="export mismatch"):
        pc.install(request, source, manifest_sha256=pin)
    assert pc.plan(terms) == request
    assert not list(root.glob("supplement-*.json"))
    runtime._import_module.side_effect = None
    assert pc.install(request, source, manifest_sha256=pin)["installed"] == 1
    assert not pc.plan(terms)["missing"]
    (root / next(source.glob("libffcx*")).name).write_bytes(b"x")
    with pytest.raises(RuntimeError, match="INTEGRITY"):
        pc.plan(terms)


def test_two_independent_installs_not_lost_or_replaced(target, tmp_path):
    root, source, pin, terms = target
    other = [2 * terms[1]]
    second = pc.plan(other)
    folder = tmp_path / "second"
    folder.mkdir()
    payload = pc._record({other[0].signature(): entry(folder, "c")})
    (folder / "manifest.json").write_bytes(payload)
    pc.install(pc.plan(terms), source, manifest_sha256=pin)
    pc.install(second, folder, manifest_sha256=sha256(payload).hexdigest())
    assert not pc.plan(terms + other)["missing"]
    assert runtime.probe(load=False)["kernels"] == 3
    assert not (root / ".supplement-install").exists()
