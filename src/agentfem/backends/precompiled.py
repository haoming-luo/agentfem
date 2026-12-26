# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan reviewed UFL integrals, build on a matching host and install by pinned digest.

No implicit code generation or project imports. The planning result is plain
JSON data; the builder must independently supply the reviewed UFL objects.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import ufl

from .._atomic_text import atomic_write_text
from ..forms import _operator_signature
from . import _compiled_forms as pack
from ._form_pack import binding_digest, checked_binary

__all__ = ["problem_integrals", "plan", "build", "install"]


def problem_integrals(problem, *, measure=None, norms=(), totals=()):
    """Collect a reviewed problem's solve and scalar checks without solving it.

    Pass a linear problem, SecondOrderSystem or nonlinear problem on a small mesh
    with the target elements. Use the same expressions as l2_norm/integral.
    """
    from ..operators import SecondOrderSystem
    from ..problems import LinearSystemProblem, NonlinearVariationalProblem
    from ._newton import automatic_tangent

    if measure is None:
        measure = ufl.dx
    if isinstance(problem, LinearSystemProblem):
        yield problem.system.lhs_form()
        yield problem.system.rhs_form()
    elif isinstance(problem, SecondOrderSystem):
        from ._serial_dynamics import weighted_integrals

        problem.check()
        for op in (problem.M, problem.C, problem.K):
            if op is not None:
                for _, kernel in weighted_integrals(op.expression):
                    yield kernel
        # Energy diagnostics assemble the original, unweighted-by-time forms.
        yield problem.M.expression
        yield problem.K.expression
        if problem.F is not None:
            yield problem.F.expression
    elif isinstance(problem, NonlinearVariationalProblem):
        yield problem.residual_form
        tangent = problem.jacobian_form
        yield tangent if tangent is not None else automatic_tangent(problem.residual_form, problem.solution)
    else:
        raise TypeError("Expected a linear system, second-order system or nonlinear variational problem.")
    for error in norms:
        yield ufl.inner(error, error)*measure
    for value in totals:
        yield value*measure


def _integrals(expressions):
    for form in expressions:
        for integral in form.integrals():
            normalized, _ = pack.signature(ufl.Form([integral]))
            yield _operator_signature(normalized), normalized


def _base(root):
    return hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()


def plan(integrals):
    """Report all required and missing integral keys without solving or compiling.

    Pass problem_integrals(problem, ...) or an iterable of UFL forms. This
    inventories operators, not solver options or correctness of the physics.
    """
    root = pack.directory().resolve()
    required = {key for key, _ in _integrals(integrals)}
    if not required:
        raise ValueError("AFM-FORM-REQUEST: expected at least one integral.")
    installed, modules = pack._manifest(root)
    runtime = pack.identity()
    for name in {installed[key]["module"] for key in required & installed.keys()}:
        checked_binary(root, name, runtime["extension"], modules[name][0])
    return {"schema": 1, "runtime": runtime, "base": _base(root),
            "required": sorted(required), "missing": sorted(required - installed.keys())}


def _record(entries):
    groups = {pack.EXTRA: sorted(entries)}
    return json.dumps({"runtime": pack.identity(), "forms": entries, "groups": groups,
                       "bindings_sha256": binding_digest(entries, groups)},
                      sort_keys=True, separators=(",", ":")).encode()


def _request(request):
    if not isinstance(request, dict) or request.get("schema") != 1 or request.get("runtime") != pack.identity():
        raise ValueError("AFM-FORM-ABI: request needs a matching builder and runtime.")
    for field in ("required", "missing"):
        items = request.get(field)
        if not isinstance(items, list) or not all(isinstance(k, str) for k in items) or items != sorted(set(items)):
            raise ValueError(f"AFM-FORM-REQUEST: invalid {field} keys.")
    keys = request["missing"]
    if not request["required"] or not request.get("base") or not set(keys).issubset(request["required"]):
        raise ValueError("AFM-FORM-REQUEST: invalid missing keys.")
    return keys


def build(request, integrals, destination, *, cache):
    """Compile only requested keys on a trusted matching builder. Return the manifest SHA-256.

    Use a private build cache. A satisfied request returns None without
    creating files or invoking FFCx. Never execute a submitted case to build it.
    """
    keys = _request(request)
    if not keys:
        return None
    selected = dict(_integrals(integrals))
    if sorted(selected) != request["required"]:
        raise ValueError("AFM-FORM-REQUEST: reviewed integrals differ from target.")
    from ._form_builder import compile_batches

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    batches = ({key: selected[key] for key in keys[i:i+8]} for i in range(0, len(keys), 8))
    payload = _record(compile_batches(batches, destination, Path(cache)))
    pack._supplement_index(payload)
    (destination / "manifest.json").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _stage(root, source, name, suffix, digest):
    # Publish only complete files. A failed install can safely retry in place.
    target = root / (name + suffix)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes((source / target.name).read_bytes())
            checked_binary(staged.parent, name, suffix, digest)
            os.link(staged, target)
    return checked_binary(root, name, suffix, digest)


def install(request, source, *, manifest_sha256):
    """Install additional operators from a reviewed builder, never from a case.

    Obtain manifest_sha256 independently from the trusted build. Existing
    standard files are immutable. Only publish after every export is verified.
    """
    keys = _request(request)
    source = Path(source).resolve()
    payload = (source / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest_sha256:
        raise ValueError("AFM-FORM-INTEGRITY: expected trusted manifest digest.")
    extra, binaries = pack._supplement_index(payload)
    if sorted(extra) != keys:
        raise ValueError("AFM-FORM-REQUEST: bundle differs from requested keys.")
    root = pack.directory().resolve()
    lock = root / ".supplement-install"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError("AFM-FORM-BUSY: installation already in progress.") from exc
    try:
        if _base(root) != request["base"]:
            raise ValueError("AFM-FORM-REQUEST: standard pack changed; plan again.")
        installed, modules = pack._manifest(root)
        if not (set(request["required"]) - installed.keys()) and all(
            installed[key] == extra[key] for key in keys
        ):
            pack.probe(load=False)
            return {"installed": 0, "reused": len(keys)}
        if (sorted(set(request["required"]) - installed.keys()) != keys
                or installed.keys() & extra.keys() or modules.keys() & binaries.keys()):
            raise ValueError("AFM-FORM-REQUEST: installed coverage changed; plan again.")
        suffix = pack.identity()["extension"]
        for name, (digest, _) in binaries.items():
            checked_binary(source, name, suffix, digest)
        for name, (digest, exports) in binaries.items():
            binary = _stage(root, source, name, suffix, digest)
            pack._import_module(binary, name, digest, exports)
        path = pack._supplement(root, request["base"])
        previous = pack._supplement_index(path.read_bytes())[0] if path.exists() else {}
        atomic_write_text(path, _record(previous | extra).decode())
        pack._load.cache_clear()
        return {"installed": len(keys), "reused": 0}
    finally:
        lock.rmdir()
