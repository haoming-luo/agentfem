# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build on one host and exercise a pinned supplement on a separate consumer."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from agentfem.backends import _compiled_forms as pack, precompiled
from agentfem.backends.precompiled import problem_integrals
if __package__:
    from . import second_order
    from .coupled_fields import model
    from . import mixed_equations as mixed
else:
    import second_order
    from coupled_fields import model
    import mixed_equations as mixed


def integrals():
    # Use the same small mesh to enumerate signatures for every refinement.
    yield from second_order.terms()
    for k, source in ((1, 1), (2, 2), (0, 1)):
        step, exact, measure = model(2, k, source)
        values = tuple(step.problem.unknown.snapshots().values())
        yield from problem_integrals(step.problem, measure=measure, totals=(sum(values),),
                                     norms=(v-r for v, r in zip(values, exact, strict=True)))
    for factory in (mixed.coupled, mixed.stokes, mixed.fourth):
        problem, exact, dx = factory(2)
        values = tuple(problem.unknown.snapshots().values())
        norms, totals = mixed.observables(values, exact, flow=factory is mixed.stokes)
        yield from problem_integrals(problem, measure=dx, norms=norms, totals=totals)


def prepare(cache, transfer):
    from build_forms import build

    build(pack.directory(), cache)
    request = precompiled.plan(integrals())
    assert request["missing"]
    digest = precompiled.build(request, integrals(), transfer / "delta", cache=cache)
    shutil.copytree(pack.directory(), transfer / "base")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
        print("base=" + request["base"], file=outputs)
        print("delta=" + digest, file=outputs)
    print("Builder:", request["runtime"], len(request["missing"]), "new kernels")


def accept(transfer):
    import ffcx.codegeneration.jit as jit
    from verify_installed import guard

    guard("windows")
    jit.compile_forms = jit.compile_expressions = reject
    root = pack.directory()
    shutil.copytree(transfer / "base", root)
    original = (root / "manifest.json").read_bytes()
    assert hashlib.sha256(original).hexdigest() == os.environ["BASE_DIGEST"]
    before = pack.probe(load=False)
    request = precompiled.plan(integrals())
    count = len(request["missing"])
    assert count
    # The unmodified standard pack must refuse this new problem before state changes.
    step, _, _ = model(2, 1, 1)
    try:
        step.solve_result()
    except pack.UnsupportedForm as exc:
        assert any(k in str(exc) for k in request["missing"]) and not step.completed_steps
    else:
        raise AssertionError("Missing integral was not rejected")
    digest = os.environ["DELTA_DIGEST"]
    delta = transfer / "delta"
    # A mismatched delivery must leave the consumer ready for a clean retry.
    try:
        precompiled.install(request, delta, manifest_sha256="0" * 64)
    except ValueError as exc:
        assert "AFM-FORM-INTEGRITY" in str(exc)
    else:
        raise AssertionError("Untrusted supplement was accepted")
    assert pack.probe(load=False) == before
    assert precompiled.plan(integrals())["missing"] == request["missing"]
    first = precompiled.install(request, delta, manifest_sha256=digest)
    again = precompiled.install(request, delta, manifest_sha256=digest)
    assert first == {"installed": count, "reused": 0}
    assert again == {"installed": 0, "reused": count}
    assert not precompiled.plan(integrals())["missing"]
    assert (root / "manifest.json").read_bytes() == original
    after = pack.probe(load=False)
    assert after["kernels"] == before["kernels"] + count
    record = dict(before=before, after=after, first=first, again=again,
                  request=request, manifest_sha256=digest)
    Path("operators.json").write_text(json.dumps(record))
    print("Consumer:", before, after, first, again)


def reject(*args, **kwargs):
    raise AssertionError("Consumer attempted runtime compilation")


if __name__ == "__main__":
    if sys.argv[1] == "install":
        accept(Path(sys.argv[2]))
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]))
