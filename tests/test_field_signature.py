import json

import numpy as np
import pytest

from agentfem import learning


def signature(*, unit="Pa", components=("xx", "yy"), location="cell", layout="mesh-a"):
    return learning.FieldSignature(
        inputs=[learning.FieldEncoding("p", "input", "Pa", shape=())],
        outputs=[
            learning.FieldEncoding(
                "s",
                "output",
                unit,
                components,
                shape=(2, 3),
                metadata={"location": location},
            )
        ],
        layout=layout,
    )


def stress(q):
    return {"s": np.broadcast_to(q["p"][:, None, None], (len(q["p"]), 2, 3))}


def bind(fn=stress):
    return signature().bind(fn, revision="trial@1", signature=signature())


def test_roundtrip_conformance():
    contract = signature()
    doc = json.loads(json.dumps(contract.summary()))
    restored = learning.FieldSignature.from_summary(doc)
    assert contract.fingerprint == restored.fingerprint
    doc["outputs"][0]["metadata"]["location"] = "wrong"
    assert contract.fingerprint == restored.fingerprint
    predictor = bind()
    result = predictor.check({"p": np.arange(3.0)})
    assert result["compatible"] and result["model_id"] == predictor.model_id
    assert "accepted" not in result
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize(
    "other",
    [
        signature(unit="MPa"),
        signature(components=("yy", "xx")),
        signature(location="node"),
        signature(layout="mesh-b"),
    ],
)
def test_incompatible_before_execution(other):
    with pytest.raises(ValueError, match="Incompatible"):
        signature().bind(lambda _: pytest.fail(), revision="v", signature=other)


def test_permutation_and_independence_are_distinct():
    def coupled(q):
        return stress({"p": q["p"] - np.mean(q["p"])})

    report = bind(coupled).check({"p": np.array([1.0, 2.0, 3.0])})
    assert report["checks"]["reverse"]["s"]
    assert not report["compatible"] and not report["checks"]["individual"]["s"]

    def ordered(q):
        return stress({"p": np.arange(len(q["p"]))})

    assert not bind(ordered).check({"p": np.arange(3.0)})["checks"]["reverse"]["s"]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"p": 1.0},
        {"p": [np.nan]},
        {"p": np.zeros((3, 1))},
        {"p": np.ma.array([4.0, 3.0], mask=[True, False])},
        {"p": [1.0], "label": [7.0]},
    ],
)
def test_bad_input_not_executed(bad):
    with pytest.raises(ValueError):
        bind(lambda _: pytest.fail())(bad)


def test_no_aliases_or_changes():
    x = np.arange(3.0)
    cache = np.zeros((3, 2, 3))

    def predict(q):
        assert not q["p"].flags.writeable
        return {"s": cache}

    model = bind(predict)
    out = model({"p": x})
    cache.fill(1)
    assert not out["s"].any() and x.flags.writeable
    model.signature.outputs[0].metadata["location"] = "node"
    with pytest.raises(ValueError, match="changed"):
        model({"p": x})


def test_contract_error_cannot_be_silently_converted():
    with pytest.raises(ValueError):
        bind(lambda _: {"s": np.ones((3, 3, 2))})({"p": np.arange(3.0)})
    with pytest.raises(ValueError):
        signature(unit=None)
    with pytest.raises(ValueError):
        signature(components=("xx",))
    with pytest.raises(ValueError):
        bind().check({"p": np.arange(3.0)}, rtol=np.inf)
