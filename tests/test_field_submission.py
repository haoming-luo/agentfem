# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One-way field submissions for modest public challenges."""

from dataclasses import replace
import json

import numpy as np
import pytest
from agentfem import datasets, learning


def contract(unit="N"):
    return learning.FieldSignature(
        inputs=(learning.FieldEncoding("load", "input", unit, shape=()),),
        outputs=(learning.FieldEncoding("movement", "output", "m", shape=(2,)),),
        layout="line-both-ends",
    )


def inputs():
    return {"load": np.array([2.0, 3.0, 4.0, 5.0])}


def displacement(q):
    return {"movement": q["load"][:, None] * np.array([0.0, 3.0])}


def submit():
    s = contract()
    return s.bind(displacement, revision="revision-1", signature=s).submit(inputs())


def test_receipt_replays_by_exact_request_never_by_row_index(tmp_path):
    table = submit()
    pin = table.fingerprint
    assert table.input_names == ("load",)
    assert table.output_names == ("movement",)
    assert not table.coordinates and not table.parameters
    table.write(tmp_path)
    loaded = datasets.ScientificFieldDataset.read(tmp_path)
    model = contract().bind_submission(loaded, expected_fingerprint=pin)
    assert model.model_id != table.metadata["model_id"]
    loaded.fields["movement"][:] = 0
    assert model.check(inputs())["compatible"]
    for x in ([5.0, 4.0], [3.0, 3.0, 2.0]):
        q = {"load": np.array(x)}
        np.testing.assert_array_equal(model(q)["movement"], displacement(q)["movement"])
    for x in ([4.5], [2]):
        with pytest.raises(ValueError, match="not submitted"):
            model({"load": np.array(x)})


def test_cannot_submit_duplicate_requests_or_incompatible_predictions():
    s = contract()
    with pytest.raises(ValueError, match="Duplicate"):
        s.bind(displacement, revision="v", signature=s).submit({"load": np.ones(3)})
    with pytest.raises(ValueError, match="independence"):
        s.bind(
            lambda q: displacement({"load": q["load"] - q["load"].mean()}),
            revision="c",
            signature=s,
        ).submit(inputs())


def test_submission_requires_reviewers_identity_and_matching_physics():
    data = submit()
    with pytest.raises(ValueError, match="fingerprint"):
        contract().bind_submission(data, expected_fingerprint="")
    with pytest.raises(ValueError, match="signature"):
        contract("MN").bind_submission(data, expected_fingerprint=data.fingerprint)
    for forged in (
        replace(data, case_ids=data.case_ids[::-1]),
        replace(
            data, encodings=(*data.encodings[:1], {**data.encodings[1], "unit": "mm"})
        ),
        replace(data, metadata={**data.metadata, "model_id": "unknown"}),
        replace(data, masks={"movement": np.zeros((4, 2), dtype=bool)}),
        replace(data, parameters={"extra": np.ones(4)}),
    ):
        with pytest.raises(ValueError, match="submission"):
            contract().bind_submission(forged, expected_fingerprint=forged.fingerprint)


def test_submission_is_frozen_even_for_unopened_requests():
    data = submit()
    pin = data.fingerprint
    data.fields["movement"][-1, -1] += 1e-5
    with pytest.raises(ValueError, match="fingerprint"):
        contract().bind_submission(data, expected_fingerprint=pin)


def test_submission_is_not_a_live_predictor_or_a_reference():
    data = submit()
    s = contract()
    replay = s.bind_submission(data, expected_fingerprint=data.fingerprint)
    with pytest.raises(ValueError, match="Cannot submit"):
        replay.submit(inputs())
    for kwargs in (
        {"model": replay},
        {
            "reference": replay,
            "model": s.bind(displacement, signature=s, revision="new"),
        },
    ):
        with pytest.raises(ValueError, match="not deployment"):
            learning.route_fields(
                {}, **kwargs, policy_id="disabled", check=None, domain=None
            )


@pytest.mark.parametrize("sampled", (True, False))
def test_no_missing_or_unplanned_cases_when_scoring_a_submission(sampled):
    s = contract()

    def q(ids):
        return {"load": np.array(ids, dtype=float)}

    def sample(ids):
        return ids, q(ids), displacement(q(ids))

    parts = {
        "training": ["1"],
        "validation": ["2", "3"],
        "calibration": ["4", "5"],
        "test": ["6"],
    }
    args = dict(
        training_ids=parts["training"],
        validation=sample(parts["validation"]),
        calibration_ids=parts["calibration"],
        test_ids=parts["test"],
        limits={"movement": {"worst_l2": 0.02}},
        objective=("movement", "worst_l2"),
        coverage=0.5,
        load_calibration=sample,
    )
    batches = {k: q(ids) for k, ids in parts.items()}
    for n in (6, 8, 7):
        batch = q(range(2, n))
        data = (
            s.submit_samples(batch, displacement(batch), revision="external-source")
            if sampled
            else s.bind(displacement, revision="toy", signature=s).submit(batch)
        )
        models = {
            "table": s.bind_submission(data, expected_fingerprint=data.fingerprint)
        }
        with pytest.raises(ValueError, match="partition_inputs"):
            learning.evaluate_fields(models, **args)
        if n != 7:
            with pytest.raises(ValueError, match="planned"):
                learning.evaluate_fields(models, partition_inputs=batches, **args)
            continue
        frozen = learning.evaluate_fields(models, partition_inputs=batches, **args)
        confirmed = learning.evaluate_fields(
            models,
            partition_inputs=batches,
            **args,
            expected_plan=frozen["plan_id"],
            load_test=sample,
        )
        assert confirmed["accepted"]
        assert confirmed["submissions"]["table"]["scope"] == "submitted_answers_only"
        assert confirmed["submissions"]["table"]["dataset"] == data.fingerprint
        evidence = confirmed["submissions"]["table"]
        assert evidence.get("source") == ("sampled_fields" if sampled else None)
        summary = learning.field_review_summary(
            confirmed, expected_evaluation=confirmed["evaluation_id"]
        )
        assert summary["scope"] == "submitted_answers_only"


@pytest.mark.parametrize(
    "archive", ["../data/arrays.npz", "/tmp/arrays.npz", r"..\data\arrays.npz"]
)
def test_field_data_cannot_redirect_review_to_another_directory(archive, tmp_path):
    path = submit().write(tmp_path / "data")
    payload = json.loads(path.read_text())
    payload["storage"]["arrays"] = archive
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="local"):
        datasets.ScientificFieldDataset.read(path)


def test_existing_fields_need_neither_runtime_nor_invented_batch_checks(tmp_path):
    spec = contract()
    x = inputs()
    y = displacement(x)
    data = spec.submit_samples(x, y, revision="offline-r1")
    assert data.metadata["source"] == "sampled_fields"
    assert "author_checks" not in data.metadata
    pin = data.fingerprint
    y["movement"][:] = -99
    x["load"][:] = 22
    data.write(tmp_path)
    restored = datasets.ScientificFieldDataset.read(tmp_path)
    replay = spec.bind_submission(restored, expected_fingerprint=pin)
    restored.fields["movement"][:] = -99
    q = {"load": np.array([4.0, 2.0])}
    np.testing.assert_array_equal(replay(q)["movement"], displacement(q)["movement"])
    with pytest.raises(ValueError, match="not submitted"):
        replay({"load": np.array([4.5])})
    with pytest.raises(ValueError, match="Cannot submit"):
        replay.submit(inputs())
    with pytest.raises(ValueError, match="not deployment"):
        learning.route_fields(
            {}, model=replay, policy_id="disabled", check=None, domain=None
        )
    for patch in (
        {"source": "callable"},
        {"author_checks": submit().metadata["author_checks"]},
        {"source": None},
        {"model_id": "spoof"},
    ):
        bad = replace(data, metadata={**data.metadata, **patch})
        with pytest.raises(ValueError, match="submission"):
            spec.bind_submission(bad, expected_fingerprint=bad.fingerprint)


def test_sampled_answers_validate_whole_batch_including_unopened_cases():
    spec = replace(contract(), output_bounds={"movement": (0, 15)})

    def send(x, y, revision="trial"):
        return spec.submit_samples(x, y, revision=revision)

    x = inputs()
    y = displacement(x)
    data = send(x, y)
    for request, answers, rev in (
        (x, y, " "),
        ({"load": np.ones(4)}, y, "trial"),
        (x, {"movement": np.zeros((3, 2))}, "trial"),
        (x, {"movement": np.full((4, 2), np.nan)}, "trial"),
        (x, {"movement": np.ma.array(y["movement"])}, "trial"),
        (x, {**y, "unrequested": np.zeros(4)}, "trial"),
    ):
        with pytest.raises(ValueError):
            send(request, answers, rev)
    y["movement"][-1, 1] += 1.0
    with pytest.raises(learning.FieldBoundsError):
        send(x, y)
    data.fields["movement"][-1, 1] += 1.0
    with pytest.raises(learning.FieldBoundsError):
        spec.bind_submission(data, expected_fingerprint=data.fingerprint)


@pytest.mark.parametrize("sampled", [True, False])
def test_bounded_exchange_uses_reviewers_inputs_before_opening_the_archive(
    tmp_path, monkeypatch, sampled
):
    import zipfile

    sig = contract()
    x = inputs()
    data = (
        sig.submit_samples(x, displacement(x), revision="solver")
        if sampled
        else submit()
    )
    data.write(tmp_path)
    options = dict(expected_fingerprint=data.fingerprint, requests=x, max_bytes=65536)
    reverse = {"load": x["load"][::-1]}
    replay = sig.read_submission(tmp_path, **{**options, "requests": reverse})
    assert replay.sampled is sampled
    np.testing.assert_array_equal(
        replay(reverse)["movement"], displacement(reverse)["movement"]
    )
    assert (
        replay.model_id
        == sig.bind_submission(data, expected_fingerprint=data.fingerprint).model_id
    )
    monkeypatch.setattr(
        zipfile, "ZipFile", lambda *a, **k: pytest.fail("premature archive access")
    )
    for change in (
        {"requests": {"load": np.array([2.0, 3.0, 4.0, 6.0])}},
        {"requests": {"load": np.array([2.0, 3.0, 3.0, 5.0])}},
        {"expected_fingerprint": "0" * 64},
        {"max_bytes": False},
        {"max_bytes": 1},
        {"max_bytes": -1},
    ):
        with pytest.raises(ValueError):
            sig.read_submission(tmp_path, **{**options, **change})
    with pytest.raises(ValueError):
        contract("kN").read_submission(tmp_path, **options)


@pytest.mark.parametrize(
    "issue",
    [
        "extra_file",
        "symlink",
        "duplicate_key",
        "wrong_summary",
        "alias",
        "extra_array",
        "duplicate_member",
        "object",
        "wrong_shape",
        "missing_member",
        "trailing_bytes",
        "compressed_budget",
        "nan",
        "extra_metadata",
        "bad_archive",
        "wrong_storage",
    ],
)
def test_bounded_exchange_rejects_ambiguous_or_incomplete_answers(tmp_path, issue):
    import io
    import zipfile

    sig = contract()
    data = submit()
    x = inputs()
    if issue == "compressed_budget":
        x = {"load": np.arange(2000.0)}
        sig = learning.FieldSignature(
            inputs=contract().inputs,
            outputs=(learning.FieldEncoding("u", "output", "m", shape=(100,)),),
            layout="line-100",
        )
        data = sig.submit_samples(x, {"u": np.ones((2000, 100))}, revision="large")
    folder = tmp_path / "answers"
    path = data.write(folder)
    record = json.loads(path.read_text())
    archive = folder / "arrays.npz"
    if issue == "extra_file":
        (folder / "not-for-review.txt").write_text("not reviewed")
    elif issue == "symlink":
        original = tmp_path / "original.json"
        path.rename(original)
        try:
            path.symlink_to(original)
        except OSError:
            pytest.skip("Local filesystem forbids symlinks")
    elif issue == "duplicate_key":
        path.write_text('{"case_count":4,' + path.read_text()[1:])
    elif issue == "bad_archive":
        archive.write_bytes(b"invalid")
    elif issue == "compressed_budget":
        assert path.stat().st_size + archive.stat().st_size < 500_000
    elif issue in {"alias", "wrong_storage", "wrong_summary", "extra_metadata", "nan"}:
        if issue == "alias":
            record["storage"]["keys"]["fields"]["load"] = "fields_1"
        elif issue == "wrong_storage":
            record["storage"]["arrays"] = "../arrays.npz"
        elif issue == "wrong_summary":
            record["field_arrays"]["movement"]["shape"] = [4, 3]
        elif issue == "nan":
            record["case_count"] = float("nan")
        else:
            record["ignored_author_note"] = "not part of a scientific fingerprint"
        path.write_text(json.dumps(record))
    else:
        with zipfile.ZipFile(archive) as z:
            entries = {key: z.read(key) for key in z.namelist()}
        if issue == "extra_array":
            entries["extra.npy"] = entries["fields_0.npy"]
        elif issue == "missing_member":
            entries.pop("fields_0.npy")
        elif issue == "trailing_bytes":
            entries["fields_0.npy"] += b"suffix"
        elif issue in {"object", "wrong_shape"}:
            buf = io.BytesIO()
            np.save(
                buf, np.ones((4,), dtype=object) if issue == "object" else np.zeros(5)
            )
            entries["fields_0.npy"] = buf.getvalue()
        with zipfile.ZipFile(archive, "w") as z:
            for name, b in entries.items():
                z.writestr(name, b)
            if issue == "duplicate_member":
                with pytest.warns(UserWarning):
                    z.writestr("fields_0.npy", entries["fields_0.npy"])
    with pytest.raises(ValueError):
        sig.read_submission(
            folder, requests=x, expected_fingerprint=data.fingerprint, max_bytes=500_000
        )


def test_dataset_cannot_drop_a_mask_before_fingerprinting():
    data = submit()
    with pytest.raises(ValueError, match="[Mm]asked"):
        replace(
            data,
            fields={
                **data.fields,
                "load": np.ma.array(data.fields["load"], mask=[1, 0, 0, 0]),
            },
        )
