# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Review metadata cannot clear a numerical gate or silently follow a changed model."""

import csv
from hashlib import sha256
from pathlib import Path

import pytest

from validation.cast3m.review_cards import (
    HEADER, apply_revision, current_reviews, match_sources, read_cards, score,
)


def test_current_review_covers_installed_sources_and_in_tree_projects():
    library = Path(__file__).resolve().parents[1] / "validation" / "cast3m"
    cards = current_reviews()
    match_sources(cards, "platform", library)
    seen = set()
    with (library / "evidence/2026-12-30-observations/installed.tsv").open(
            encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["project"], row["variant"]
            assert key not in seen
            seen.add(key)
            assert cards[key[0]]["after_sha"] == row["script_sha256"], key
            failed = row["failed_names"].split(";") if row["failed_names"] else []
            assert len(failed) == int(row["failed"]), key
            assert int(row["passed"]) + len(failed) == int(row["checks"]) > 0
            assert row["verdict"] == ("rejected" if failed else "passed")
    assert {key[0] for key in seen} == set(cards)
    with (library / "evidence/2026-12-30-observations/recheck.tsv").open(
            encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            seen.remove((row["project"], row["variant"]))
            assert row["run_id"] and len(bytes.fromhex(row["result_sha256"])) == 32
    assert not seen


def test_edits_replay_the_frozen_inputs_and_keep_the_negative_controls():
    cards = current_reviews()
    root = Path(__file__).resolve().parents[1] / "validation/cast3m/evidence"
    with (root / "2026-12-29-editability/runs-followup.tsv").open(
            encoding="utf-8", newline="") as stream:
        prior = {(r["id"], r["variant"]): r for r in csv.DictReader(stream, delimiter="\t")}
    seen = set()
    with (root / "2026-12-30-observations/replayed.tsv").open(
            encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            label = row["set"], row["id"], row["variant"]
            assert label not in seen
            seen.add(label)
            legacy = row["role"] == "legacy_false_positive"
            if row["set"] == "edits":
                before = prior.pop(label[1:])
                assert before["role"] == row["role"]
                assert before["exit"] == row["exit"]
                assert set(before["failed"].split(";")) == set(row["failed"].split(";"))
                assert int(row["checks"]) >= int(before["checks"])
                if legacy or before["base_sha256"] == row["base_sha256"]:
                    assert before["script_sha256"] == row["script_sha256"]
            else:
                assert row["set"] == "controls" and not legacy
            if not legacy:
                assert row["base_sha256"] == cards[row["id"]]["after_sha"]
            if row["role"] == "baseline":
                assert row["script_sha256"] == row["base_sha256"]
            assert bool(row["result_sha256"]) == (row["exit"] != "1")
            assert bool(row["failed"]) == (row["exit"] == "3")
    assert not prior
    assert len(seen) == 190


def card(tmp_path, *, copies=1, **overrides):
    model = tmp_path / "bar" / "case.py"
    model.parent.mkdir()
    model.write_text("raise RuntimeError('do not run models during review')\n", encoding="utf-8")
    entry = dict.fromkeys(HEADER, "source observation")
    entry.update(case="bar", group="reference", before_sha="a"*64,
                 after_sha=sha256(model.read_bytes()).hexdigest(), before="33333333",
                 after="34444444", before_hold="H", after_hold="none",
                 after_anchor="do not run models")
    entry.update(overrides)
    path = tmp_path / "review.tsv"
    path.write_text("\t".join(HEADER) + "\n" + ("\t".join(entry.values()) + "\n") * copies,
                    encoding="utf-8")
    return read_cards(path)


def test_apply_only_the_reviewed_subset_without_mutating_previous_rows(tmp_path):
    previous = card(tmp_path)
    previous["untouched"] = dict(previous["bar"], case="untouched")
    before = previous["bar"]
    changed = dict(before, before=before["after"], before_anchor=before["after_anchor"],
                   before_sha=before["after_sha"], before_hold=before["after_hold"],
                   after_sha="c"*64)
    current = apply_revision(previous, {"bar": changed})
    assert current == {"bar": changed, "untouched": previous["untouched"]}
    assert previous["bar"] == before and previous["bar"] != changed
    for key in ("group", "before", "before_sha", "before_hold", "before_anchor"):
        with pytest.raises(ValueError, match="preceding review"):
            apply_revision(previous, {"bar": dict(changed, **{key: "stale"})})


def test_card_tracks_an_exact_revision_without_importing(tmp_path):
    rows = card(tmp_path, after_hold="V")
    match_sources(rows, "reference", tmp_path)
    assert score(rows["bar"]["after"]) == 31
    assert rows["bar"]["after_hold"] == "V"
    with pytest.raises(ValueError, match="coverage"):
        match_sources(rows, "reference", tmp_path / "missing")
    with pytest.raises(ValueError, match="source changed"):
        match_sources(rows, "reference", tmp_path, stage="before")


@pytest.mark.parametrize("options,reason", [
    ({"copies": 2}, "Duplicate"),
    ({"after": "44454444"}, "0–4"),
    ({"after_hold": "OK"}, "unknown"),
    ({"action": ""}, "Incomplete"),
    ({"after_sha": "a"*64}, "unchanged"),
    ({"after_anchor": "absent"}, "excerpt"),
])
def test_cannot_recycle_or_invent_a_review(tmp_path, options, reason):
    with pytest.raises(ValueError, match=reason):
        match_sources(card(tmp_path, **options), "reference", tmp_path)
