# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check human review evidence. Never infer engineering quality from Python syntax."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re

DIMENSIONS = "AGMBSOVE"
HEADER = ("case group before_sha before before_hold strength gap before_anchor next_check "
          "after_sha after after_hold action after_anchor limitation").split()


def score(digits):
    if not re.fullmatch(r"[0-4]{8}", digits):
        raise ValueError(f"Expected one 0–4 score for each of {DIMENSIONS}: {digits!r}")
    return sum(map(int, digits))


def read_cards(path):
    cards = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError("Unexpected review columns or order.")
        for item in reader:
            if None in item or not all(v and v.strip() for v in item.values()):
                raise ValueError(f"Incomplete review at line {reader.line_num}.")
            key = item["case"]
            if key in cards:
                raise ValueError(f"Duplicate case: {key}")
            for stage in ("before", "after"):
                score(item[stage])
                if not re.fullmatch("[0-9a-f]{64}", item[stage + "_sha"]):
                    raise ValueError(f"{key}: invalid {stage} digest.")
                if not re.fullmatch("none|[FHVR]+", item[stage + "_hold"]):
                    raise ValueError(f"{key}: unknown {stage} hold.")
            if item["before_sha"] == item["after_sha"] and (
                item["before"] != item["after"] or item["before_hold"] != item["after_hold"]
            ):
                raise ValueError(f"{key}: unchanged source; record a correction separately.")
            cards[key] = item
    if not cards:
        raise ValueError("No reviews.")
    return cards


def apply_revision(cards, changes):
    """Keep each untouched row and require an exact handoff for every revised case."""
    revised = cards.copy()
    for name, row in changes.items():
        previous = cards.get(name)
        if (not previous or row["group"] != previous["group"]
                or any(previous["after" + key] != row["before" + key]
                       for key in ("_sha", "_anchor", "_hold", ""))):
            raise ValueError(f"{name}: revision does not match its preceding review.")
        revised[name] = row
    return revised


def match_sources(cards, group, directory, stage="after"):
    """Require one current card for every direct project; do not import the cases."""
    expected = {k for k, row in cards.items() if row["group"] == group}
    files = {p.parent.name: p for p in directory.glob("*/case.py")}
    if not expected or expected != files.keys():
        raise ValueError(f"{group}: check project coverage: {sorted(expected ^ files.keys())}")
    for key, path in files.items():
        data = path.read_bytes()
        if sha256(data).hexdigest() != cards[key][stage + "_sha"]:
            raise ValueError(f"{key}: source changed; review again.")
        if cards[key][stage + "_anchor"] not in data.decode("utf-8"):
            raise ValueError(f"{key}: review excerpt not found.")


def current_reviews(*, through=None):
    """Follow the explicit review chain; never guess order by directory date."""
    root = Path(__file__).with_name("evidence")
    first, *updates = (root / "review-series.txt").read_text(encoding="utf-8").splitlines()
    if through is not None:
        series = [first, *updates]
        updates = series[1:series.index(through)+1]
    cards = read_cards(root / first)
    for path in updates:
        cards = apply_revision(cards, read_cards(root / path))
    return cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, nargs="?",
                        help="First review TSV. Omit to use the current review series.")
    parser.add_argument("group")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=("before", "after"), default="after")
    parser.add_argument("--revision", type=Path, action="append", default=[],
                        help="Apply a reviewed subset in order; reject stale scores or digests.")
    args = parser.parse_intermixed_args()
    cards = read_cards(args.ledger) if args.ledger else current_reviews()
    for update in args.revision:
        cards = apply_revision(cards, read_cards(update))
    match_sources(cards, args.group, args.directory, args.stage)
    selected = [r for r in cards.values() if r["group"] == args.group]
    held = [r["case"] for r in selected if r[args.stage + "_hold"] != "none"]
    print(f"{len(selected)} sources matched; review holds: {held}")


if __name__ == "__main__":
    main()
