# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The 0.6.3 boundary counts immutable inputs, not projects or successful exits."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "validation" / "cast3m"
EVIDENCE = ROOT / "evidence"
JOINT = EVIDENCE / "2026-12-30-joint"


def installed_binding(deck, assigned):
    """Resolve the frozen physical input, not just an equally successful project."""
    name = Path(deck).stem
    if name in {"ther1", "ther3"}:
        return "conduction", [f"--input {name}"]
    if assigned == "rubber_paths":
        load = {"Traction3D": "solid", "Cisaillementsimple": "shear",
                "Bitraction": "biaxial", "Traction": "tension"}[name.split("_")[-1]]
        return assigned, [f"--load {load}"]
    if assigned == "thermal_shock":
        return assigned, [f"--deck {deck}", f"--deck {deck} --full"]
    if assigned == "temperature_wave":
        return assigned, [f"--deck {name}"]
    return assigned or name, [""]


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def test_frozen_reference_ledger():
    raw = (ROOT / "inputs.csv").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == "cbe93c1d408b03e03b453e0ab321aede49267f917d0eb43005180dac7ba7b431"
    decks = rows(ROOT / "inputs.csv")
    ledger = rows(ROOT / "ledger.tsv")
    assert len(ledger) == len({d["input"] for d in decks}) == 164
    owners = {item["input"]: item["owner"] for item in rows(ROOT / "extension.csv")}
    for source, row in zip(decks, ledger, strict=True):
        assert (source["input"], source["sha256"]) == (row["input"], row["sha256"])
        initial = source["group"] if source["cohort"] == "baseline" else "initial-15"
        assert row["assignment"] == owners.get(row["input"], initial)
    assert Counter(row["receipt"] for row in ledger) == {
        "installed": 140, "joint": 13, "rebuilt-grid": 10, "control": 1,
    }


def test_receipts_are_not_promoted_or_counted_twice():
    installed = rows(EVIDENCE / "2026-12-30-observations" / "installed.tsv")
    runs = {row["project"] + ":" + row["variant"]: row for row in installed}
    assert len(runs) == len(installed) == 146
    last = json.loads((JOINT / "mac-058711e8.json").read_text(encoding="utf-8"))
    projects = {item["name"] + ":nominalbase": item for item in last["projects"]}
    heat = json.loads((JOINT / "cell-heat.json").read_text(encoding="utf-8"))["problems"]
    assigned = {item["input"]: item["project"] for item in rows(ROOT / "extension.csv")}
    for row in rows(ROOT / "ledger.tsv"):
        route, key = row["receipt"], row["paths"]
        if route == "installed":
            matched = [runs.pop(path) for path in key.split(";")]
            project, arguments = installed_binding(row["input"], assigned.get(row["input"]))
            assert {item["project"] for item in matched} == {project}
            assert [item["arguments"] for item in matched] == arguments
            ok = all(item["verdict"] == "passed" and not int(item["failed"]) for item in matched)
        elif route == "joint":
            matched = [projects.pop(path) for path in key.split(";")]
            assert all(item["deck_sha256"] == row["sha256"] for item in matched)
            ok = all(item["claims_passed"] and not item["claims_expected_outside"] for item in matched)
        elif route == "rebuilt-grid":
            problem = heat.pop(key)
            assert problem["deck_sha256"] == row["sha256"]
            ok = problem["passed"]
        else:
            assert (route, key, row["input"]) == ("control", "conduction:ther4", "ther4.dgibi")
            traces = EVIDENCE / "2026-12-30-traces" / "installed.json"
            ok = not json.loads(traces.read_text(encoding="utf-8"))["runs"]["ther4"]["failed"]
        assert row["decision"] == ("checked" if ok else "rejected"), row["input"]
        if not ok or route == "control" or row["input"].startswith("Contact") or row["input"] in {
            "chaboche2.dgibi", "test_sif_2d.dgibi", "equ_chaleur2D.dgibi", "testICT3.dgibi",
        }:
            assert row["scope"] not in {"", "-"}
    assert not projects and not heat
    assert {record["project"] for record in runs.values()} == {
        "cea", "limitT3", "mixed", "plasticite_poutre_console",
    }
    assert runs["limitT3:direct"]["failed_names"] == "max_mean_stress"
