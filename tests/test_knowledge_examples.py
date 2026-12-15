# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json

import build_knowledge as knowledge


def test_minimal_examples_reject_broken_python_and_unknown_languages():
    path = knowledge.CARD_DIR / "scientific_verification.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    usage = card["usage"]
    usage["minimal_example"] = "result.verify().require()."
    usage.pop("minimal_example_language", None)
    errors = knowledge._validate_card(path, card, set(card["verification"]["benchmarks"]))
    assert any("usage.minimal_example: invalid Python on line 1" in e for e in errors)

    usage["minimal_example_language"] = "pythno"
    errors = knowledge._validate_card(path, card, set(card["verification"]["benchmarks"]))
    assert any("usage.minimal_example_language" in e for e in errors)


def test_reference_preserves_python_shell_and_prose_examples():
    languages = {
        "scientific_verification": "python",
        "abaqus_reviewed_migration": "bash",
        "biharmonic_split_operators": "text",
    }
    for name, language in languages.items():
        path = knowledge.CARD_DIR / f"{name}.json"
        card = json.loads(path.read_text(encoding="utf-8"))
        source = card["usage"]["minimal_example"].rstrip()
        reference = knowledge.build_reference([(path, card)], [])
        assert f"```{language}\n{source}\n```" in reference
