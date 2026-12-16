# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check copyable project instructions without executing a case."""

from pathlib import Path
import re
import shlex

from agentfem._task_discovery import task_record
from agentfem.cli import build_parser


ROOT = Path(__file__).resolve().parents[1]


def test_task_example_creates_only_the_selected_project():
    guide = (ROOT / "docs/workflow_usability.md").read_text(encoding="utf-8")
    parser = build_parser()
    blocks = re.findall(r"```bash\n(.*?)```", guide, re.S)
    (example,) = [block for block in blocks if "agentfem capabilities --task" in block]
    commands = [
        parser.parse_args(shlex.split(line)[1:])
        for line in example.splitlines()
        if line.startswith("agentfem ")
    ]
    (query,) = [args.task for args in commands if getattr(args, "task", None)]
    (project,) = [args for args in commands if args.command == "init"]
    (run,) = [args for args in commands if args.command == "run"]
    assert project.template == task_record(query)["matches"][0]["template"]
    assert run.project == project.path


def test_template_followups_use_explicit_paths_not_mutable_pointers():
    parser = build_parser()
    cases = sorted((ROOT / "src/agentfem/templates").glob("*/case.py"))
    assert cases
    for case in cases:
        guide = case.with_name("AGENTS.md").read_text(encoding="utf-8")
        assert "outputs/latest.json" not in guide, case
        commands = [
            parser.parse_args(shlex.split(command))
            for command in re.findall(r"`agentfem ([^`]+)`", guide)
        ]
        readers = [
            args for args in commands if args.command in {"show", "inspect", "diagnose"}
        ]
        assert any(args.command in {"show", "inspect"} for args in readers), case
        assert all(args.path and args.path != "latest" for args in readers), case
