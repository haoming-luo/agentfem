# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Guard the pre-tag window and prepare the first development change offline."""

import argparse
from difflib import unified_diff
import json
from pathlib import Path
import re
import subprocess
import tomllib

import release_gate as gate


def _git(*args, **kwargs):
    return subprocess.run(
        ["git", *args], cwd=gate.ROOT, check=True, stdout=subprocess.PIPE, **kwargs
    ).stdout


def _diff(path, new, *, create=False):
    name = path.relative_to(gate.ROOT).as_posix()
    old = "" if create else path.read_text(encoding="utf-8")
    return "".join(
        unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            "/dev/null" if create else "a/" + name,
            "b/" + name,
        )
    )


def _replace_line(text, old, new):
    # Preserve all unrelated metadata, including the contract's original formatting.
    if text.splitlines().count(old) != 1:
        raise ValueError(f"Expected a single {old!r} line.")
    return re.sub(f"(?m)^{re.escape(old)}$", new, text)


def prepare(*, base=None):
    """Return a checked patch without editing the release tree or its artifacts."""
    version = gate.check_versions()
    stable = re.fullmatch(r"(\d+\.\d+)\.(\d+)", version)
    if not stable:
        return b""
    if base is not None:
        previous = tomllib.loads(_git("show", f"{base}:pyproject.toml").decode())
        if previous["project"]["version"] == version:
            raise ValueError(
                f"The base already declares stable {version}, even if the tag is pending. "
                "Merge the development handoff first, then update this branch."
            )

    contract = gate.check_release_contract()
    if contract.get("channel") != "stable":
        raise ValueError("A final version requires a stable contract.")
    target = f"{stable[1]}.{int(stable[2]) + 1}.dev0"
    destination = gate.release_contract_path(target)
    if destination.exists():
        raise ValueError(f"Refusing to replace {destination.name}.")
    template = gate.release_contract_path().read_text(encoding="utf-8")
    updated = _replace_line(
        template,
        f'  "target_version": "{version}",',
        f'  "target_version": "{target}",',
    )
    updated = _replace_line(
        updated, '  "channel": "stable",', '  "channel": "development",'
    )
    if json.loads(updated) != dict(
        contract, target_version=target, channel="development"
    ):
        raise ValueError("Unexpected release contract drift.")
    parts = []
    for path, key in (
        (gate.ROOT / "pyproject.toml", "version"),
        (gate.SOURCE_PACKAGE / "__init__.py", "__version__"),
    ):
        text = path.read_text(encoding="utf-8")
        old = f'{key} = "{version}"'
        parts.append(_diff(path, _replace_line(text, old, f'{key} = "{target}"')))
    manifest = gate.ROOT / "docs/agentfem.json"
    text = manifest.read_text(encoding="utf-8")
    if json.loads(text).get("version") != version:
        raise ValueError("Regenerate docs/agentfem.json before cutting the release.")
    old = f'  "version": "{version}"'
    suffix = "," if old + "," in text.splitlines() else ""
    parts.append(
        _diff(
            manifest,
            _replace_line(text, old + suffix, f'  "version": "{target}"' + suffix),
        )
    )
    parts.append(_diff(destination, updated, create=True))
    patch = "".join(parts).encode()
    _git("apply", "--check", "-", input=patch)
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--base", help="Compare to the base commit in CI")
    action.add_argument(
        "--apply", action="store_true", help="Update a clean tagged checkout locally"
    )
    parser.add_argument(
        "--output", type=Path, help="Write the release handoff outside the checkout"
    )
    args = parser.parse_args()
    if bool(args.base) != bool(args.output):
        parser.error("--base and --output must be used together")
    patch = prepare(base=args.base)
    if not patch:
        return
    if args.apply:
        tag = "refs/tags/v" + gate.check_versions()
        if _git("status", "--porcelain") or _git("rev-parse", "HEAD") != _git(
            "rev-parse", tag + "^{commit}"
        ):
            raise ValueError("Start a clean branch at the exact release tag.")
        _git("apply", "-", input=patch)
        print(f"Prepared {gate.check_versions()} for review.")
    else:
        with args.output.open("xb") as output:
            output.write(patch)


if __name__ == "__main__":
    main()
