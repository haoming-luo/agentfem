# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the feedstock recipe against an actual sdist. No second version source."""
import argparse
from hashlib import sha256
from pathlib import Path
import tarfile
import re
import tomllib


def recipe(archive, *, local=False):
    with tarfile.open(archive, "r:gz") as dist:
        root = archive.name.removesuffix(".tar.gz")
        project = tomllib.loads(dist.extractfile(root + "/pyproject.toml").read().decode())["project"]
        version = project["version"]
        if root != f"agentfem-{version}" or project["name"] != "agentfem":
            raise ValueError("Expected an AgentFEM sdist matching its declared version.")
        dist.getmember(f"{root}/packaging/conda/launch.cmd")
        for name in ("build_forms", "finite_strain_forms", "finite_history_forms",
                     "structural_forms", "thermal_block_forms", "affine_trace_forms"):
            dist.getmember(f"{root}/validation/portability/{name}.py")
    text = Path(__file__).with_name("recipe.yaml.in").read_text(encoding="utf8")
    if local:
        text = "\n".join("  url: " + archive.resolve().as_uri() if line.startswith("  url: ")
                         else line for line in text.splitlines()) + "\n"
    return text.replace("@VERSION@", version).replace("@SHA256@", sha256(archive.read_bytes()).hexdigest())


def check_matrix(feedstock):
    """A successful rerender can silently drop Apple Silicon or Linux ARM."""
    import json

    install = json.loads((Path(__file__).resolve().parents[2] / "docs/agentfem.json").read_bytes())["installation"]
    targets = {key: install["tested_python"] for key in ("linux_64", "linux_aarch64", "osx_64", "osx_arm64")}
    targets["win_64"] = install["windows_native_candidate"]["python"]
    jobs = [path.stem for path in (feedstock / ".ci_support").glob("*.yaml")]
    missing = [f"{target} Python {version}" for target, version in targets.items()
               if not any(re.match(rf"^{target}_.*python{re.escape(version)}(?![0-9])", job) for job in jobs)]
    if missing:
        raise ValueError("Missing feedstock builds: " + ", ".join(missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--local", action="store_true", help="Use the local archive instead of the PyPI source URL.")
    parser.add_argument("--check-matrix", action="store_true", help="Verify the staged recipe and rerendered feedstock without writing.")
    args = parser.parse_args()
    rendered = recipe(args.archive, local=args.local)
    if args.check_matrix:
        if args.local or args.destination.read_text(encoding="utf8") != rendered:
            parser.error("Expected the public recipe generated from the release archive.")
        check_matrix(args.destination.parent.parent)
    else:
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        args.destination.write_text(rendered, encoding="utf8")
