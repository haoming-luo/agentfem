# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the feedstock recipe against an actual sdist. No second version source."""
import argparse
from hashlib import sha256
from pathlib import Path
import tarfile
import tomllib


def recipe(archive, *, local=False):
    with tarfile.open(archive, "r:gz") as dist:
        root = archive.name.removesuffix(".tar.gz")
        project = tomllib.loads(dist.extractfile(root + "/pyproject.toml").read().decode())["project"]
        version = project["version"]
        if root != f"agentfem-{version}" or project["name"] != "agentfem":
            raise ValueError("Expected an AgentFEM sdist matching its declared version.")
        dist.getmember(f"{root}/packaging/conda/launch.cmd")
        for name in ("build_forms", "finite_strain_forms", "finite_history_forms", "structural_forms"):
            dist.getmember(f"{root}/validation/portability/{name}.py")
    text = Path(__file__).with_name("recipe.yaml.in").read_text(encoding="utf8")
    if local:
        text = "\n".join("  url: " + archive.resolve().as_uri() if line.startswith("  url: ")
                         else line for line in text.splitlines()) + "\n"
    return text.replace("@VERSION@", version).replace("@SHA256@", sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--local", action="store_true", help="Use the local archive instead of the PyPI source URL.")
    args = parser.parse_args()
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(recipe(args.archive, local=args.local), encoding="utf8")
