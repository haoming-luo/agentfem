# Publishing AgentFEM to PyPI

AgentFEM distributes a source archive and platform-specific wheels containing
native accelerators. It expects a compatible FEniCSx/DOLFINx stack first,
usually from conda-forge. A pure-Python fallback is not performance-equivalent
to the native candidate and must not be presented as the tested native build.
Build identity matters: equal development version strings do not imply equal
source, interfaces or accelerators.

[Conda release checks](https://github.com/haoming-luo/agentfem/blob/main/packaging/conda/README.md) use the same sdist.
The Unix jobs check native dispatch, rollback and numerical agreement.
Public channel readiness is checked separately after the feedstock build.

## Release materials

Lead with one new capability a reader can use. Keep examples as evidence.
Give one installed command, its expected observation and an independent check.
Identify the revision, hardware, sample size, baseline, units and scope of
each measurement. Separate operator timings from project timings.

Keep claims as searchable text alongside accessible, downloadable figures.
Use the AgentFEM name, release status and source. Link the original inputs
and data. For comparisons cite the other product's own documentation and
compare like operations; do not imply file compatibility or endorsement.

Use one visual system for release art. Set the AgentFEM name and version
in the image itself. Use Helvetica Neue (semibold headings), PingFang SC
or Hiragino Sans GB for Chinese, with a sans-serif fallback. Use ink
`#06090E` on paper `#F5F8FC`, or reverse them for the lead figure. On ink,
use mist `#ABBACB` for supporting text, cyan `#61DAFF` for emphasis and
amber `#FFAD73` sparingly. Scientific scales take precedence over brand
colors. Pair a 2400 × 1260 figure with descriptive alt text, units, a
machine-readable table and a reproducible plot command. Show pass and
fail in words, not by color alone.

## First-Time PyPI Setup

1. Create or log in to the PyPI account that will own `agentfem`.
2. Create a pending Trusted Publisher for:
   - owner: `haoming-luo`
   - repository: `agentfem`
   - workflow filename: `publish-pypi.yml`
   - environment name: `pypi`
3. Confirm the package name `agentfem` is available on PyPI.

Trusted Publishing is preferred because GitHub Actions can publish with OIDC
without storing a long-lived PyPI API token in repository secrets.

## Release Checklist

When the integration PR is the release candidate, include the version freeze
as its final, separately reviewable commit **before merging**. Finish review
and CI on that exact head. This keeps the PR, main and immutable tag checks
while avoiding a second main regression solely for renumbering. Use a
separate freeze PR when development has already merged or the scope is open.

1. Update the version in `pyproject.toml`.
2. Update `__version__` in `src/agentfem/__init__.py`.
3. Update `CITATION.cff`, `CHANGELOG.md`, `docs/agentfem.json`, the versioned
   release contract and release notes together. Keep scientific maturity and
   open evidence gates explicit; a stable package does not promote every
   experimental workflow.
4. Run the smoke examples in a dedicated FEniCSx environment. Install
   `meshio` there before `--smoke`, as CI does: the periodic-cell check
   imports an Abaqus mesh. This dependency remains optional for users.
5. Commit the candidate and build from a clean packaging workspace into fresh
   output directories. Preserve existing artifacts; do not clear a user's
   build/output tree. The release gate rejects runtime-file identity drift.
6. Run the same release gate used by CI:

   ```bash
   reuse lint
   python -m build --sdist --outdir /tmp/agentfem-candidate-source
   python tools/build_platform_wheel.py \
     --source-dir /tmp/agentfem-candidate-source \
     --output /tmp/agentfem-candidate-dist
   python -m twine check /tmp/agentfem-candidate-dist/*.whl /tmp/agentfem-candidate-dist/*.tar.gz
   python release_gate.py --dist /tmp/agentfem-candidate-dist --smoke
   ```

   Use unique, previously absent directory names for each candidate. Add
   `--repair linux` to the platform build on Linux. Install build/test
   dependencies in the chosen environment first; do not replace the user's
   production installation. The build report is packaging evidence only.

7. Require the release PR's applicable CI, installed workflows and documented
   scientific gates to pass. Record any intentionally experimental exclusions.
8. Merge the candidate, then create and push the matching version tag:

   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

The GitHub Actions workflow `.github/workflows/publish-pypi.yml` builds the
Linux wheel and source distribution exactly once. It then installs and verifies that
immutable wheel through the complete serial, MPI, checkpoint, project-template,
and release-workflow gates. Only those same artifacts are published to PyPI;
GitHub provenance attestation is added when repository visibility supports it.
The workflow also generates a REUSE-derived SPDX source record and attests it
beside the immutable distributions; it never rebuilds after verification.
The macOS native wheel is separately built from the same source archive and
tested on macOS. A local macOS check is not Windows/WSL host acceptance.
Confirm the publication job and the uploaded artifact hashes before announcing
availability. A merged PR or tag alone is not a completed PyPI release.

## Reopen development after a stable release

The first CI check compares the candidate with its base commit. Once main
declares a final version, that version is frozen even before the tag appears.
The freeze run saves a checked `next-development.patch` for review. The
patch only updates the project version, Python version string, documentation
manifest and a new development contract. The published contract stays intact.

After confirming publication, start a clean branch at the exact release tag.
Regenerate the same change from the trusted tag using Python 3.11 or newer.

```bash
git switch -c post-release-X.Y.Z vX.Y.Z
python -m tools.release_cycle --apply
python build_docs.py --check
git status --short
```

Review and merge this change through the normal PR checks before resuming
other merges. Refresh outstanding branches against main. For example,
`1.2.9` becomes `1.2.10.dev0`. This development identifier leaves the next
public version open. Prereleases and development builds produce no patch.
CI needs only read access to the repository. The helper does not commit,
push, tag, publish or change the user's installation.

## Install Command for Users

After publication:

```bash
python -m pip install agentfem
```

For optional mesh format conversion:

```bash
python -m pip install "agentfem[mesh-formats]"
```
