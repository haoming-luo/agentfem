# AgentFEM Conda release checks

Keep one feedstock and one package name. Build from the same source archive
that is released to PyPI. Only the builder needs the source. The end user
installs the finished Conda package and dependencies from one channel.

1. Build the sdist and run `python packaging/conda/stage.py dist/agentfem-VERSION.tar.gz PATH_TO_FEEDSTOCK/recipe/recipe.yaml`
   with the exact archive name. The staging tool validates the package
   identity, checks for the form generators and derives the digest.
2. In a disposable feedstock checkout run `conda-smithy recipe-lint recipe`
   and `conda-smithy rerender`. Check both the linux-64 noarch job and
   the win-64 CPython 3.13 job. Keep Unix import checks on Python 3.11 and latest.
3. Before publication the Native Windows Conda workflow uses `--local`.
   The only local package is AgentFEM. The Windows workers bootstrap a
   manager and install dependencies independently from each selected channel.
   The standard user control uses Windows Server Core. Record Windows 11
   desktop results separately.
4. After publication set the workflow's `public_version` input to the
   released version. This skips the build and removes the local channel.
   Each source must pass on its own before marking it available.

The public-source check can also run from a fresh Windows test profile
with `./tests/windows/conda.ps1 -Channel tuna -Version 0.5.6 -Root "$env:TEMP\af-test"`
or `-Channel conda-forge` and a new root. Run in a disposable PowerShell
session from the repository root. This maintainer check runs installed
templates and numerical controls. User installation stops after readiness.
