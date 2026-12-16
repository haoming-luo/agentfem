#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Only for a disposable GitHub-hosted WSL2 distribution. No system package install.
set -euo pipefail
[[ $(uname -r) == *[Ww][Ss][Ll]2* ]] || { echo "Expected WSL2" >&2; exit 2; }
dist="$PWD/dist"
root=$(mktemp -d)
cd "$root"
curl -fsSL --retry 3 https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2 -o mm.tar.bz2
echo "9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b  mm.tar.bz2" | sha256sum -c -
tar xjf mm.tar.bz2 bin/micromamba
export MAMBA_ROOT_PREFIX="$root/mamba" AGENTFEM_TELEMETRY=off OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$root/bin:/usr/bin:/bin"
# Extract the environment specification before installing Linux git.
# Use the very same manifest shipped in the source distribution.
tar xOf "$dist"/agentfem-*.tar.gz --wildcards 'agentfem-*/environment.yml' > environment.yml
micromamba create --no-rc -y -p "$root/env" -f environment.yml git
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$root/env"
git clone --quiet "$dist/source.bundle" source
cd source
test "$(git rev-parse HEAD)" = "$1"
python - "$dist" <<'PY'
import hashlib, json, pathlib, sys
dist = pathlib.Path(sys.argv[1])
record = json.loads((dist / "platform-build.json").read_text())
for name in ("wheel", "source"):
    assert hashlib.sha256((dist / record[name]).read_bytes()).hexdigest() == record[name + "_sha256"]
PY
python -m pip install meshio
python -m pip install --no-deps "$dist"/*.whl
python -I -c "import agentfem._hex_native, agentfem._body_pipeline, agentfem._hill_surface, agentfem._q1_native"
python release_gate.py --dist "$dist" --smoke --mpi-ranks 2 --require-platform wsl2 \
  --report "$dist/agentfem-agent-acceptance.json" --platform-report "$dist/agentfem-platform-acceptance.json"
