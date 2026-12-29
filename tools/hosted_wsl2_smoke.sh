#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Only for a disposable GitHub-hosted WSL2 distribution.
set -euo pipefail
[[ $(uname -r) == *[Ww][Ss][Ll]2* ]] || { echo "Expected WSL2" >&2; exit 2; }
dist="$PWD/dist"
# A fresh wsl.exe connection may start a new VM after the native install.
# Ubuntu can mount /tmp in memory, so keep the target on the Linux disk.
root=$(mktemp -d "$HOME/agentfem-wsl.XXXXXXXX")
cd "$root"
# The hosted Windows step extracted this binary from the pinned archive.
install -Dm755 "$dist/micromamba" bin/micromamba
export UCX_TLS=tcp,sm,self
export MAMBA_ROOT_PREFIX="$root/mamba" AGENTFEM_TELEMETRY=off OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$root/bin:/usr/bin:/bin"
# Extract the environment specification before installing Linux git.
# Use the very same manifest shipped in the source distribution.
tar xOf "$dist"/agentfem-*.tar.gz --wildcards 'agentfem-*/environment.yml' > environment.yml
micromamba create --no-rc -y -p "$root/env" -f environment.yml git c-compiler
# Conda compiler activation scripts can reference unset environment variables.
set +u
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$root/env"
set -u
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
# Exercise the real installed Windows custody step on the mounted drive.
# Isolate HOME so this test cannot migrate a pre-existing project directory.
export HOME="$root/trial-home"
mkdir -p "$HOME"
agentfem workspace --protect --path "$dist/AgentFEMProjects" --json
agentfem workspace --json
test "$HOME/AgentFEMProjects" -ef "$dist/AgentFEMProjects"
python release_gate.py --dist "$dist" --smoke --mpi-ranks 2 --require-platform wsl2 \
  --report "$dist/agentfem-agent-acceptance.json" --platform-report "$dist/agentfem-platform-acceptance.json"
# The optional native client uses the same isolated environment.
printf '%s\n' "$root" > "$dist/wsl-root.txt"
