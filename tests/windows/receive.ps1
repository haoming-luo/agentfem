# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
param([string]$WSLRoot)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$control = (Resolve-Path validation/portability/check_host_exchange.py).Path
$channel = 'D:\exchange\native-conda-channel'
& "$PSScriptRoot\conda.ps1" -Channel conda-forge -Candidate $channel -ReadyOnly
$python = 'D:\audit\m\envs\agentfem-env\python.exe'
$common = @('-I', '-X', 'utf8', $control, 'receive', 'D:\exchange\handoff-origin')
if ($WSLRoot) {
    & $python @common --system WSL2 --destination 'D:\review\WSL return' --wsl Ubuntu-24.04 "$WSLRoot/env/bin/python" "$WSLRoot/jobs"
    $env:AGENTFEM_TARGETS = 'D:\review\targets.toml'
    @("[hosted]", 'wsl = "Ubuntu-24.04"', "python = '$WSLRoot/env/bin/python'", "root = '$WSLRoot/cli-jobs'") |
        Set-Content -LiteralPath $env:AGENTFEM_TARGETS -Encoding utf8BOM
    # Check the end-user entry point with the clean PATH from the Conda launcher.
    $launcher = Join-Path (Split-Path $python) 'agentfem.cmd'
    & $launcher remote check hosted --project 'D:\review\WSL return\steady-heat' --require-runtime petsc --json
    if ($LASTEXITCODE) { throw 'Installed remote preflight failed.' }
    $suite = Join-Path (Split-Path $control) 'check_remote_cli.py'
    & $python -I -X utf8 $suite hosted 'D:\review\WSL CLI 中文'
} else {
    & $python @common --system Linux --destination 'D:\review\Linux return' --target D:\exchange\handoff-linux
    & $python @common --system Darwin --destination 'D:\review\Mac return' --target D:\exchange\handoff-macos
}
