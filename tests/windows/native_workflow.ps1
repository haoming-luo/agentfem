# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Exercise an installed CMD launcher from an unrelated working directory.
param([Parameter(Mandatory)][string]$Kit, [Parameter(Mandatory)][string]$Destination)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$kitPath = (Resolve-Path -LiteralPath $Kit).Path
$install = Join-Path $kitPath 'Install-AgentFEM.ps1'
$root = Join-Path $Destination 'af'
$launcher = Join-Path $root 'agentfem.cmd'
$work = Join-Path $Destination 'new user'
$records = [ordered]@{shell = $PSVersionTable.PSVersion.ToString()}
[IO.Directory]::CreateDirectory($work) | Out-Null
Set-Location -LiteralPath $work
$env:PYTHONUTF8 = '1'
$env:AGENTFEM_TELEMETRY = 'off'
$env:PYTHONHOME = $work
$env:PYTHONPATH = $work
$env:I_MPI_ROOT = $work
$env:CONDA_PREFIX = $work
$env:PATH = "$work;$env:PATH"
$env:CONDARC = "$work\absent.condarc"
$env:MAMBA_JSON = 'invalid-inherited-setting'
$oldPath = $env:PATH
Set-Content -LiteralPath "$work\agentfem.py" -Value 'raise RuntimeError("leaked import")' -Encoding ASCII
function Invoke-Check([string[]]$Arguments) {
    $raw = & $launcher @Arguments --json
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Arguments. $raw" }
    return ($raw -join "`n") | ConvertFrom-Json
}
function Require-Install {
    if ($PSVersionTable.PSVersion.Major -eq 5) {
        & (Join-Path $kitPath 'Install-AgentFEM.cmd') -Root $root
    } else {
        & $install -Root $root
    }
    if ($LASTEXITCODE -ne 0) { throw "Installation failed." }
    if ($env:PATH -ne $oldPath -or $env:PYTHONHOME -ne $work -or $env:MAMBA_JSON -ne 'invalid-inherited-setting') { throw 'Caller environment changed' }
}
$started = Get-Date
Require-Install
$records.install_seconds = ((Get-Date) - $started).TotalSeconds
if ((Get-ChildItem $Destination -Filter case.py -Recurse) | Where-Object { $_.FullName -notlike "$root\r\*" -and $_.FullName -notlike "$root\cache\*" }) {
    throw 'Install created an example.'
}
$first = (Get-FileHash -LiteralPath $launcher).Hash
$report = Invoke-Check @('doctor')
if (-not $report.solver_ready -or $report.toolchain.jit_ready) { throw 'Unexpected runtime readiness.' }
$records.scope = $report.required.precompiled_forms.scope
if ($records.scope -ne 'serial_q1_steady_heat_convection_float64') { throw 'Wrong solver capability.' }
& $install -Root $root -Offline
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $launcher).Hash -ne $first) { throw 'Repeat install changed launcher.' }

# Installation has ended. Explicit acceptance only. Use the shipped template untouched.
$example = 'wall ' + [char]0x4e2d + [char]0x6587
$null = Invoke-Check @('init', $example, '--template', 'steady-heat', '--name', 'wall30')
$case = Join-Path $example 'case.py'
$records.case_sha256 = (Get-FileHash -LiteralPath $case).Hash
$null = Invoke-Check @('check','--project',$example,'--runtime','--local-runtime')
$null = Invoke-Check @('run','--project',$example,'--name','first','--local-runtime')
$run = Join-Path $example 'outputs\001-first\result.json'
$seal = Invoke-Check @('verify',$run)
if (-not $seal.verified) { throw 'First verification failed.' }
$records.original_seal = $seal.seal_id

# A damaged input must not replace the active installation.
$lock = Join-Path $kitPath 'win-64.txt'
$original = [IO.File]::ReadAllBytes($lock)
try {
    Add-Content -LiteralPath $lock -Value '# damaged'
    & $install -Root $root -Repair -Offline
    if ($LASTEXITCODE -eq 0) { throw 'Corrupt payload accepted.' }
} finally {
    [IO.File]::WriteAllBytes($lock,$original)
}
if ((Get-FileHash -LiteralPath $launcher).Hash -ne $first) { throw 'Failed repair changed launcher.' }
if (-not (Invoke-Check @('doctor')).solver_ready) { throw 'Previous runtime not usable.' }
# Losing an installed form must block reuse. Repair into another prefix from the warm cache.
$form = Get-ChildItem -Path "$root\r\*\share\agentfem\forms-v1\*.pyd" | Select-Object -First 1
if (-not $form) { throw 'Missing installed forms.' }
Rename-Item -LiteralPath $form.FullName -NewName ($form.Name + '.missing')
try {
    & $install -Root $root -Offline
    if ($LASTEXITCODE -eq 0) { throw 'Damaged runtime reported ready.' }
} finally {
    Rename-Item -LiteralPath ($form.FullName + '.missing') -NewName $form.Name
}
& $install -Root $root -Repair -Offline
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $launcher).Hash -eq $first) { throw 'Offline repair failed.' }
$null = Invoke-Check @('run','--project',$example,'--name','second','--local-runtime')
$second = Invoke-Check @('verify',(Join-Path $example 'outputs\002-second\result.json'))
$earlier = Invoke-Check @('verify',$run)
$originalRun = Invoke-Check @('inspect',$run)
if (-not $second.verified -or -not $earlier.verified -or $earlier.seal_id -ne $records.original_seal -or
    $originalRun.metadata.run.directory_name -ne '001-first' -or
    (Get-FileHash -LiteralPath $case).Hash -ne $records.case_sha256) { throw 'Named run or case changed.' }
$records.repair = 'offline'
$records.second_seal = $second.seal_id
$records | ConvertTo-Json | Set-Content -Encoding ASCII -Path "$Destination\checks.json"
