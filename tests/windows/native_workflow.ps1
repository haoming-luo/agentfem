# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Exercise an installed CMD launcher from an unrelated working directory.
param([Parameter(Mandatory)][string]$Kit, [Parameter(Mandatory)][string]$Destination,
      [ValidateSet('conda-forge','tuna')][string]$Channel = 'conda-forge',
      [switch]$Offline)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$kitPath = (Resolve-Path -LiteralPath $Kit).Path
$install = Join-Path $kitPath 'Install-AgentFEM.exe'
$root = Join-Path $Destination 'af'
$launcher = Join-Path $root 'agentfem.cmd'
$work = Join-Path $Destination 'new user'
$records = [ordered]@{shell = $PSVersionTable.PSVersion.ToString(); channel = $Channel
    offline_install = [bool]$Offline; projects = @()}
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
    if ($Offline) {
        & $install -Root $root -Channel $Channel -Offline
    } elseif ($PSVersionTable.PSVersion.Major -eq 5) {
        & (Join-Path $kitPath 'Install-AgentFEM.cmd') -Root $root -Channel $Channel
    } else {
        & $install -Root $root -Channel $Channel
    }
    if ($LASTEXITCODE -ne 0) { throw "Installation failed." }
    if ($env:PATH -ne $oldPath -or $env:PYTHONHOME -ne $work -or $env:MAMBA_JSON -ne 'invalid-inherited-setting') { throw 'Caller environment changed' }
}
$cacheName = if ($Channel -eq 'tuna') { 't' } else { 'c' }
$started = Get-Date
Require-Install
$records.install_seconds = ((Get-Date) - $started).TotalSeconds
if ((Get-ChildItem $Destination -Filter case.py -Recurse) | Where-Object { $_.FullName -notlike "$root\r\*" -and $_.FullName -notlike "$root\$cacheName\*" }) {
    throw 'Install created an example.'
}
$first = (Get-FileHash -LiteralPath $launcher).Hash
$report = Invoke-Check @('doctor')
if (-not $report.solver_ready -or $report.toolchain.jit_ready) { throw 'Unexpected runtime readiness.' }
if ($report.platform.route -ne 'native Windows') { throw 'Unexpected host platform.' }
$records.accelerators = @()
foreach ($name in 'hex_arithmetic','hill_surface') {
    $probe = $report.execution.accelerators.$name
    if (-not $probe.available -or -not $probe.path.StartsWith("$root\r\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "Missing or external accelerator $name."
    }
    $records.accelerators += $name
}
$records.platform = $report.platform.route
$records.scopes = @($report.required.precompiled_forms.scopes)
foreach ($scope in 'serial_q1_steady_heat_convection_float64','serial_p1_q1_plane_elasticity_float64') {
    if ($scope -notin $records.scopes) { throw "Missing capability $scope." }
}
$urls = @(Get-Content -LiteralPath "$root\$cacheName\explicit.txt" | Where-Object { $_ -match '^https:' })
$origin = if ($Channel -eq 'tuna') { 'https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/' }
          else { 'https://conda.anaconda.org/conda-forge/' }
if (-not $urls.Count -or ($urls | Where-Object { -not $_.StartsWith($origin) })) { throw 'Unexpected channel.' }
$records.packages = $urls.Count
# Confirm the explicit prerequisite query never executes even a broken case.
$probeDir = Join-Path $Destination 'preflight'
[IO.Directory]::CreateDirectory($probeDir) | Out-Null
Set-Content -LiteralPath "$probeDir\agentfem.toml" -Encoding ASCII -Value @('[project]','name="probe"','entrypoint="case.py"')
Set-Content -LiteralPath "$probeDir\case.py" -Encoding ASCII -Value 'raise RuntimeError("preflight must never execute me")'
$group = $records.scopes[0]
$ok = Invoke-Check @('check','--project',$probeDir,'--require-runtime',"forms:$group")
if ($ok.model_executed -ne $false -or $ok.runtime_requirements[0].status -ne 'available') { throw 'Invalid group probe.' }
$raw = & $launcher check --project $probeDir --require-runtime mumps --require-runtime jit --require-runtime unknown --json
if ($LASTEXITCODE -ne 2) { throw 'Unmet prerequisites did not fail preflight.' }
$blocked = ($raw -join "`n") | ConvertFrom-Json
$records.prerequisites = @($blocked.runtime_requirements | ForEach-Object { $_.status })
if (($records.prerequisites -join ',') -ne 'available,unsupported,unknown' -or
    $blocked.model_executed -ne $false -or (Test-Path "$probeDir\outputs")) { throw 'Unexpected runtime preflight.' }
$reused = & $install -Root $root -Channel $Channel -Offline -Json
$receipt = $reused | ConvertFrom-Json
if (-not $receipt.reused -or $receipt.status -ne 'ready' -or $receipt.launcher -ne $launcher -or
    $receipt.project_executed -ne $false -or -not $receipt.version -or -not (Test-Path $receipt.viewer)) {
    throw 'Invalid machine-readable readiness record.'
}
$records.warm_seconds = $receipt.seconds
$records.payload_sha256 = $receipt.payload_sha256
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $launcher).Hash -ne $first) { throw 'Repeat install changed launcher.' }

# A CMD wrapper must not leave a numerical child holding captured pipes.
Set-Content -LiteralPath "$probeDir\case.py" -Encoding ASCII -Value @('import time','time.sleep(90)')
$watch = [Diagnostics.Stopwatch]::StartNew()
$output = & $launcher run --project $probeDir --local-runtime --run-id deadline --supervise --timeout 2 --json
$code = $LASTEXITCODE
$watch.Stop()
if ($code -ne 124 -or $watch.Elapsed.TotalSeconds -ge 45) { throw "Supervision deadline failed ($code)." }
$observations = @(Get-ChildItem -LiteralPath "$probeDir\outputs" -Filter process.json -File -Recurse)
if ($observations.Count -ne 1) { throw 'Missing supervisor evidence.' }
$observation = Get-Content -LiteralPath ($observations[0].FullName) -Raw | ConvertFrom-Json
if ($observation.status -ne 'timed_out' -or -not $observation.process_exit_observed -or
    $observation.manifest_exists) { throw 'Solver timeout was not observed.' }
$records.supervised_timeout_seconds = $watch.Elapsed.TotalSeconds

# Installation has ended. Explicit acceptance only. Use the shipped templates untouched.
function Run-Example($project, $name, $directory) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $null = Invoke-Check @('run','--project',$project.path,'--name',$name,'--local-runtime')
    $manifest = Join-Path $project.path "outputs\$directory\result.json"
    $seal = Invoke-Check @('verify',$manifest)
    if (-not $seal.verified) { throw "Failed verification of $manifest." }
    $project.runs[$directory] = $seal.seal_id
    $records["$($project.template)_${name}_run_and_verify_seconds"] = $timer.Elapsed.TotalSeconds
}
foreach ($template in 'steady-heat','static-solid') {
    $example = $template + ' ' + [char]0x4e2d + [char]0x6587
    $null = Invoke-Check @('init', $example, '--template', $template, '--name', $template)
    $project = [ordered]@{template=$template; path=$example; runs=[ordered]@{}
        case_sha256=(Get-FileHash -LiteralPath (Join-Path $example 'case.py')).Hash}
    $null = Invoke-Check @('check','--project',$example,'--runtime','--local-runtime')
    Run-Example $project 'first' '001-first'
    $records.projects += $project
}

# A second installer must leave the current generation and launcher untouched.
$busy = [IO.File]::Open((Join-Path $root '.install.lock'), 'Open', 'ReadWrite', 'None')
try {
    & $install -Root $root -Channel $Channel -Offline
    if ($LASTEXITCODE -eq 0) { throw 'Concurrent installation was accepted.' }
} finally {
    $busy.Dispose()
}
if ((Get-FileHash -LiteralPath $launcher).Hash -ne $first) { throw 'Concurrent installation changed launcher.' }
$records.concurrent_install_rejected = $true

# A damaged input must not replace the active installation.
$lock = Join-Path $kitPath 'win-64.txt'
$original = [IO.File]::ReadAllBytes($lock)
try {
    Add-Content -LiteralPath $lock -Value '# damaged'
    & $install -Root $root -Channel $Channel -Repair -Offline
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
    $message = & $install -Root $root -Channel $Channel -Offline -Json
    if ($LASTEXITCODE -eq 0) { throw 'Damaged runtime reported ready.' }
    if ($message -notmatch 'AFM-INSTALL-EXISTING' -or $message -notmatch 'precompiled_forms' -or
        $message -notmatch '-Repair' -or $message -match 'community_support') {
        throw "Missing focused repair advice. $message"
    }
} finally {
    Rename-Item -LiteralPath ($form.FullName + '.missing') -NewName $form.Name
}
& $install -Root $root -Channel $Channel -Repair -Offline
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $launcher).Hash -eq $first) { throw 'Offline repair failed.' }
$backups = @(Get-ChildItem -LiteralPath $root -File -Filter '*.previous.cmd')
if ($backups.Count -ne 1 -or (Get-FileHash -LiteralPath $backups[0].FullName).Hash -ne $first) {
    throw 'Repair lost the previous launcher.'
}
$backupPath = $backups[0].FullName
$previous = & $backupPath doctor --json
if ($LASTEXITCODE -ne 0 -or -not (($previous -join "`n") | ConvertFrom-Json).solver_ready) {
    throw 'Previous generation is unusable after repair.'
}
$records.previous_generation_ready = $true
foreach ($project in $records.projects) {
    Run-Example $project 'second' '002-second'
    $run = Join-Path $project.path 'outputs\001-first\result.json'
    $earlier = Invoke-Check @('verify',$run)
    $originalRun = Invoke-Check @('inspect',$run)
    if (-not $earlier.verified -or $earlier.seal_id -ne $project.runs['001-first'] -or
        $originalRun.metadata.run.directory_name -ne '001-first' -or
        (Get-FileHash -LiteralPath (Join-Path $project.path 'case.py')).Hash -ne $project.case_sha256) {
        throw 'Named run or case changed.'
    }
}
$records.repair = 'offline'
[IO.File]::WriteAllText("$Destination\checks.json", ($records | ConvertTo-Json -Depth 6), [Text.Encoding]::UTF8)
