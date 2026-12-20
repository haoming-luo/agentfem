# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Internal, per-user candidate. Keep the old launcher until the new doctor passes.
[CmdletBinding()]
param(
    [string]$Root,
    [ValidateSet('conda-forge', 'tuna')][string]$Channel = 'conda-forge',
    [switch]$Repair,
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
$stage = 'host'
$rc = 1
$lockHandle = $null
$pending = $null
$previous = @{}
function Set-PrivateEnv([string]$Key, [string]$Value) {
    if (-not $previous.ContainsKey($Key)) { $previous[$Key] = [Environment]::GetEnvironmentVariable($Key) }
    # On recent .NET an empty variable is still visible to libmamba.
    if ($Value) { [Environment]::SetEnvironmentVariable($Key, $Value) }
    else { Remove-Item -LiteralPath "Env:$Key" -ErrorAction SilentlyContinue }
}

function Test-Readiness([string]$Candidate) {
    $raw = & $Candidate doctor --json
    $status = $LASTEXITCODE
    try { $doctor = ($raw -join "`n") | ConvertFrom-Json -ErrorAction Stop }
    catch { throw "Doctor did not return JSON (exit $status). Check the runtime and retry with -Repair." }
    if ($status -ne 0 -or $doctor.solver_ready -ne $true -or $doctor.required.precompiled_forms.available -ne $true) {
        $failures = @($doctor.required.PSObject.Properties | Where-Object { $_.Value.available -eq $false })
        if ($failures.Count) {
            $first = $failures[0]
            $reason = "$($first.Name) $($first.Value.error)" -replace '[\r\n]+',' '
            $reason = $reason.Substring(0, [Math]::Min(240, $reason.Length))
        } else { $reason = 'Cannot verify the numerical runtime.' }
        throw "Doctor failed (exit $status). $reason Retry this kit with -Repair."
    }
    if ($files.Name -like 'agentfem-*-win_amd64.whl') {
        foreach ($name in 'hex_arithmetic','hill_surface') {
            $probe = $doctor.execution.accelerators.$name
            if ($probe.available -ne $true) { throw "Native extension $name unavailable. Retry with -Repair." }
        }
    }
    $forms = $doctor.required.precompiled_forms
    $available = if ($forms.scopes) { $forms.scopes } else { $forms.scope }
    if (-not $available) { throw 'Missing precompiled capability information.' }
    return ($available -join ', ')
}

function Install-Runtime {
    if ($env:OS -ne 'Windows_NT' -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Requires Windows x64 and a 64-bit shell.'
    }
    $basePath = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
    Set-PrivateEnv PATH $basePath
    foreach ($name in 'PYTHONHOME','PYTHONPATH','PYTHONSTARTUP','CONDA_PREFIX','CONDA_DEFAULT_ENV','VIRTUAL_ENV',
             'CONDARC','MAMBARC','MAMBA_JSON','MPI_HOME','MPI_ROOT','I_MPI_ROOT','MSMPI_BIN','CC','CXX',
             'PIP_TARGET','PIP_PREFIX','PIP_USER','LIB','INCLUDE','LIBPATH','VSINSTALLDIR','VCINSTALLDIR') {
        Set-PrivateEnv $name ''
    }
    Set-PrivateEnv PYTHONUTF8 '1'
    Set-PrivateEnv PYTHONSAFEPATH '1'
    Set-PrivateEnv PYTHONNOUSERSITE '1'
    Set-PrivateEnv PIP_CONFIG_FILE 'NUL'
    Set-PrivateEnv AGENTFEM_TELEMETRY 'off'
    $script:stage = 'payload'
    $payload = Join-Path $PSScriptRoot 'payload.json'
    $id = (Get-FileHash -LiteralPath $payload).Hash
    $files = (Get-Content -LiteralPath $payload -Raw | ConvertFrom-Json).PSObject.Properties
    foreach ($file in $files) {
        $item = Join-Path $PSScriptRoot $file.Name
        if ((Get-FileHash -LiteralPath $item).Hash -ne $file.Value) {
            throw "Damaged installation file $($file.Name). Extract a fresh trusted kit."
        }
    }
    $script:stage = 'destination'
    # Keep both extracted packages and installed include files below MAX_PATH.
    # The longest lock member consumes 219 characters under the flat cache.
    $settings = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -ErrorAction SilentlyContinue
    $short = $settings.LongPathsEnabled -ne 1
    if (-not $Root) {
        $Root = Join-Path $env:LOCALAPPDATA 'AgentFEM-Q1'
        if ($short -and -not (Test-Path -LiteralPath "$Root\agentfem.cmd")) {
            $Root = Join-Path $env:USERPROFILE 'AF056'
        }
    }
    $homeDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
    [IO.Directory]::CreateDirectory($homeDir) | Out-Null
    try {
        $script:lockHandle = [IO.File]::Open((Join-Path $homeDir '.install.lock'), 'OpenOrCreate','ReadWrite','None')
    } catch [IO.IOException] {
        throw 'Cannot lock the installation directory. Wait for any other installer to finish and check write access.'
    }
    $launcher = Join-Path $homeDir 'agentfem.cmd'
    $template = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'agentfem.cmd.in'))
    $marker = "rem AgentFEM-Q1 $id"
    if (Test-Path -LiteralPath $launcher) {
        $line = Get-Content -LiteralPath $launcher -TotalCount 1
        if ($line -notmatch '^@rem AgentFEM-Q1 [A-F0-9]{64}$') { throw 'Unmanaged launcher. Choose a fresh -Root.' }
        if ($line -eq "@$marker" -and -not $Repair) {
            $script:stage = 'existing'
            $installed = [IO.File]::ReadAllText($launcher)
            if ($installed -notmatch 'AF_ROOT=%~dp0r\\([0-9a-f]{12})"') { throw 'Invalid launcher. Retry with -Repair.' }
            $expected = "@$marker`r`n" + $template.Replace('@GENERATION@',$Matches[1])
            if ($installed -cne $expected) { throw 'Changed launcher. Retry with -Repair.' }
            $scope = Test-Readiness $launcher
            Write-Host "Ready ($scope). $launcher"
            return
        }
    }
    if ($short -and $homeDir.Length -gt 32) {
        throw 'Choose a short writable -Root (at most 32 characters) for this Windows host. Project directories can be separate.'
    }
    $generation = [Guid]::NewGuid().ToString('N').Substring(0,12)
    $prefix = Join-Path $homeDir "r\$generation"
    if (Test-Path -LiteralPath $prefix) { throw 'Runtime generation already exists. Retry installation.' }
    $cacheName = if ($Channel -eq 'tuna') { 't' } else { 'c' }
    $cache = Join-Path $homeDir $cacheName
    $tool = Join-Path $cache 'Library\bin\micromamba.exe'
    [IO.Directory]::CreateDirectory($cache) | Out-Null
    Set-PrivateEnv MAMBA_ROOT_PREFIX $cache
    $packages = Join-Path $cache 'pkgs'
    Set-PrivateEnv CONDA_PKGS_DIRS $packages
    [IO.Directory]::CreateDirectory($packages) | Out-Null
    foreach ($entry in $files) {
        if ($entry.Name.StartsWith('archives/')) {
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot $entry.Name) -Destination $packages -Force
        }
    }
    $script:stage = 'bootstrap'
    & "$env:SystemRoot\System32\tar.exe" -xjf (Join-Path $PSScriptRoot 'bootstrap.tar.bz2') -C $cache Library/bin/micromamba.exe
    if ($LASTEXITCODE -ne 0) { throw 'Cannot extract micromamba. Check the kit and destination.' }
    $bin = Split-Path -Parent $tool
    foreach ($entry in $files) {
        if ($entry.Name.StartsWith('bootstrap/')) {
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot $entry.Name) -Destination $bin -Force
        }
    }
    $bootstrapVersion = & $tool --version
    if ($LASTEXITCODE -ne 0) { throw "Bootstrap exit $LASTEXITCODE. Check the matching Windows runtime libraries." }
    if ($bootstrapVersion -ne '2.5.0') { throw "Unexpected bootstrap version $bootstrapVersion." }
    $explicit = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'win-64.txt'))
    if ($Channel -eq 'tuna') {
        $explicit = $explicit.Replace('https://conda.anaconda.org/conda-forge/', 'https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/')
    }
    $spec = Join-Path $cache 'explicit.txt'
    [IO.File]::WriteAllText($spec, $explicit, [Text.Encoding]::ASCII)
    $script:stage = 'environment'
    $options = @('create','-y','--no-rc','-p',$prefix,'-f',$spec)
    if ($Offline) { $options += '--offline' }
    & $tool @options
    if ($LASTEXITCODE -ne 0) {
        if ($Offline) { throw "Cannot create the locked runtime offline (exit $LASTEXITCODE). Use the complete kit or restore the $Channel cache." }
        throw "Cannot create locked runtime from $Channel (exit $LASTEXITCODE). Check cache, network and disk space, then retry."
    }
    $script:stage = 'package'
    Set-PrivateEnv PATH "$prefix;$prefix\Scripts;$prefix\Library\bin;$prefix\Library\usr\bin;$basePath"
    $wheel = @($files | Where-Object { $_.Name -like 'agentfem-*.whl' })
    if ($wheel.Count -ne 1) { throw 'Expected one AgentFEM wheel.' }
    & "$prefix\python.exe" -I -m pip --isolated install --no-index --no-deps (Join-Path $PSScriptRoot $wheel[0].Name)
    if ($LASTEXITCODE -ne 0) { throw 'AgentFEM wheel installation failed.' }
    $forms = Join-Path $prefix 'share\agentfem\forms-v1'
    [IO.Directory]::CreateDirectory($forms) | Out-Null
    foreach ($file in $files) {
        if ($file.Name.StartsWith('forms-v1/')) {
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file.Name) -Destination $forms
        }
    }
    $script:stage = 'readiness'
    $script:pending = Join-Path $homeDir "$generation.cmd"
    [IO.File]::WriteAllText($pending, "@$marker`r`n" + $template.Replace('@GENERATION@',$generation), [Text.Encoding]::ASCII)
    $scope = Test-Readiness $pending
    $script:stage = 'publish'
    if ([IO.File]::Exists($launcher)) {
        [IO.File]::Replace($pending, $launcher, (Join-Path $homeDir "$generation.previous.cmd"))
    } else {
        [IO.File]::Move($pending, $launcher)
    }
    Write-Host "Ready ($scope). $launcher"
}

try {
    Install-Runtime
    $rc = 0
} catch {
    [Console]::Error.WriteLine("AFM-INSTALL-$($stage.ToUpperInvariant()): $($_.Exception.Message)")
} finally {
    if ($lockHandle) { $lockHandle.Dispose() }
    foreach ($key in $previous.Keys) {
        if ($null -eq $previous[$key]) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
    }
    if ($pending -and [IO.File]::Exists($pending)) { [IO.File]::Delete($pending) }
}
exit $rc
