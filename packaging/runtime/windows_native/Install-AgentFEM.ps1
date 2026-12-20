# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Internal, per-user candidate. Keep the old launcher until the new doctor passes.
[CmdletBinding()]
param(
    [string]$Root = (Join-Path $env:LOCALAPPDATA 'AgentFEM-Q1'),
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
    if ($LASTEXITCODE -ne 0) { throw "Doctor failed. Check runtime DLLs or retry with -Repair. $raw" }
    $doctor = ($raw -join "`n") | ConvertFrom-Json
    if ($doctor.solver_ready -ne $true -or $doctor.required.precompiled_forms.available -ne $true) {
        throw 'Matching precompiled forms unavailable. Retry with -Repair.'
    }
    $forms = $doctor.required.precompiled_forms
    $available = if ($forms.scopes) { $forms.scopes } else { $forms.scope }
    if (-not $available) { throw 'Missing precompiled capability information.' }
    return ($available -join ', ')
}

function New-CacheAlias([string]$CachePath) {
    # Mamba nests its extracted files under the full channel URL. A Qt header
    # alone can consume 244 characters below pkgs on the mirror route.
    $settings = Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -ErrorAction SilentlyContinue
    if ($settings.LongPathsEnabled -eq 1) { return }
    $subst = Join-Path $env:SystemRoot 'System32\subst.exe'
    if (Test-Path -LiteralPath $subst) {
        foreach ($letter in 90..68) {
            $drive = [string][char]$letter + ':'
            if ("$drive\" -in [Environment]::GetLogicalDrives()) { continue }
            $null = & $subst $drive $CachePath
            if ($LASTEXITCODE -eq 0) { return $drive }
        }
    }
    throw 'The package cache needs a temporary drive letter for long archive paths. Check available drives or use a host with long paths enabled.'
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
    $homeDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
    [IO.Directory]::CreateDirectory($homeDir) | Out-Null
    $script:lockHandle = [IO.File]::Open((Join-Path $homeDir '.install.lock'), 'OpenOrCreate','ReadWrite','None')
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
    $generation = [Guid]::NewGuid().ToString('N').Substring(0,12)
    $prefix = Join-Path $homeDir "r\$generation"
    $cache = Join-Path $homeDir "cache\$Channel"
    $tool = Join-Path $cache 'Library\bin\micromamba.exe'
    [IO.Directory]::CreateDirectory($cache) | Out-Null
    Set-PrivateEnv MAMBA_ROOT_PREFIX $cache
    Set-PrivateEnv CONDA_PKGS_DIRS (Join-Path $cache 'pkgs')
    $packages = Join-Path $cache 'pkgs'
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
    & $tool --version
    if ($LASTEXITCODE -ne 0) { throw "Bootstrap exit $LASTEXITCODE. Check the matching Windows runtime libraries." }
    $explicit = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'win-64.txt'))
    if ($Channel -eq 'tuna') {
        $explicit = $explicit.Replace('https://conda.anaconda.org/conda-forge/', 'https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/')
    }
    $spec = Join-Path $cache 'explicit.txt'
    [IO.File]::WriteAllText($spec, $explicit, [Text.Encoding]::ASCII)
    $script:stage = 'environment'
    $options = @('create','-y','--no-rc','-p',$prefix,'-f',$spec)
    if ($Offline) { $options += '--offline' }
    $aliasDrive = New-CacheAlias $cache
    try {
        if ($aliasDrive) {
            Write-Host 'Using a short package cache path for this installation.'
            Set-PrivateEnv MAMBA_ROOT_PREFIX "$aliasDrive\"
            Set-PrivateEnv CONDA_PKGS_DIRS "$aliasDrive\pkgs"
        }
        & $tool @options
        if ($LASTEXITCODE -ne 0) { throw "Cannot create locked runtime from $Channel (exit $LASTEXITCODE). Check cache, network and disk space, then retry." }
    } finally {
        if ($aliasDrive) {
            & "$env:SystemRoot\System32\subst.exe" $aliasDrive /D
            if ($LASTEXITCODE -ne 0) { throw "Could not release temporary cache drive $aliasDrive" }
        }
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
