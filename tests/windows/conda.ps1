# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Independent acceptance. Omit -Candidate to require the package on the public channel.
param([Parameter(Mandatory)][ValidateSet('tuna','conda-forge')][string]$Channel,
      [string]$Candidate, [string]$Root = 'D:\audit', [string]$Version)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if (Test-Path -LiteralPath $Root) { throw 'Require a fresh, empty audit location.' }
$source = if ($Channel -eq 'tuna') {
    'https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge'
} else { 'https://conda.anaconda.org/conda-forge' }
if (!$Version) {
    $Version = (Select-String -Path pyproject.toml -Pattern '^version = "([^"]+)"').Matches[0].Groups[1].Value
}
if (!$Version) { throw 'Missing version.' }
$native = (Get-Content docs/agentfem.json -Raw -Encoding UTF8 | ConvertFrom-Json).installation.windows_native_candidate
$controls = (Resolve-Path validation/portability).Path
$env:MAMBA_ROOT_PREFIX = "$Root\m"
$env:AGENTFEM_TELEMETRY = 'off'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$prefix = "$env:MAMBA_ROOT_PREFIX\envs\agentfem-env"
$null = New-Item -Type Directory -Path $Root
Set-Location -LiteralPath $Root
# A fresh machine can lack the VC runtime needed by the package manager
# itself. Extract its matching runtime beside it, never into System32.
foreach ($entry in $native.bootstrap_sha256.PSObject.Properties) {
    $archive = $entry.Name
    Invoke-WebRequest "$source/win-64/$archive" -OutFile $archive -UseBasicParsing
    if ((Get-FileHash $archive).Hash -ne $entry.Value) { throw "Digest mismatch: $archive" }
    tar.exe -xjf $archive 'Library/bin'
    if ($LASTEXITCODE) { throw "Cannot extract $archive" }
}
$mm = "$Root\Library\bin\micromamba.exe"
if ((& $mm --version) -ne '2.3.0') { throw 'Unexpected manager.' }
$channels = @()
if ($Candidate) {
    $uri = ([uri](Resolve-Path $Candidate).Path).AbsoluteUri
    $channels = @('-c', $uri)
}
$timer = [Diagnostics.Stopwatch]::StartNew()
& $mm create -y --no-rc --override-channels -p $prefix @channels -c $source "agentfem==$Version"
if ($LASTEXITCODE) { throw 'Conda install failed.' }
$elapsed = $timer.Elapsed.TotalSeconds
$packages = @(Get-ChildItem "$prefix\conda-meta\*.json" | ForEach-Object {
    $item = Get-Content $_.FullName -Raw | ConvertFrom-Json
    if ($Candidate -and $item.name -eq 'agentfem') {
        if (!$item.url.StartsWith('file:')) { throw 'Did not use candidate.' }
    } elseif (!$item.url.StartsWith("$source/")) { throw "Unexpected source: $($item.url)" }
    if ($item.name -in 'petsc','petsc4py') { throw 'Unexpected PETSc.' }
    $item.name
})
if ('agentfem' -notin $packages -or 'python-mumps' -notin $packages) { throw 'Incomplete environment.' }
$env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$prefix\Library\usr\bin;$env:SystemRoot\System32;$env:SystemRoot"
$launcher = "$prefix\Scripts\agentfem.exe"
$python = "$prefix\python.exe"
$check = $native.check
& $mm @check | Set-Content -Encoding utf8 doctor.json
if ($LASTEXITCODE) { throw 'Readiness check failed.' }
$report = Get-Content doctor.json -Raw | ConvertFrom-Json
if ($report.platform.route -ne 'native Windows' -or !$report.solver_ready -or $report.execution.distribution_version -ne $Version -or
    $report.toolchain.jit_ready -or !$report.required.precompiled_forms.available -or
    !$report.execution.accelerators.hex_arithmetic.available -or !$report.execution.accelerators.hill_surface.available) {
    throw 'Unexpected runtime identity or capabilities.'
}
& "$prefix\Scripts\agentfem-view.exe" --help
& $python -I -c "import mumps, pyvista, trame.app, trame.ui.vuetify3, trame.widgets.vtk, agentfem.viewer"
if ($LASTEXITCODE) { throw 'Viewer or direct solver unavailable.' }
@{version=$Version; channel=$Channel; candidate=[bool]$Candidate; packages=$packages.Count; install_seconds=$elapsed} |
    ConvertTo-Json | Set-Content -Encoding utf8 install.json
# Project execution is explicit acceptance only, outside the checkout and after readiness.
$templates = Join-Path $Root ('new user ' + [char]0x4e2d + [char]0x6587)
& $python -I "$controls\audit_installed.py" $launcher "$Root\inventory.json" --retain $templates --require-all --require steady-heat heat-campaign static-solid static-results structural-dynamics dynamic-results nonlinear-results
if ($LASTEXITCODE) { throw 'Installed template failure.' }
& $python -I "$controls\structural_checks.py" $templates
if ($LASTEXITCODE) { throw 'Numerical control failed.' }
