# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Independent acceptance. Omit -Candidate to require the package on the public channel.
param([Parameter(Mandatory)][ValidateSet('tuna','conda-forge')][string]$Channel,
      [string]$Candidate, [string]$Root = 'D:\audit', [string]$Version, [switch]$CleanHost, [switch]$ReadyOnly)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($CleanHost) { & "$PSScriptRoot\clean_host.ps1" }
if (Test-Path -LiteralPath $Root) { throw 'Require a fresh, empty audit location.' }
if (!$Version) {
    $Version = (Select-String -Path pyproject.toml -Pattern '^version = "([^"]+)"').Matches[0].Groups[1].Value
}
if ($Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+|rc[0-9]+)?$') { throw 'Invalid version.' }
$native = (Get-Content docs/agentfem.json -Raw -Encoding UTF8 | ConvertFrom-Json).installation.windows_native_candidate
$source = if ($Channel -eq 'tuna') { $native.sources.mirror } else { $native.sources.default }
if (!$source.StartsWith('https://')) { throw 'Invalid package source.' }
$controls = (Resolve-Path validation/portability).Path
$contract = Get-Content "src/agentfem/release/$Version.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$requiredTemplates = @($contract.installed_templates)
if ($contract.target_version -ne $Version -or !$requiredTemplates.Count) { throw 'Missing template contract.' }
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
'CONDARC','MAMBARC','MAMBA_JSON','PYTHONHOME','PYTHONPATH' | ForEach-Object {
    Remove-Item "Env:$_" -ErrorAction SilentlyContinue
}
$env:MAMBA_ROOT_PREFIX = "$Root\m"
$env:AGENTFEM_TELEMETRY = 'off'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$prefix = "$env:MAMBA_ROOT_PREFIX\envs\agentfem-env"
$null = New-Item -Type Directory -Path $Root
Set-Location -LiteralPath $Root
$ProgressPreference = 'SilentlyContinue'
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
$before = & $mm --no-rc env list --json | ConvertFrom-Json
if ($LASTEXITCODE -or $null -eq $before.envs -or $before.envs -contains $prefix) {
    throw 'Expected a fresh manager without an AgentFEM environment.'
}
$timer = [Diagnostics.Stopwatch]::StartNew()
$setup = @($native.setup)
if ($setup[-1] -ne 'agentfem') { throw 'Unexpected package identity.' }
$setup = @($setup[0..($setup.Count - 2)] | ForEach-Object { $_.Replace('{source}', $source) })
$create, $options = $setup
& $mm $create @channels @options "agentfem==$Version"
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
$lookup = & $mm --no-rc env list --json | ConvertFrom-Json
if ($LASTEXITCODE -or $lookup.envs -notcontains $prefix) { throw "Manager did not register $prefix" }
$launcher = $native.check[0].Replace('{prefix}', $prefix)
$viewer = $native.viewer.Replace('{prefix}', $prefix)
$python = "$prefix\python.exe"
$check = $native.check[1..($native.check.Count - 1)]
$env:PYTHONPATH = "$Root\unrelated"
$null = New-Item -ItemType Directory -Path $env:PYTHONPATH
"raise RuntimeError('Foreign Python import')" | Set-Content -Encoding ascii "$env:PYTHONPATH\agentfem.py"
$timer.Restart()
& $launcher @check | Set-Content -Encoding utf8 doctor.json
if ($LASTEXITCODE) { throw 'Readiness check failed.' }
$doctorTime = $timer.Elapsed.TotalSeconds
$report = Get-Content doctor.json -Raw | ConvertFrom-Json
if (!$report.process_exit_observed -or $report.platform.route -ne 'native Windows' -or !$report.solver_ready -or $report.execution.distribution_version -ne $Version -or
    $report.toolchain.jit_ready -or !$report.required.precompiled_forms.available -or
    !$report.execution.accelerators.hex_arithmetic.available -or !$report.execution.accelerators.hill_surface.available) {
    throw 'Unexpected runtime identity or capabilities.'
}
& $viewer --help
if ($LASTEXITCODE) { throw 'Viewer CLI failed.' }
Remove-Item Env:PYTHONPATH
# Only the independent Python controls below need a direct interpreter.
$env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$prefix\Library\usr\bin;$env:PATH"
& $python -I -c "import mumps, pyvista, trame.app, trame.ui.vuetify3, trame.widgets.vtk, agentfem.viewer"
if ($LASTEXITCODE) { throw 'Viewer or direct solver unavailable.' }
$kernels = Get-ChildItem "$prefix\share\agentfem\forms-v1\*.pyd" | Measure-Object Length -Sum
$pack = $report.required.precompiled_forms
# Older public versions reported only one key per file.
$count = if ($pack.kernels) { $pack.kernels } else { $kernels.Count }
if ($Candidate -and (!$pack.kernels -or $pack.modules -ne $kernels.Count)) { throw 'Form inventory mismatch.' }
$summary = @{
    version=$Version; channel=$Channel; candidate=[bool]$Candidate; packages=$packages.Count
    install_seconds=$elapsed; powershell=$PSVersionTable.PSVersion.ToString()
    clean_host=[bool]$CleanHost; solver_ready=$report.solver_ready
    forms=$count; modules=$kernels.Count; kernel_bytes=$kernels.Sum; doctor_seconds=$doctorTime
}
$summary | ConvertTo-Json | Set-Content -Encoding utf8 install.json
Get-Content install.json
if ($ReadyOnly) { return }
# Project execution is explicit acceptance only, outside the checkout and after readiness.
$templates = Join-Path $Root ('new user ' + [char]0x4e2d + [char]0x6587)
& $python -I "$controls\audit_installed.py" $launcher "$Root\inventory.json" --retain $templates --require-all --require @requiredTemplates
if ($LASTEXITCODE) { throw 'Installed template failure.' }
& $python -I "$controls\structural_checks.py" $templates
if ($LASTEXITCODE) { throw 'Numerical control failed.' }

# Exercise both dependency resolutions on their own consumer CPUs.
if ($Candidate -and !$CleanHost) {
    & $python -E -s "$controls\verify_stiffness.py" windows "$Root\stiffness.json"
    if ($LASTEXITCODE) { throw 'Native operator verification failed.' }
    foreach ($probe in 'brick_modes', 'mixed_patches', 'shell_patches', 'volume_heat', 'motion_geometry') {
        & $python -E -s "$controls\verify_$probe.py" windows "$Root\$probe.json"
        if ($LASTEXITCODE) { throw "Installed comparison failed: $probe" }
    }
    & $python -E -s "$controls\check_mixed_fields.py" windows "$Root\mixed-fields.npz"
    if ($LASTEXITCODE) { throw 'Mixed-field capture failed.' }
}
