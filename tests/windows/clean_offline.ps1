# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Run as ContainerUser on an unmodified Windows base image with no network.
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\clean_host.ps1" -Offline
$target = Join-Path $env:USERPROFILE 'w'
$null = [IO.Directory]::CreateDirectory($target)
Copy-Item 'C:\inputs\kit' "$target\kit" -Recurse
$archives = @(Get-ChildItem -File -LiteralPath "$target\kit\archives")
$expected = @(Get-Content "$target\kit\win-64.txt" | Where-Object { $_ -match '^https:' })
if (-not $expected.Count -or $archives.Count -ne $expected.Count) { throw 'Incomplete offline kit.' }
Write-Host "Received $($archives.Count) locked runtime archives."
$before = [Environment]::GetLogicalDrives() -join ','
& C:\inputs\native_workflow.ps1 -Kit "$target\kit" -Destination $target -Offline
if ($before -ne ([Environment]::GetLogicalDrives() -join ',')) { throw 'Temporary drive left behind.' }
Get-Content "$target\checks.json"
