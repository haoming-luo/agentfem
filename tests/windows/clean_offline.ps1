# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Run as ContainerUser on an unmodified Windows base image with no network.
$ErrorActionPreference = 'Stop'
$principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Expected standard user.' }
$online = @([Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() | Where-Object {
    $_.NetworkInterfaceType -ne 'Loopback' -and $_.OperationalStatus -eq 'Up'
})
if ($online.Count) { throw "Found active network adapter: $($online.Name)" }
foreach ($exe in 'python','py','cl','msbuild','conda','mpiexec') {
    if (Get-Command "$exe.exe" -ErrorAction SilentlyContinue) { throw "Unexpected $exe." }
}
# Windows ships a wsl.exe bootstrap stub even on images without a Linux guest.
$distros = @(Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' -ErrorAction SilentlyContinue)
$services = @(Get-Service -Name WslService,LxssManager -ErrorAction SilentlyContinue | Where-Object Status -eq Running)
if ($distros.Count -or $services.Count -or $env:WSL_DISTRO_NAME) { throw 'WSL environment present.' }
Write-Host 'No registered Linux distribution or running WSL service.'
foreach ($tools in 'Windows Kits','Microsoft Visual Studio') {
    foreach ($directory in $env:ProgramFiles,${env:ProgramFiles(x86)}) {
        if ($directory -and (Test-Path (Join-Path $directory $tools))) { throw "Unexpected $tools." }
    }
}
Write-Host "Windows $([Environment]::OSVersion.Version) user=$env:USERNAME network=none"
$target = Join-Path $env:USERPROFILE 'work'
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
