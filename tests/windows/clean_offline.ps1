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
foreach ($exe in 'python','py','cl','msbuild','wsl','conda','mpiexec') {
    if (Get-Command "$exe.exe" -ErrorAction SilentlyContinue) { throw "Unexpected $exe." }
}
foreach ($tools in 'Windows Kits','Microsoft Visual Studio') {
    foreach ($directory in $env:ProgramFiles,${env:ProgramFiles(x86)}) {
        if ($directory -and (Test-Path (Join-Path $directory $tools))) { throw "Unexpected $tools." }
    }
}
Write-Host "Windows $([Environment]::OSVersion.Version) user=$env:USERNAME network=none"
$target = Join-Path $env:USERPROFILE 'work'
$packages = Join-Path $target 'af\cache\conda-forge\pkgs'
$null = [IO.Directory]::CreateDirectory($packages)
Copy-Item 'C:\inputs\kit' "$target\kit" -Recurse
# Transfer only the archives. No extracted environment, Python, DLL directory or JIT cache.
Copy-Item 'C:\inputs\archives\*' $packages
& C:\inputs\native_workflow.ps1 -Kit "$target\kit" -Destination $target -Offline
Get-Content "$target\checks.json"
