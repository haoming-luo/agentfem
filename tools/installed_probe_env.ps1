# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


# Dot-source in each probe step. Never change the environment of artifact/gh steps.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$prefix = 'D:\af-consumer'
$env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$prefix\Library\usr\bin;$env:SystemRoot\System32;$env:SystemRoot"
foreach ($key in @('PYTHONHOME','PYTHONPATH','CONDA_PREFIX','CC','CXX','INCLUDE','LIB','LIBPATH','VSINSTALLDIR','VCINSTALLDIR')) {
  [Environment]::SetEnvironmentVariable($key, $null, 'Process')
}
$python = "$prefix\python.exe"
