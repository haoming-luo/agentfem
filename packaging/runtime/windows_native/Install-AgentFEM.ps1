# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Compatibility shim. The native executable owns all install and recovery logic.
& (Join-Path $PSScriptRoot 'Install-AgentFEM.exe') @args
exit $LASTEXITCODE
