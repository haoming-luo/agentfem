@echo off
rem SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
rem SPDX-License-Identifier: Apache-2.0
setlocal EnableExtensions DisableDelayedExpansion
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -File "%~dp0Install-AgentFEM.ps1" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Installation failed. Check the error above. No project was started.
if "%~1"=="" pause
exit /b %rc%
