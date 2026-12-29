@echo off
rem SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
rem SPDX-License-Identifier: Apache-2.0
setlocal EnableExtensions DisableDelayedExpansion
"%~dp0Install-AgentFEM.exe" %*
exit /b %errorlevel%
