@echo off
rem SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
rem SPDX-License-Identifier: Apache-2.0
setlocal EnableExtensions DisableDelayedExpansion
rem Conda owns this file and the adjacent environment. No activation hooks.
set "PATH=%~dp0;%~dp0Scripts;%~dp0Library\bin;%~dp0Library\usr\bin;%SystemRoot%\System32;%SystemRoot%\System32\OpenSSH;%SystemRoot%"
for %%V in (PYTHONHOME PYTHONPATH PYTHONSTARTUP VIRTUAL_ENV CONDA_DEFAULT_ENV I_MPI_ROOT MSMPI_BIN MPI_HOME MPI_ROOT CC CXX INCLUDE LIB LIBPATH VSINSTALLDIR VCINSTALLDIR) do set "%%V="
set "CONDA_PREFIX=%~dp0."
set "PYTHONUTF8=1"
set "PYTHONSAFEPATH=1"
set "PYTHONNOUSERSITE=1"
"%~dp0Scripts\%~n0.exe" %*
exit /b %errorlevel%
