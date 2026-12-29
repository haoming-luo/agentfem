@echo off
rem SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
rem SPDX-License-Identifier: Apache-2.0
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call :test
set "result=%errorlevel%"
if not "%result%"=="0" echo Test failed. Keep this window or its log for diagnosis.
popd
if /i not "%~1"=="--ci" pause
exit /b %result%

:test
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\WindowsPowerShell\v1.0"
for %%V in (CC CXX INCLUDE LIB LIBPATH VSINSTALLDIR VCINSTALLDIR PYTHONPATH PYTHONHOME CONDA_PREFIX) do set "%%V="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "MAMBA_ROOT_PREFIX=%CD%\runtime\mamba"
set "AF_ENV=%CD%\runtime\env"
if exist runtime (
  echo This test needs a new directory. Extract the kit in a fresh folder.
  exit /b 1
)
if exist evidence exit /b 1
echo [1/3] Preparing a private Windows environment. No administrator access needed.
powershell.exe -NoProfile -Command "if ((Get-FileHash bootstrap.tar.bz2).Hash -ne '6283f25f8142606d86e81a43c7103b5d4f1d5c2027e3f9d7326eff23b33930d8') { exit 1 }" || exit /b 1
mkdir runtime || exit /b 1
tar.exe -xjf bootstrap.tar.bz2 -C runtime Library/bin/micromamba.exe || exit /b 1
runtime\Library\bin\micromamba.exe create -y --no-rc -p "%AF_ENV%" -f win-64.txt || exit /b 1

echo [2/3] Installing AgentFEM and the matching precompiled forms.
set "PATH=%AF_ENV%;%AF_ENV%\Scripts;%AF_ENV%\Library\bin;%AF_ENV%\Library\usr\bin;%PATH%"
for %%C in (cl clang gcc g++ cc msbuild) do (
  where.exe %%C >nul 2>&1
  if not errorlevel 1 exit /b 1
)
for %%W in (agentfem-*.whl) do (
  "%AF_ENV%\python.exe" -m pip install --no-deps --no-index "%%W" || exit /b 1
)
mkdir "%AF_ENV%\share\agentfem\forms-v1" || exit /b 1
copy /y "forms-v1\*" "%AF_ENV%\share\agentfem\forms-v1\" >nul || exit /b 1
"%AF_ENV%\Scripts\agentfem.exe" doctor --json >doctor.json || (type doctor.json & exit /b 1)

echo [3/3] Checking mechanics, heat transfer, material histories and rollback.
"%AF_ENV%\python.exe" verify_stiffness.py windows stiffness.json || exit /b 1
"%AF_ENV%\python.exe" verify_installed.py windows evidence || exit /b 1
for %%W in (accelerated\agentfem-*.whl) do (
  "%AF_ENV%\python.exe" -m pip install --no-deps --no-index --force-reinstall "%%W" || exit /b 1
)
"%AF_ENV%\python.exe" -c "from agentfem import _hill_surface; print(_hill_surface.__file__)" || exit /b 1
"%AF_ENV%\python.exe" standard_projects.py windows standard-inputs standard-results || exit /b 1
"%AF_ENV%\python.exe" shell_verification.py windows standard-results || exit /b 1
"%AF_ENV%\python.exe" axisymmetric_verification.py windows standard-results || exit /b 1
"%AF_ENV%\python.exe" periodic_verification.py windows standard-results || exit /b 1
echo Passed. Test summaries: evidence\measurements.json and standard-results\standard.json
exit /b 0
