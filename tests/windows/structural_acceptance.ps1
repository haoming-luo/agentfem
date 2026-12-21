# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
# Run only on a disposable acceptance prefix after the no-example installation test.
param([Parameter(Mandatory)][string]$Root, [string]$CondaPrefix)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($CondaPrefix) {
    $prefix = $CondaPrefix
    $launcher = Join-Path $prefix 'agentfem.cmd'
} else {
    $launcher = Join-Path $Root 'af\agentfem.cmd'
    if ((Get-Content -Raw -LiteralPath $launcher) -notmatch 'AF_ROOT=%~dp0r\\([0-9a-f]{12})"') {
        throw 'Cannot locate the installed runtime.'
    }
    $prefix = Join-Path $Root "af\r\$($Matches[1])"
}
$python = Join-Path $prefix 'python.exe'
$hostPython = (Get-Command python.exe).Source
$env:AGENTFEM_TELEMETRY = 'off'
$env:PYTHONUTF8 = '1'
$runner = (Resolve-Path 'validation/portability').Path
$templates = Join-Path $Root 'templates'
if ($CondaPrefix) {
    # The Conda audit has already verified all templates under a Unicode path.
    $tested = Get-Item "$Root/new user *"
    if (@($tested).Count -ne 1) { throw 'Expected one template inventory.' }
    Move-Item -LiteralPath $tested.FullName -Destination $templates
    $env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$env:PATH"
} else {
    & $hostPython -I "$runner\audit_installed.py" $launcher "$Root\inventory.json" --retain $templates --require-all --require steady-heat heat-campaign static-solid static-results structural-dynamics dynamic-results nonlinear-results
    $hostPath = $env:PATH
    $env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$hostPath"
    & $python -I "$runner\structural_checks.py" $templates
    # Run the original reference comparisons, including a hard failure on unwanted
    # 3-D fallback. Keep the test runner and fixtures out of the installed prefix.
    $checks = Join-Path $Root 'native-tests'
    & $python -I -m pip --isolated install --target $checks pytest
    Copy-Item tests/test_hill_surface_native.py,tests/test_serial_shell_profiles.py,tests/test_serial_factor.py $checks
    & $python -I -c "import sys, mumps; sys.path.extend(sys.argv[1:]); import pytest; sys.exit(pytest.main(['-q', sys.argv[1] + '/test_hill_surface_native.py', sys.argv[1] + '/test_serial_shell_profiles.py', sys.argv[1] + '/test_serial_factor.py']))" $checks $runner
    $env:PATH = $hostPath
}
# The extension is a test prerequisite of one reviewed project. Never install
# it into an ordinary kit or use pip to replace any numerical dependency.
& $hostPython -I -m pip wheel --no-deps --wheel-dir "$Root\fixtures" examples/extensions/reference_material
$fixture = (Get-Item "$Root\fixtures\agentfem_reference_material-*.whl").FullName
# Use the runner's pip even if this disposable consumer has no pip.
& $hostPython -I -m pip --isolated --python $python install --no-index --no-deps $fixture
$required = @(
    'nafems_creep_cylinder', 'numisheet93_draw_bend', 'numisheet93_square_cup', 'spatial_shell_press',
    'extensions/reference_material/project', 'creep_heat_feedback', 'norton_constant_load',
    'norton_relaxation', 'reversible_creep_heat', 'tabulated_j2', 'thermal_creep_hold',
    'thermal_creep_life', 'thermal_cyclic_creep', 'small_strain_relaxation', 'history_material', 'reentrant_honeycomb',
    'elliptic_plate', 'geometric_elastic_cantilever', 'geometric_elastic_column',
    'shell_edge_bending', 'thermal_cylinder', 'composite_tet_dynamics',
    'explicit_nodal_pulse', 'linear_buckling_column', 'imperfect_column', 'shallow_arch_arc_length'
)
& $hostPython -I "$runner\audit_installed.py" $launcher "$Root\projects.json" --examples --full-length --run-timeout 3600 --require-all --retain "$Root\projects" --require @required
$env:PATH = "$prefix;$prefix\Scripts;$prefix\Library\bin;$hostPath"
& $python -I "$runner\structural_checks.py" --projects "$Root\projects"
# Independently regenerated Gmsh meshes can differ even for identical inputs.
# Keep the direct run and require a separate capture to reproduce it.
& $python -I "$runner\mesh_control.py" reentrant_honeycomb $Root "$Root\same-mesh"
& $python -I tools/verify_installed_archive.py $Root
# Checkpoint files can be referenced indirectly by a JSON descriptor.
# Validate all nested payloads before transferring the complete run.
foreach ($name in 'numisheet93_draw_bend','numisheet93_square_cup','spatial_shell_press') {
    & $python -I "$runner\verify_shell_checkpoints.py" "$Root\projects\$name"
}
