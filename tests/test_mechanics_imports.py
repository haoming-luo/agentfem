# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep API discovery separate from importing numerical procedures."""
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys


def test_discovery_and_shell_geometry_without_solver(tmp_path):
    subprocess.run(
        [sys.executable, "-c", """
import sys
from agentfem import mechanics
assert 'ImplicitCreepStep' in dir(mechanics)
assert set(mechanics.__all__) <= set(dir(mechanics))
assert 'agentfem.mechanics.creep' not in sys.modules
import numpy as np
basis = np.eye(3)[:, :2]
stretch = np.diag([1.25, 0.8, 1.])
lift = mechanics.surface_deformation_gradient(basis, stretch @ basis)
np.testing.assert_allclose(lift, stretch)
assert mechanics.surface_deformation_gradient is mechanics.shell.surface_deformation_gradient
assert not {'petsc4py', 'dolfinx', 'mpi4py', 'slepc4py'}.intersection(sys.modules)
"""],
        cwd=tmp_path, check=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )


def test_mechanics_public_objects_and_submodules_are_shared():
    from agentfem import mechanics

    for name in mechanics.__all__:
        value = getattr(mechanics, name)
        assert getattr(import_module(value.__module__), name) is value
        assert getattr(mechanics, name) is value
    assert mechanics.ImplicitCreepStep is mechanics.creep.ImplicitCreepStep
