# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Activation is local to the material region, not a global time switch."""
from dataclasses import replace

import numpy as np
import pytest
from mpi4py import MPI

from test_parallel_inelastic import _distributed_step, _model_with_regions


def test_regional_activation_preserves_collective_clock_and_inactive_state():
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("regional distributed activation requires two ranks")
    model, u = _model_with_regions(creep=True)
    step = _distributed_step(model, u, creep=True)
    step.material = replace(step.material, materials={
        key: replace(value, activation_time=.04 if key == 1 else .08)
        for key, value in step.material.materials.items()
    })
    owned = step.state.domain.topology.index_map(step.state.domain.topology.dim).size_local
    points = len(step.state.stress.points)
    region = np.repeat(step.material.cell_regions[:owned], points)
    for end in (.02, .06, .1):
        step.solve(until=end)
        values = step.state.equivalent_creep_strain.values.reshape(-1)[:owned*points]
        assert step.accepted_time == pytest.approx(end)
        assert MPI.COMM_WORLD.allgather(step.accepted_time) == pytest.approx([end, end])
        for key, activation in ((1, .04), (2, .08)):
            selected = values[region == key]
            maximum = MPI.COMM_WORLD.allreduce(float(np.max(selected, initial=0.)), op=MPI.MAX)
            if end <= activation:
                assert maximum == 0.
            else:
                assert maximum > 0.
    assert step.last_solve_info.completed_step
