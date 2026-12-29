# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""First use of a mesh communicator: only defer automatic GC inside MPI."""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import _checked_linear, _nodal_transfer, provenance
from agentfem.mechanics.small_strain_material import SmallStrainMaterialStep


@pytest.mark.parametrize("initial", [True, False])
def test_gc_scopes_cover_readiness_solver_and_material_owner_census(initial):
    seen = []

    def gather(payload):
        assert not gc.isenabled()
        seen.append(payload)
        return [payload, payload]

    comm = SimpleNamespace(
        size=2, rank=0, allgather=gather, bcast=lambda obj, root: obj
    )
    mesh = SimpleNamespace(
        comm=comm,
        topology=SimpleNamespace(
            dim=2, index_map=lambda dim: SimpleNamespace(size_local=1)
        ),
    )
    solution = SimpleNamespace(function_space=SimpleNamespace(mesh=mesh))

    def settings():
        assert gc.isenabled() == initial
        return {"ksp_type": "cg"}

    problem = SimpleNamespace(
        options=SimpleNamespace(
            ksp_type="cg", rtol=1e-8, atol=1e-12, max_it=50, summary=settings
        ),
        solution=solution,
        bc_assembly="lift",
    )
    step = SimpleNamespace(
        solution=solution,
        response=SimpleNamespace(cauchy_stress=SimpleNamespace(points=(0, 1))),
    )
    before = gc.isenabled()
    try:
        (gc.enable if initial else gc.disable)()
        _checked_linear.validate(problem, None, None, False)
        assert seen == [None, (None, False, "lift", settings())]
        counts, scale = SmallStrainMaterialStep._global_material_status(
            step, ("warning", "in_domain", "invalid_state"), 0.5
        )
        assert counts["warning"] == counts["in_domain"] == 2
        assert counts["invalid_state"] == 0 and scale == 0.5
        assert provenance.collective_canonical_record(
            {"a": 1}, comm=comm, label="trial"
        ) == {"a": 1}
        assert gc.isenabled() == initial

        def fail(_):
            assert not gc.isenabled()
            raise RuntimeError("interrupted collective")

        comm.allgather = fail
        with pytest.raises(RuntimeError, match="interrupted collective"):
            provenance.collective_call(settings, comm=comm, label="test")
        assert gc.isenabled() == initial
    finally:
        (gc.enable if before else gc.disable)()


@pytest.mark.parametrize("empty", [False, True])
def test_new_transfer_checks_include_empty_geometry_and_preserve_gc(empty):
    values = np.zeros((0 if empty else 1, 3))
    seen = []

    def reduce(value, op):
        assert not gc.isenabled()
        assert op == MPI.LOR
        seen.append(bool(value))
        return value

    grid = SimpleNamespace(
        comm=SimpleNamespace(size=1, allreduce=reduce),
        geometry=SimpleNamespace(
            x=values, index_map=lambda: SimpleNamespace(size_local=len(values))
        ),
    )
    before = gc.isenabled()
    _nodal_transfer._distinct_vertices(grid)
    assert seen == [False]
    assert gc.isenabled() == before
