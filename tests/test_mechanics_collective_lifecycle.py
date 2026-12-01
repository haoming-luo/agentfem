# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective accepted-state protection for existing material procedures."""
from pathlib import Path
import runpy

import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import mesh as dmesh
from agentfem import constitutive, fields, mesh, models, studies
from test_mechanics_resource_lifecycle import assert_same_state


def build(kind):
    if kind == "j2":
        helper = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_parallel_inelastic.py"))
        model, u = helper["_model_with_regions"](creep=False)
        return helper["_distributed_step"](model, u, creep=False)
    domain = dmesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    model = models.create(study=studies.viscoelastic_solid(dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.IsotropicGeneralizedMaxwell.from_prony(
        instantaneous_young_modulus=1000., instantaneous_poisson_ratio=.3,
        shear_relaxation_ratios=[.4], bulk_relaxation_ratios=[.4], relaxation_times=[1.]))
    for i, axis in enumerate("xyz"):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0.), component=i)
    model.fix(u, on=mesh.face(domain, axis="x", value=1.), component=0, value=.01)
    return model.step(target=u, duration=1., steps=2, progress=False)


@pytest.mark.parametrize("kind", ["j2", "viscoelastic"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("phase", ["energy", "iteration"])
def test_rank_local_failure_preserves_joint_boundary(kind, failure, phase, monkeypatch):
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("requires two ranks")
    step = build(kind)
    step.solve(until=.5)
    state, displacement, energy = step.state.snapshot(), step.solution.x.array.copy(), list(step.energy_history)
    original = step._record_energy
    def record(*args, **kwargs):
        original(*args, **kwargs)
        if MPI.COMM_WORLD.rank == 0:
            raise failure("injected rank-local publication failure")
    def reporter(event):
        if event.kind == "iteration" and MPI.COMM_WORLD.rank == 0:
            raise failure("injected rank-local progress failure")
    with monkeypatch.context() as patch:
        if phase == "energy":
            patch.setattr(step, "_record_energy", record)
        else:
            step.progress = reporter
        expected = failure if MPI.COMM_WORLD.rank == 0 else RuntimeError
        with pytest.raises(expected, match="failure"):
            step.solve()
    step.progress = False
    assert_same_state(step.state.snapshot(), state)
    np.testing.assert_array_equal(step.solution.x.array, displacement)
    assert step.energy_history == energy
    assert len(step.accepted_increments) == 1
    step.solve()
    reference = build(kind)
    reference.solve(until=.5)
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1.e-12, atol=1.e-14)
    assert_same_state(step.state.snapshot(), reference.state.snapshot())
