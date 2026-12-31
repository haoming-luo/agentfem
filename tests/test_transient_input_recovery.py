# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the actual load coefficient, not only displacement after a retry."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, mesh, operators, problems, state, time


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires rank-local input plans")
def test_nonlinear_first_order_time_inputs_agree_before_solving():
    comm = MPI.COMM_WORLD
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 4), comm=comm)
    u = fields.scalar_unknown(domain, name="u")
    old = u.value.copy()
    residual = (u.value - old + u.value**3 - 2.) * u.test * ufl.dx

    def make(other):
        return problems.nonlinear_first_order_transient_run(
            residual=residual, current=u, previous=old, dt=1., steps=1,
            update_load=None if comm.rank == 0 else other, progress=False)

    with pytest.raises(ValueError, match="across ranks"):
        make(time.input_update(lambda t: None, effects="rhs"))
    step = make(time.TimeInputPlan(()))
    # Guard the solve itself: a regression must fail on all ranks, not hang.
    assert comm.allreduce(int(step.update_load is not None), op=MPI.SUM) == 0
    step.run()
    np.testing.assert_allclose(u.value.x.array, 1., rtol=0., atol=1.e-9)


@contextmanager
def _oscillator(parameters, *, reject_once=False):
    """Spatially uniform u'' + u = 2 + t² with u(0) = v(0) = 0, a(0) = 2."""
    comm = MPI.COMM_WORLD
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 4), comm=comm)
    u = fields.scalar_unknown(domain, name="u")
    motion = state.second_order_state(u.value)
    motion.a.value.x.array[:] = 2.
    mass = operators.mass_operator(u)
    q = fem.Constant(domain, 2.)
    force = operators.from_ufl(q * u.test * ufl.dx, name="force")

    def load(t):
        nonlocal reject_once
        q.value = 2. + t**2
        if reject_once and t > 0. and comm.rank == 0:
            reject_once = False
            raise ValueError("rejected after writing load")

    step = problems.implicit_dynamics(
        state=motion, mass=mass, stiffness=mass, force=force, parameters=parameters,
        dt=.5, steps=2, progress=False,
        update_load=time.input_update(load, effects="rhs", identity={"law": "2+t²"}))
    try:
        yield step, q
    finally:
        step.close()


@pytest.mark.parametrize("restore", [False, True], ids=["increment", "checkpoint"])
def test_low_level_implicit_load_rolls_back_before_retry(tmp_path, restore):
    if restore:
        root = Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))
        with _oscillator(time.newmark()) as (reference, _):
            reference.run(until_step=1)
            path = reference.save_checkpoint(root / "station")

    with _oscillator(time.newmark(), reject_once=True) as (step, q):
        def advance():
            if restore:
                step.load_checkpoint(path)
            else:
                step.run(until_step=1)

        with pytest.raises((ValueError, RuntimeError), match="rejected after writing load"):
            advance()
        assert step.completed_steps == 0
        assert float(q.value) == 2.
        np.testing.assert_array_equal(step.state.u.value.x.array, 0.)
        advance()
        assert step.completed_steps == 1
        assert float(q.value) == 2.25
        step.run()
        # Average-acceleration Newmark integrates this quadratic exactly.
        for key, expected in zip("uva", (1., 2., 2.)):
            np.testing.assert_allclose(getattr(step.state, key).value.x.array,
                                       expected, rtol=0., atol=1.e-12)


@pytest.mark.parametrize("station,load_time", [(0, 0.), (1, 1./3.)])
def test_generalized_alpha_restores_the_weighted_load_station(tmp_path, station, load_time):
    # rho_inf=1/2 gives alpha_f=1/3; t_1=1/2 but the load acts at t=1/3.
    parameters = time.generalized_alpha(spectral_radius=.5)
    root = Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))
    with _oscillator(parameters) as (full, source), _oscillator(parameters) as (resumed, q):
        if station:
            full.run(until_step=station)
        assert float(source.value) == pytest.approx(2. + load_time**2)
        path = full.save_checkpoint(root / "station")
        resumed.load_checkpoint(path)
        assert float(q.value) == float(source.value)
        full.run()
        resumed.run()
        for key in "uva":
            np.testing.assert_allclose(getattr(resumed.state, key).value.x.array,
                                       getattr(full.state, key).value.x.array, rtol=0., atol=1.e-12)
