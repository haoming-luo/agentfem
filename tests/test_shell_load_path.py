"""Load-path control independent of the section law and finite-element discretization."""
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import amplitudes, steps
from agentfem.diagnostics import ComputationalFailure
from agentfem.operators._plastic_shell import PlasticShellAssembly


def advance(control, *, fail=None, duration=4.):
    factor = SimpleNamespace(value=0.)
    field = SimpleNamespace(x=SimpleNamespace(array=np.array([0.]),scatter_forward=lambda: None))
    assembly = SimpleNamespace(accepted_time=3., state=field)
    history, attempts = [], []

    def solve(work,bcs,*,time,dt,options):
        attempts.append((time,dt,factor.value))
        assert dt == pytest.approx(time-assembly.accepted_time)
        if fail is not None:
            fail(time,dt)
        field.x.array[:] = factor.value
        assembly.accepted_time = time
        return 4

    assembly.solve_increment = solve
    def run():
        return PlasticShellAssembly.solve_load_path(assembly,None,(),coefficient=factor,
            amplitude=amplitudes.ramp(0.,10.),incrementation=control,duration=duration,
            options={},accepted=lambda shell,f: history.append((f,shell.accepted_time,factor.value)))
    return run,history,attempts,factor


def test_fixed_path_preserves_requested_station_close_to_endpoint():
    controls = steps.at(.25,1.-5.e-13,1.)
    run,history,_,_ = advance(controls)
    assert run() == 3
    assert [row[0] for row in history] == list(controls.load_factors)
    assert history[-1] == (1.,7.,10.)


def test_failed_equilibrium_is_subdivided_and_not_published():
    def fail(t,dt):
        if dt>1.:
            raise ComputationalFailure(dict(code="AF-SHELL-NONLINEAR-DIVERGENCE",suggestions=[]),"reject")
    run,history,attempts,factor = advance(steps.automatic(initial=.5,minimum=.125,maximum=.5,
        cutback_factor=.5,growth_factor=2.),fail=fail)
    assert run() == 4
    assert [r[1] for r in history] == [4.,5.,6.,7.]
    assert len(attempts) > len(history) and factor.value == 10.


def test_permanent_error_restores_load_without_retry():
    def fail(t,dt):
        raise ValueError("invalid material")
    run,history,attempts,factor = advance(steps.automatic(),fail=fail)
    with pytest.raises(ValueError,match="invalid material"):
        run()
    assert not history and len(attempts)==1 and factor.value==0.
