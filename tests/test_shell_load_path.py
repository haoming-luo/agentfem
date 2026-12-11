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


def test_stage_selection_and_failed_lowering_do_not_mutate_registered_steps():
    from mpi4py import MPI
    from agentfem import constitutive, loads, mesh, models, operators, studies
    domain = mesh.mapped_grid(axes=([0.,1.], [0.,1.]), cell_type="triangle",
        mapping=lambda p: np.vstack((p, 0*p[0])), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(constitutive.FiniteStrainJ2Logarithmic(young=1000., poisson=.3,
        yield_stress=10., hardening_modulus=100.))
    shell = operators.plastic_shell(model, thickness=.1, layers=3)
    edge = mesh.face(domain, axis="x", value=1., name="loaded end")
    moment = model.load(loads.shell_edge_moment((0.,-1.,0.), on=edge))
    force = model.traction((1.,0.,0.), on=edge)
    stage = model.stage("moments only")
    stage.activate_load(moment)
    kw = dict(kind="nonlinear_static", target=shell, duration=1., incrementation=steps.fixed(2),
              amplitude=amplitudes.ramp(0.,1.))
    only = model.step(**kw, configuration=stage)
    both = model.step(**kw)
    assert only.summary()["loads"] == (moment.name,)
    assert both.summary()["loads"] == (moment.name, force.name)
    with pytest.raises(ValueError, match="three"):
        loads.shell_edge_moment(1., on=edge)
    with pytest.raises(ValueError, match="registered"):
        model.step(**kw, F=42)
    with pytest.raises(TypeError, match="fixed Dirichlet"):
        model.step(**kw, constraints=[object()])
    assert model.steps == [only,both]

    # A reference-area load does work on translation only. Supply the
    # independent constant virtual field rather than solving for a displacement.
    import ufl
    from dolfinx import fem
    area_load = model.stage("area load")
    area_load.activate_load(loads.body_force((0.,0.,7.),domain=domain))
    distributed = model.step(configuration=area_load,**kw)
    virtual = fem.Function(shell.state.function_space)
    virtual.sub(0).interpolate(lambda x:np.vstack((0*x[0],0*x[0],2.+0*x[0])))
    virtual.sub(1).interpolate(lambda x:np.full((3,x.shape[1]),5.))
    distributed.scale.value = .5
    assert fem.assemble_scalar(fem.form(ufl.action(distributed.work,virtual))) == pytest.approx(7.)
