"""Load-path control independent of the section law and finite-element discretization."""
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import amplitudes, steps
from agentfem.diagnostics import ComputationalFailure
from agentfem.operators._plastic_shell import PlasticShellAssembly


def advance(control, *, fail=None, duration=4., time_controls=()):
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
            options={},accepted=lambda shell,f: history.append((f,shell.accepted_time,factor.value)),
            time_controls=time_controls)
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
    tool = SimpleNamespace(value=.3)
    def fail(t,dt):
        assert tool.value == pytest.approx(t/10)
        raise ValueError("invalid material")
    run,history,attempts,factor = advance(steps.automatic(),fail=fail,time_controls=[(tool,lambda t:t/10)])
    with pytest.raises(ValueError,match="invalid material"):
        run()
    assert not history and len(attempts)==1 and factor.value==0. and tool.value==.3


@pytest.mark.parametrize("force_controlled",[False,True])
def test_two_moving_shell_face_contacts_use_physical_clock_not_load_multiplier(force_controlled,tmp_path):
    from mpi4py import MPI
    from dolfinx import fem
    from agentfem import boundary_models as bm
    from agentfem import constitutive, mesh, models, operators, studies

    domain = mesh.mapped_grid(axes=([0.,1.],[0.,2.]),cell_type="triangle",
        mapping=lambda p:np.vstack((p,0*p[0])),comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3,assumption="shell"),mesh=domain)
    model.material(constitutive.FiniteStrainJ2Logarithmic(young=1000.,poisson=.3,yield_stress=20.))
    shell = operators.plastic_shell(model,thickness=.2,layers=3)
    everywhere = lambda x:np.full(x.shape[1],True)
    model.fix(shell.state.sub(0),on=everywhere,components=("x","y"))
    model.fix(shell.state.sub(1),on=everywhere,components=("x","y","z"))
    for side,name in ((-1.,"bottom"),(1.,"top")):
        # Start on the closed branch for the force-controlled test. No
        # angle, fitted stiffness or forming project enters the oracle.
        bottom_shift = .005 if force_controlled and side<0 else 0.
        surface = bm.rigid_plane(point=(0.,side*.1+bottom_shift),normal=(0.,-side))
        schedule = None if side<0 or force_controlled else bm.PrescribedRigidMotionSchedule(
            bm.prescribed_rigid_motion(translation=(0.,-.02)),0.,2.)
        control = bm.ForceControlledTranslation((0.,-1.),amplitudes.as_amplitude(lambda t:10*t),
            (0.,.05),.005,1.e-8) if force_controlled and side>0 else None
        model.add_boundary_model(bm.ShellProfileContact(
            body=bm.rigid_body(surface,motion_schedule=schedule),
            law=bm.frictionless_penalty_contact_law(1000.),axes=(0,2),signed_offset=side*.1,
            name=name,force_control=control))
    # No applied reference load. A zero load factor must NOT turn off contact.
    load = model.step(kind="nonlinear_static",target=shell,amplitude=amplitudes.constant(0.),
                      duration=2.,incrementation=steps.fixed(2))
    rows = []
    def accepted(s,f):
        displacement = s.state.sub(0).sub(2).collapse().x.array
        np.testing.assert_allclose(displacement,(.005 if force_controlled else 0.)-.01*f,rtol=0.,atol=1e-10)
        if force_controlled:
            assert load.tool_travel == pytest.approx(.02*f-.005,abs=1.e-10)
        forces = [fem.assemble_scalar(fem.form(p*dx)) for _,p,dx in load.contacts.values()]
        np.testing.assert_allclose(forces,[20.*f]*2,atol=1e-8,rtol=0.)
        rows.append((s.accepted_time,f))
        if force_controlled and f==.5:
            s.save(tmp_path/"half.json",path_identity="compression")
    load.solve(accepted=accepted)
    assert rows == [(1.,.5),(2.,1.)]
    if force_controlled:
        full = shell._accepted_state.x.array.copy()
        shell.load(tmp_path/"half.json",path_identity="compression")
        assert shell.accepted_time == 1.
        assert shell._tool_travels["top"]["travel"] == pytest.approx(.005)
        continuation = model.step(kind="nonlinear_static",target=shell,amplitude=amplitudes.constant(0.),
                                  duration=1.,incrementation=steps.fixed(1))
        continuation.solve()
        np.testing.assert_allclose(shell.state.x.array,full,rtol=0.,atol=1.e-10)
        assert continuation.tool_travel == pytest.approx(.015)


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
