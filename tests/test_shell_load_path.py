"""Load-path control independent of the section law and finite-element discretization."""
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import amplitudes, steps
from agentfem.diagnostics import ComputationalFailure
from agentfem.operators._plastic_shell import PlasticShellAssembly


def advance(control, *, fail=None, duration=4., time_controls=(), start=3.):
    factor = SimpleNamespace(value=0.)
    field = SimpleNamespace(x=SimpleNamespace(array=np.array([0.]),scatter_forward=lambda: None))
    assembly = SimpleNamespace(accepted_time=start, state=field)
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


def test_interrupt_restores_controls_without_retry():
    tool = SimpleNamespace(value=2.)

    def stop(t, dt):
        raise KeyboardInterrupt

    run, history, attempts, factor = advance(
        steps.automatic(initial=.25), fail=stop, time_controls=[(tool, lambda t: t)])
    with pytest.raises(KeyboardInterrupt):
        run()
    assert len(attempts) == 1 and not history
    assert (factor.value, tool.value) == (0., 2.)


def test_unit_clock_reaches_identical_stations_after_split():
    def segment(start, count):
        run, _, attempts, _ = advance(steps.fixed(count), start=start, duration=count)
        assert run() == count
        return [(time, dt) for time, dt, _ in attempts]

    full = segment(17., 560)
    split = segment(17., 1) + segment(18., 559)
    assert full == split == [(float(i), 1.) for i in range(18, 578)]


def test_nonuniform_grid_is_not_quantized_even_when_duration_equals_count():
    control = steps.at(.25, .50, .750000000001, 1.)
    run, history, _, _ = advance(control, duration=4.)
    assert run() == 4
    assert [r[1] for r in history] == [3. + 4. * f for f in control.load_factors]


def test_fixed_path_preserves_requested_station_close_to_endpoint():
    controls = steps.at(.25,1.-5.e-13,1.)
    run,history,_,_ = advance(controls)
    assert run() == 3
    assert [row[0] for row in history] == list(controls.load_factors)
    assert history[-1] == (1.,7.,10.)


def test_curved_shell_distributed_loads_use_physical_lengths_and_area():
    """A skew cylinder chart has area 6, and edge lengths sqrt(10) and 2."""
    from mpi4py import MPI
    from dolfinx import fem
    import ufl
    from agentfem import constitutive, mesh, models, studies, spaces, loads
    from agentfem.operators._plastic_shell import PlasticShellAssembly

    domain = mesh.mapped_grid(axes=([0., .5, 1.], [0., .5, 1.]), cell_type="triangle",
        mapping=lambda p: np.vstack((p, 0*p[0])), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    law = constitutive.FiniteStrainJ2Logarithmic(young=1000., poisson=.3, yield_stress=20.)
    model.material(law)
    s, t, _ = ufl.SpatialCoordinate(domain)
    X = ufl.as_vector((2*s+t, 3*ufl.sin(t), 3*(1-ufl.cos(t))))
    space = spaces.triangular_shell_space(domain)
    shell = PlasticShellAssembly(fem.Function(space), law, thickness=.1, layers=3, reference_surface=X)
    model.body_force((0., 0., 2.))
    edges = mesh.partition_boundaries(domain, right=lambda x: np.isclose(x[0], 1.),
                                      top=lambda x: np.isclose(x[1], 1.))
    model.traction((5., 0., 0.), on=edges["right"])
    model.load(loads.shell_edge_moment((0., 7., 0.), on=edges["top"]))
    stage = model.step(kind="nonlinear_static", target=shell, amplitude=amplitudes.constant(1.),
                       duration=1., incrementation=steps.fixed(1))
    for sub, component, expected in ((0, 2, 12.), (0, 0, 5*np.sqrt(10)), (1, 1, 14.)):
        virtual = fem.Function(space)
        virtual.sub(sub).sub(component).interpolate(lambda x: np.ones(x.shape[1]))
        work = fem.assemble_scalar(fem.form(ufl.action(stage.work, virtual)))
        assert work == pytest.approx(expected, rel=1.e-11)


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
@pytest.mark.parametrize("use_plan", [False, True])
def test_two_moving_shell_face_contacts_use_physical_clock_not_load_multiplier(force_controlled,tmp_path,use_plan):
    from agentfem import interactions, procedures, solvers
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
        law = bm.frictionless_penalty_contact_law(1000.)
        if use_plan:
            binding = interactions.ShellContact(
                property=interactions.ContactProperty(normal=law), plane="xz", signed_offset=side*.1)
            model.add_boundary_model(binding.tool(surface, motion=schedule, name=name, force_control=control))
        else:
            model.add_boundary_model(bm.ShellProfileContact(
                body=bm.rigid_body(surface,motion_schedule=schedule),
                law=law,axes=(0,2),signed_offset=side*.1, name=name,force_control=control))
    # No applied reference load. A zero load factor must NOT turn off contact.
    if use_plan:
        plan = procedures.NonlinearStaticPlan(model, shell, solvers.NonlinearSolverOptions(),
                                              amplitude=amplitudes.constant(0.))
        load = plan.step(model.stage("compression"), steps.fixed(2), duration=2.)
    else:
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
        path = tmp_path / "continued.xdmf"
        continuation = model.step(kind="nonlinear_static",target=shell,amplitude=amplitudes.constant(0.),
                                  duration=1.,incrementation=steps.fixed(1), output=path)
        for bad, message in (({"typo": [1]}, "Unknown section variable"),
                             ({"equivalent_plastic_strain": [4]}, "Section point"),
                             ({"equivalent_plastic_strain": [1, 1]}, "Duplicate shell output")):
            with pytest.raises(ValueError, match=message):
                continuation.solve_result(section_fields=bad, strict_output=True)
            assert shell.accepted_time == 1. and not path.exists()
        result = continuation.solve_result(section_fields={"equivalent_plastic_strain": iter((1, 3))},
                                           strict_output=True)
        from agentfem import results
        grid = results.read_visualization_frame(path)
        np.testing.assert_allclose(grid.point_data["U"][:, 2], -.005, atol=1.e-10)
        assert {"UR_CELL", "equivalent_plastic_strain_SP1", "equivalent_plastic_strain_SP3"} <= set(grid.cell_data)
        assert result.fields["equivalent_plastic_strain_SP3"].processing["section_point"] == 3
        assert result.metadata["field_output"]["frame_times"] == [2.]
        np.testing.assert_allclose(shell.state.x.array,full,rtol=0.,atol=1.e-10)
        assert continuation.tool_travel == pytest.approx(.015)


def test_moving_plane_friction_sticks_slides_and_restarts(tmp_path,monkeypatch):
    """An imposed planar slip has an exact elastic-stick/Coulomb-cap history."""
    from mpi4py import MPI
    from agentfem import boundary_models as bm
    from agentfem import constitutive, mesh, models, operators, studies
    domain = mesh.mapped_grid(axes=([0.,1.],[0.,2.]),cell_type="triangle",
        mapping=lambda p:np.vstack((p,0*p[0])),comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3,assumption="shell"),mesh=domain)
    model.material(constitutive.FiniteStrainJ2Logarithmic(young=1000.,poisson=.3,yield_stress=20.))
    shell = operators.plastic_shell(model,thickness=.2,layers=3)
    for sub in (0,1):
        model.fix(shell.state.sub(sub),on=lambda x:np.full(x.shape[1],True),components=("x","y","z"))
    surface = bm.rigid_plane(point=(0.,.09),normal=(0.,-1.))
    slide = bm.PrescribedRigidMotionSchedule(bm.prescribed_rigid_motion(translation=(.08,0.)),0.,2.)
    model.add_boundary_model(bm.ShellProfileContact(body=bm.rigid_body(surface,motion_schedule=slide),
        law=bm.frictionless_penalty_contact_law(1000.),axes=(0,2),signed_offset=.1,name="slider",
        friction=bm.penalty_coulomb_friction_law(.25,50.),track_work=True))
    def step(n):
        return model.step(kind="nonlinear_static",target=shell,amplitude=amplitudes.constant(0.),
                          duration=float(n),incrementation=steps.fixed(n))
    from agentfem.operators._shell_contact_state import ShellFaceEquilibrium
    bind = ShellFaceEquilibrium.__init__
    def reject_after_bind(*args):
        bind(*args)
        assert "slider" in shell._contact_history.rows
        raise ValueError("later face rejected")
    with monkeypatch.context() as scoped:
        scoped.setattr(ShellFaceEquilibrium,"__init__",reject_after_bind)
        with pytest.raises(ValueError,match="later face rejected"):
            step(2)
    assert not shell._contact_history.rows
    first,second = step(2),step(1)
    import json
    shell.save(tmp_path/"initial.json",path_identity="elastic-stick")
    assert "profile_friction" not in json.loads((tmp_path/"initial.json").read_text())
    def check(s,f):
        shear = s._contact_history.rows["slider"][1].state.committed["shear"].values
        np.testing.assert_allclose(shear,min(2.*s.accepted_time,2.5),rtol=0.,atol=2.e-12)
        if s.accepted_time==1.:
            s.save(tmp_path/"sliding.json",path_identity="elastic-stick")
    first.solve(accepted=check)
    assert first.contact_work("slider")==pytest.approx(.26)
    assert set(json.loads((tmp_path/"sliding.json").read_text())["profile_friction"])=={"slider"}
    # The 2-area rectangle is centred at (0.5, 1, 0.1). Both shear and
    # pressure act on its upper face, not at the shell midsurface.
    resultant = first.contact_resultant("slider")
    force,moment = resultant.force,resultant.moment
    assert resultant.measure==pytest.approx(2.)
    np.testing.assert_allclose(force,[5.,0.,-20.],atol=1.e-10)
    np.testing.assert_allclose(moment,np.cross([.5,1.,.1],force),atol=1.e-10)
    frozen = first.frozen_contact_load("slider")
    assert frozen.signed_offset==.1
    from dolfinx import fem
    import ufl
    stored = fem.form(ufl.dot(frozen.value,ufl.as_vector((1.,0.,0.)))*frozen.measure)
    assert fem.assemble_scalar(stored)==pytest.approx(5.)
    shell.load(tmp_path/"sliding.json",path_identity="elastic-stick")
    assert fem.assemble_scalar(stored)==pytest.approx(5.)  # snapshot did not revert
    with pytest.raises(ValueError,match="accepted"):
        first.contact_resultant("slider")
    check(shell,.5)
    at_checkpoint = step(1)
    assert at_checkpoint.contact_work("slider")==pytest.approx(.08)
    restored = at_checkpoint.contact_resultant("slider")
    np.testing.assert_allclose(restored.force,[4.,0.,-20.],atol=1.e-10)
    assert shell.accepted_time==1.
    second.solve(accepted=check)
    assert second.contact_work("slider")==pytest.approx(.26)
    assert shell.accepted_time==2.
    # Inject a failed local face update after global equilibrium, before
    # publishing any of the section, displacement or friction histories.
    third = step(1)
    evaluator = third._faces._friction["slider"][1]
    original = type(evaluator).evaluate
    monkeypatch.setattr(type(evaluator),"evaluate",
        lambda obj:np.array([np.nan]) if obj is evaluator else original(obj))
    saved_section = shell.section.snapshot()
    saved_state = shell.state.x.array.copy()
    with pytest.raises(ValueError,match="Nonfinite shell face friction"):
        third.solve()
    assert shell.accepted_time==2.
    np.testing.assert_array_equal(shell.state.x.array,saved_state)
    for name,value in saved_section.items():
        np.testing.assert_array_equal(shell.section.snapshot()[name],value)
    check(shell,1.)
    shell.load(tmp_path/"initial.json",path_identity="elastic-stick")
    shell.save(tmp_path/"rewound.json",path_identity="elastic-stick")
    assert "profile_friction" not in json.loads((tmp_path/"rewound.json").read_text())
    np.testing.assert_array_equal(shell._contact_history.rows["slider"][1].state.committed["shear"].values,0.)


def test_stage_selection_and_failed_lowering_do_not_mutate_registered_steps():
    from mpi4py import MPI
    from agentfem import constitutive, loads, mesh, models, operators, studies
    domain = mesh.mapped_grid(axes=([0.,1.], [0.,1.]), cell_type="triangle",
        mapping=lambda p: np.vstack((p, 0*p[0])), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(constitutive.FiniteStrainJ2Logarithmic(young=1000., poisson=.3,
        yield_stress=10., hardening_modulus=100.))
    shell = operators.plastic_shell(model, thickness=.1, layers=3)
    # Retain both end values and the quadratic edge midpoint.
    from agentfem import constraints
    u = shell.state.sub(0)
    u.interpolate(lambda x:np.vstack((0*x[0],0*x[0],1.+x[1])))
    anchors = constraints.hold_current(u,on=lambda x:np.isclose(x[0],0.),components="z")
    shell.state.x.array[:]=0.
    captured = np.zeros_like(shell.state.x.array)
    for cond in anchors.bcs:
        cond.set(captured)
    np.testing.assert_array_equal(np.sort(captured[captured!=0.]),[1.,1.5,2.])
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
