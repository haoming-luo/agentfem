"""Global virtual-work differential with actual finite-plastic layer updates."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from agentfem.operators._plastic_shell import FlatPlasticShellAssembly
from test_linear_shell_foundation import mitc4_operator, roof, shell_operators


def test_shell_frame_reads_only_accepted_kinematics_and_named_layers():
    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_SELF)
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.)
    shell = FlatPlasticShellAssembly(fem.Function(W), law, thickness=.12, layers=3)
    shell.state.x.array[:] = 42.  # Deliberately unaccepted Newton iterate.
    frames = []
    def capture(time, *fields):
        frames.append((time, {f.name: f.x.array.copy() for f in fields}))
    info = shell.write_accepted_fields(capture, section_fields={"equivalent_plastic_strain": [1, 3]})
    time, fields = frames[0]
    assert time == 0. and set(fields) == {"U","UR_CELL","equivalent_plastic_strain_SP1","equivalent_plastic_strain_SP3"}
    assert all(np.all(v == 0.) for v in fields.values())
    assert info["equivalent_plastic_strain_SP1"]["reference_offset"] < 0.
    assert info["equivalent_plastic_strain_SP3"]["reference_offset"] > 0.
    with pytest.raises(ValueError, match="Duplicate shell output"):
        shell.write_accepted_fields(capture, section_fields={"equivalent_plastic_strain": [1, 1]})
    assert len(frames) == 1


def test_sub_ulp_translation_increment_is_not_lost_at_checkpoint(tmp_path):
    from agentfem.kernel._local_gradient import compensated_add
    mesh,W,_,_=roof(2,flat=True,comm=MPI.COMM_SELF)
    def build():
        law=FiniteStrainJ2Logarithmic(young=2000.,poisson=.3,yield_stress=10.,hardening_modulus=100.)
        return FlatPlasticShellAssembly(fem.Function(W),law,thickness=.12,layers=3,local_gradients=True)
    a=build(); local=a._local_translation
    a.state.x.array[local.translation]=64.
    ids=np.unique(local.src[:,:,0])
    tiny=np.linspace(0.,1.e-15,len(ids))
    a.state.x.array[ids],local.tail.x.array[ids]=compensated_add(a.state.x.array[ids],tiny)
    np.testing.assert_array_equal(a.state.x.array[ids],64.)
    a.refresh(time=1.,dt=1.)
    assert np.max(abs(local.field.x.array))>0.
    a._accept_current(1.)
    path=tmp_path/"shell.json";a.save(path,path_identity="translated")
    b=build();b.load(path,path_identity="translated")
    np.testing.assert_array_equal(b._local_translation.tail.x.array,local.tail.x.array)
    b._local_translation.update()
    np.testing.assert_array_equal(b._local_translation.field.x.array,local.field.x.array)


def test_cell_relative_shell_gradient_preserves_work_and_rigid_translation():
    mesh, W, _, _ = roof(2, flat=True, comm=MPI.COMM_SELF)
    v = fem.Function(W)
    v.sub(0).interpolate(lambda x: np.array([x[0]**2, .2*x[1], .4*x[0]]))
    snapshots=[]
    for relative, shift in [(False,0.),(True,0.),(True,2**16)]:
        q=fem.Function(W)
        q.sub(0).interpolate(lambda x, shift=shift: np.array([.011*x[0]+shift,-.005*x[1],.008*x[0]+shift]))
        q.sub(1).interpolate(lambda x: np.array([0*x[0],.01*x[0],0*x[0]]))
        mat=FiniteStrainJ2Logarithmic(young=2000.,poisson=.3,yield_stress=10.,hardening_modulus=100.)
        shell=FlatPlasticShellAssembly(q,mat,thickness=.12,layers=3,local_gradients=relative)
        shell.refresh(time=1.,dt=1.)
        snapshots.append([fem.assemble_scalar(fem.form(a)) for a in (
            shell.auxiliary_energy,ufl.action(shell.residual,v),ufl.action(ufl.action(shell.jacobian,v),v))])
    np.testing.assert_allclose(snapshots[0],snapshots[1],rtol=1e-9,atol=1e-11)
    np.testing.assert_allclose(snapshots[0],snapshots[2],rtol=1e-7,atol=1e-9)


def test_curved_reference_rigid_motion_and_plastic_tangent(tmp_path):
    from scipy.spatial.transform import Rotation
    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)
    def surface(s):
        return (1.4*s[0]+.2*s[1], .8*s[1], .3*s[0]**2-.2*s[1]**2+.15*s[0]*s[1])
    q, probe = fem.Function(W), fem.Function(W)
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10.,
                                   hardening_modulus=100.)
    shell = FlatPlasticShellAssembly(q, law, thickness=.12, layers=5,
                                     reference_surface=ufl.as_vector(surface(x)))
    probe.sub(0).interpolate(lambda s: np.array([s[0]**2, .7*s[0]*s[1], -.2*s[1]]))
    probe.x.scatter_forward()
    residual = fem.form(ufl.action(shell.residual, probe))
    tangent = fem.form(ufl.action(ufl.action(shell.jacobian, probe), probe))
    aux = fem.form(shell.auxiliary_energy)
    def integral(form):
        return domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)
    for angle, shift in ((np.zeros(3),0.), (np.zeros(3),.7), (np.array([.8,-.42,.33]),.7)):
        Q = Rotation.from_rotvec(angle).as_matrix()
        q.sub(0).interpolate(lambda s, Q=Q, shift=shift: (Q-np.eye(3))@np.array(surface(s))+shift)
        q.sub(1).interpolate(lambda s, angle=angle: np.broadcast_to(angle[:,None], s.shape))
        q.x.scatter_forward()
        shell.refresh(time=1., dt=1.)
        assert abs(integral(residual)) < 1e-10
        assert abs(integral(aux)) < 1e-18
        for layer in shell.section.layers:
            assert np.max(layer.trial["equivalent_plastic_strain"].values, initial=0.) < 1e-13
        gradients = shell.section.transaction.trial["F"].values
        assert np.max(np.abs(gradients.swapaxes(-1,-2) @ gradients-np.eye(3)), initial=0.) < 1e-12
        assert np.max(np.abs(shell.section.transaction.trial["resultants"].values), initial=0.) < 1e-10
    q.x.array[:] += .08*probe.x.array
    base = q.x.array.copy()
    def evaluate(h):
        q.x.array[:] = base+h*probe.x.array
        q.x.scatter_forward()
        shell.refresh(time=1., dt=1.)
        return integral(residual)
    evaluate(0.)
    plastic = max(np.max(layer.trial["equivalent_plastic_strain"].values, initial=0.)
                  for layer in shell.section.layers)
    assert domain.comm.allreduce(plastic, op=MPI.MAX) > 1e-4
    assembled = integral(tangent)
    assert abs(assembled) > 1.
    centered = (evaluate(1e-6)-evaluate(-1e-6))/2e-6
    assert centered == pytest.approx(assembled, rel=2e-5)
    evaluate(0.)
    shell._accept_current(1.)
    path = domain.comm.bcast(str(tmp_path/"chart.json") if domain.comm.rank == 0 else None)
    shell.save(path, path_identity="curved")
    # Same parameter mesh and material, translated physical surface. Its
    # metric and curvature are identical but the location relative to tools is not.
    other = FlatPlasticShellAssembly(fem.Function(W), law, thickness=.12, layers=5,
        reference_surface=ufl.as_vector(surface(x))+ufl.as_vector((0.,0.,1.)))
    with pytest.raises(ValueError, match="identity"):
        other.load(path, path_identity="curved")
    assert other.accepted_time == 0. and not np.any(other.state.x.array)
    resumed = FlatPlasticShellAssembly(fem.Function(W), law, thickness=.12, layers=5,
        reference_surface=ufl.as_vector(surface(x)))
    resumed.load(path, path_identity="curved")
    assert resumed.accepted_time == shell.accepted_time
    np.testing.assert_array_equal(resumed.state.x.array, shell.state.x.array)
    for run in (resumed,shell):
        run.state.x.array[:] -= .01*probe.x.array
        run.state.x.scatter_forward()
        run.refresh(time=2.,dt=1.)
    for key in shell.section.transaction.trial:
        np.testing.assert_allclose(resumed.section.transaction.trial[key].values,
            shell.section.transaction.trial[key].values,rtol=1e-11,atol=1e-12)


def test_curved_chart_rejects_layer_fold():
    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)
    X = ufl.as_vector((x[0], ufl.cos(x[1]), ufl.sin(x[1])))
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10.,
                                   hardening_modulus=100.)
    with pytest.raises(ValueError, match="folds"):
        FlatPlasticShellAssembly(fem.Function(W),law,thickness=2.2,layers=3,reference_surface=X)


def test_accepted_thickness_after_stretch_and_large_rotation():
    from scipy.spatial.transform import Rotation
    domain,W,_,_ = roof(2,flat=True,comm=MPI.COMM_WORLD)
    q = fem.Function(W)
    nu,t = .3,.08
    law = FiniteStrainJ2Logarithmic(young=2000.,poisson=nu,yield_stress=500.,hardening_modulus=100.)
    shell = FlatPlasticShellAssembly(q,law,thickness=t,layers=3)
    # Elastic Hencky solid at zero normal stress:
    # log(lambda3) = -nu/(1-nu) * log(lambda1*lambda2).
    rv = np.array([.2,1.3,-.3])
    Q = Rotation.from_rotvec(rv).as_matrix()
    for i,(sx,sy) in enumerate(((1.06,1.02),(1.,1.))):
        A = Q@np.diag((sx,sy,1.))
        q.sub(0).interpolate(lambda s, gradient=A-np.eye(3): gradient@s)
        q.sub(1).interpolate(lambda s:np.broadcast_to(rv[:,None],s.shape))
        q.x.scatter_forward()
        old = shell.section.accepted_normal_thickness()
        shell.refresh(time=i+1.,dt=1.)
        np.testing.assert_array_equal(shell.section.accepted_normal_thickness(),old)
        shell._accept_current(i+1.)
        np.testing.assert_allclose(shell.section.accepted_normal_thickness(),
            t*(sx*sy)**(-nu/(1-nu)),rtol=1e-11)


def test_plastic_thinning_against_equibiaxial_closed_form(record_property):
    """Peak thickness and permanent set, independent of any cup data."""
    domain,W,_,_ = roof(2,flat=True,comm=MPI.COMM_WORLD)
    q = fem.Function(W)
    E,nu,Y,H,t = 2000.,.3,20.,100.,.08
    shell = FlatPlasticShellAssembly(q,FiniteStrainJ2Logarithmic(
        young=E,poisson=nu,yield_stress=Y,hardening_modulus=H),thickness=t,layers=3)
    # Equal biaxial tension: principal plastic log strains are (p/2,p/2,-p).
    # e = (1-nu)*tau/E + p/2, tau = Y+H*p at peak; tau=0 after unload.
    e = .04
    p = (e-(1-nu)*Y/E)/(.5+(1-nu)*H/E)
    assert p > 0.
    peak = Y+H*p
    observed = []
    for i,(in_plane,stress) in enumerate(((e,peak),(.5*p,0.))):
        q.sub(0).interpolate(lambda x, stretch=np.expm1(in_plane): stretch*np.array([x[0],x[1],0*x[2]]))
        q.x.scatter_forward()
        shell.refresh(time=i+1.,dt=1.)
        shell._accept_current(i+1.)
        expected = t*np.exp(-p-2*nu*stress/E)
        thickness = shell.section.accepted_normal_thickness()
        np.testing.assert_allclose(thickness,expected,rtol=1e-10)
        for layer in shell.section.layers:
            np.testing.assert_allclose(layer.committed["equivalent_plastic_strain"].values,p,rtol=1e-10)
        if stress == 0.:
            np.testing.assert_allclose(shell.section.snapshot()["resultants"],0.,atol=1e-10)
        observed.append(expected)
    assert observed[0] < observed[1] < t
    record_property("initial_peak_unloaded_reference_thickness",[t,*observed])


@pytest.mark.parametrize("offset", [-.05, .05])
def test_shell_face_offset_virtual_work(offset):
    """Tilted director at either physical face, against an active rigid plane."""
    from agentfem.operators._finite_shell import shell_face_position

    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    q, probe = fem.Function(W), fem.Function(W)
    beta = .4
    q.sub(1).interpolate(lambda x: np.broadcast_to([[0.], [beta], [0.]], x.shape))
    probe.sub(1).interpolate(lambda x: np.broadcast_to([[0.], [1.], [0.]], x.shape))
    q.x.scatter_forward()
    probe.x.scatter_forward()
    point = shell_face_position(q, ufl.as_vector((0., 0., 1.)), signed_offset=offset)
    gap = point[0] - 2.
    potential = .5 * ufl.min_value(gap, 0.)**2 * ufl.dx
    torque = fem.form(ufl.derivative(potential, q, probe))
    measured = domain.comm.allreduce(fem.assemble_scalar(torque), op=MPI.SUM)
    reference = (.5 - 2. + offset*np.sin(beta))*offset*np.cos(beta)
    assert measured == pytest.approx(reference, rel=1e-10)

    # Place the plane at the middle mesh line in the tilted configuration.
    # Only x < 1/2 contributes; over the unit width, integrating (x-1/2)
    # gives -1/8. This checks both active area and the signed moment arm.
    gap = point[0] - (.5 + offset*np.sin(beta))
    potential = .5 * ufl.min_value(gap, 0.)**2 * ufl.dx
    dx_probe = fem.Function(W)
    dx_probe.sub(0).interpolate(lambda x: np.broadcast_to([[1.], [0.], [0.]], x.shape))
    dx_probe.x.scatter_forward()
    for direction, expected in ((dx_probe, -.125), (probe, -.125*offset*np.cos(beta))):
        form = fem.form(ufl.derivative(potential, q, direction))
        force_or_moment = domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)
        assert force_or_moment == pytest.approx(expected, abs=1e-12)


def test_contact_edge_inside_elements_converges(record_property):
    """An oblique director shifts the face, but not the analytic contact width."""
    from agentfem.operators._finite_shell import shell_face_position

    width, beta, offset = .4, .4, .05
    force = -width**2/2
    reference = np.array([force, force*offset*np.cos(beta), width**3/6])
    errors = []
    # Multiplying n by six keeps the contact edge at the same local
    # position inside its element. It never coincides with a mesh line.
    for n in (1, 6, 36):
        domain, W, _, _ = roof(n, flat=True, comm=MPI.COMM_WORLD)
        q, shift, tilt = (fem.Function(W) for _ in range(3))
        for f, part, vector in ((q, 1, [0., beta, 0.]), (shift, 0, [1., 0., 0.]),
                                (tilt, 1, [0., 1., 0.])):
            f.sub(part).interpolate(lambda x, v=np.array(vector)[:, None]: np.broadcast_to(v, x.shape))
            f.x.scatter_forward()
        face = shell_face_position(q, ufl.as_vector((0., 0., 1.)), signed_offset=offset)
        gap = face[0] - (width + offset*np.sin(beta))
        energy = .5 * ufl.min_value(gap, 0.)**2 * ufl.dx(metadata={"quadrature_degree": 2})
        forms = (ufl.derivative(energy, q, shift), ufl.derivative(energy, q, tilt), energy)
        values = [domain.comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM)
                  for form in forms]
        errors.append(np.abs((values-reference)/reference))
    record_property("relative_force_moment_energy_errors", np.asarray(errors).tolist())
    # The cut strip has area O(h), traction O(h) and energy density O(h²).
    # Interior cells integrate exactly. Allow roundoff in the rate checks.
    for coarse, fine in zip(errors, errors[1:]):
        assert np.all(fine <= coarse / np.array([35., 35., 210.]) + 1e-12)
    assert np.max(errors[-1]) < .001


@pytest.mark.parametrize("side", [-1, 1])
def test_physical_chart_face_and_load_tangent(side):
    domain, W, v, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)
    X = ufl.as_vector((x[0], x[1], 3.+.75*x[0]))
    q, probe = fem.Function(W), fem.Function(W)
    shell = FlatPlasticShellAssembly(q, FiniteStrainJ2Logarithmic(
        young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.),
        thickness=.1, layers=3, reference_surface=X)
    a, offset = .4, side*.05
    q.sub(1).interpolate(lambda s: np.broadcast_to([[0.], [a], [0.]], s.shape))
    probe.sub(1).interpolate(lambda s: np.broadcast_to([[0.], [1.], [0.]], s.shape))
    q.x.scatter_forward()
    probe.x.scatter_forward()
    face = shell.face_position(signed_offset=offset)
    def integral(form):
        return domain.comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM)
    # Initial unit normal = (-.6, 0, .8); chart has area factor 1.25.
    nz = .6*np.sin(a)+.8*np.cos(a)
    dnz = .6*np.cos(a)-.8*np.sin(a)
    potential = 1.25*face[2]*ufl.dx
    assert integral(potential) == pytest.approx(1.25*(3.375+offset*nz))
    load = ufl.derivative(potential,q,v)
    assert integral(ufl.action(load,probe)) == pytest.approx(1.25*offset*dnz)
    _, J = shell._equilibrium_forms(load)
    # Difference isolates the external term from the material response.
    assert integral(ufl.action(ufl.action(J-shell.jacobian,probe),probe)) == pytest.approx(
        1.25*offset*nz)


def test_two_face_plane_open_close_cycle():
    """Two rigid parallel planes: no force in clearance, only the closer face loads."""
    from agentfem.operators._finite_shell import shell_face_position

    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    q, probe = fem.Function(W), fem.Function(W)
    axis = ufl.as_vector((0., 0., 1.))
    probe.sub(0).interpolate(lambda x: np.broadcast_to([[0.], [0.], [1.]], x.shape))
    probe.x.scatter_forward()
    reactions, energies = [], []
    for side in (-1, 1):
        face = shell_face_position(q, axis, signed_offset=side*.05)
        gap = .06-side*face[2]
        potential = .5*1000*ufl.min_value(gap, 0.)**2*ufl.dx
        reactions.append(fem.form(ufl.derivative(potential, q, probe)))
        energies.append(fem.form(potential))
    previous_shift = previous_force = work = 0.
    # Include contact onset and release: force is linear between samples,
    # so the trapezoidal force-displacement integral is exact here.
    for shift in (0., .01, .02, .01, 0., -.01, -.02, -.01, 0.):
        q.sub(0).interpolate(lambda x, shift=shift: np.broadcast_to([[0.], [0.], [shift]], x.shape))
        q.x.scatter_forward()
        values = [domain.comm.allreduce(fem.assemble_scalar(r), op=MPI.SUM) for r in reactions]
        expected = (1000*min(shift+.01, 0.), 1000*max(shift-.01, 0.))
        np.testing.assert_allclose(values, expected, atol=1e-11)
        force = sum(values)
        work += .5*(previous_force+force)*(shift-previous_shift)
        stored = domain.comm.allreduce(sum(fem.assemble_scalar(e) for e in energies), op=MPI.SUM)
        np.testing.assert_allclose([work, stored], 500*max(abs(shift)-.01, 0.)**2, atol=1e-12)
        previous_shift, previous_force = shift, force


def test_two_sided_contact_under_reversing_force():
    """The free normal displacement selects a face; no contact set is prescribed."""
    comm = MPI.COMM_WORLD
    domain, W, v, _ = roof(2, flat=True, comm=comm)
    q = fem.Function(W)
    shell = FlatPlasticShellAssembly(q, FiniteStrainJ2Logarithmic(
        young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.),
        thickness=.1, layers=3)
    locked = [np.asarray(W.sub(part).sub(axis).collapse()[1]).ravel()
              for part, axis in ((0,0),(0,1),(1,0),(1,1),(1,2))]
    bc = fem.dirichletbc(fem.Function(W), np.unique(np.concatenate(locked)).astype(np.int32))
    z = ufl.split(q)[0][2]
    load = fem.Constant(domain, 0.)
    gaps = [.06-side*shell.face_position(signed_offset=side*.05)[2] for side in (-1,1)]
    # A weak centering support makes equilibrium unique in the open gap.
    energies = [.5*1000.*ufl.min_value(g, 0.)**2*ufl.dx for g in gaps]
    work = (load-100.*z)*ufl.split(v)[0][2]*ufl.dx - ufl.derivative(sum(energies),q,v)
    reactions = [fem.form(-1000.*ufl.min_value(g, 0.)*ufl.dx) for g in gaps]
    options = {"snes_rtol":1e-10,"snes_atol":1e-11,"snes_max_it":12,
               "ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"}
    for i, force in enumerate((.5, 3., .5, -3., 0.), start=1):
        load.value = force
        shell.solve_increment(work,[bc],time=float(i),dt=1.,options=options)
        # F = 100 z + sign(z) 1000 (|z|-0.01)_+ on the unit-area patch.
        expected = force/100 if abs(force)<=1 else np.sign(force)*(abs(force)+10)/1100
        np.testing.assert_allclose(q.sub(0).collapse().x.array.reshape(-1,3)[:,2],expected,atol=1e-11)
        measured = [comm.allreduce(fem.assemble_scalar(form),op=MPI.SUM) for form in reactions]
        np.testing.assert_allclose(measured,[1000*max(-expected-.01,0),1000*max(expected-.01,0)],atol=1e-10)


def test_wedge_tools_moving_contact_patch():
    """Manufactured load, free normal DOFs, planar tools widening along x."""
    comm = MPI.COMM_WORLD
    domain, W, v, _ = roof(4, flat=True, comm=comm)
    q = fem.Function(W)
    shell = FlatPlasticShellAssembly(q, FiniteStrainJ2Logarithmic(
        young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.),
        thickness=.1,layers=3)
    locked = [np.asarray(W.sub(part).sub(axis).collapse()[1]).ravel()
              for part,axis in ((0,0),(0,1),(1,0),(1,1),(1,2))]
    bc = fem.dirichletbc(fem.Function(W),np.unique(np.concatenate(locked)).astype(np.int32))
    x = ufl.SpatialCoordinate(domain)[0]
    slope,clear,k = .04,.01,1000.
    norm = np.hypot(1.,slope)
    amplitude = fem.Constant(domain,0.)
    load = 100.*amplitude
    potential = 0
    forms = []
    for side in (-1,1):
        face = shell.face_position(signed_offset=side*.05)
        gap = (.05+clear+slope*face[0]-side*face[2])/norm
        pressure = -k*ufl.min_value(gap,0.)
        potential += .5*k*ufl.min_value(gap,0.)**2*ufl.dx
        load += side*k/norm**2*ufl.max_value(side*amplitude-clear-slope*x,0.)
        # Moment of the actual normal force about the global Y axis, r x f.
        forms.append([fem.form(expr*ufl.dx) for expr in (
            pressure/norm,(slope*face[2]+side*face[0])*pressure/norm,
            pressure**2/(2*k),ufl.conditional(ufl.lt(gap,0.),1.,0.))])
    work = (load-100*ufl.split(q)[0][2])*ufl.split(v)[0][2]*ufl.dx - ufl.derivative(potential,q,v)
    for step,z in enumerate((.005,.02,.04,.02,0.,-.04,0.),1):
        amplitude.value = z
        shell.solve_increment(work,[bc],time=float(step),dt=1.,options={
            "snes_rtol":1e-10,"snes_atol":1e-11,"snes_max_it":16,"ksp_type":"preonly",
            "pc_type":"lu","pc_factor_mat_solver_type":"mumps"})
        np.testing.assert_allclose(q.sub(0).collapse().x.array.reshape(-1,3)[:,2],z,atol=1e-10)
        stored = comm.allreduce(fem.assemble_scalar(fem.form(50*ufl.split(q)[0][2]**2*ufl.dx)),op=MPI.SUM)
        for side, row in zip((-1,1),forms):
            # Linear pressure on [0,a], resultant at x=a/3.
            a = max(0.,(side*z-clear)/slope)
            force = k*slope*a*a/(2*norm**2)
            torque = force*(slope*(z+side*.05)+side*a/3)
            energy = k*slope**2*a**3/(6*norm**2)
            measured = [comm.allreduce(fem.assemble_scalar(f),op=MPI.SUM) for f in row]
            np.testing.assert_allclose(measured,(force,torque,energy,a),rtol=1e-8,atol=1e-10)
            stored += measured[2]
        # Integrate net applied force over translation, splitting at contact onset.
        external_work = 50*z*z+k*max(abs(z)-clear,0.)**3/(6*slope*norm**2)
        assert stored == pytest.approx(external_work,rel=1e-8,abs=1e-10)


def test_free_shell_on_normal_spring():
    """A free translation is supported solely by the external load tangent."""
    comm = MPI.COMM_WORLD
    domain, W, v, _ = roof(2, flat=True, comm=comm)
    q = fem.Function(W)
    shell = FlatPlasticShellAssembly(q, FiniteStrainJ2Logarithmic(
        young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.),
        thickness=.1, layers=3)
    locked = [np.asarray(W.sub(part).sub(axis).collapse()[1]).ravel()
              for part,axis in ((0,0),(0,1),(1,0),(1,1),(1,2))]
    bc = fem.dirichletbc(fem.Function(W), np.unique(np.concatenate(locked)).astype(np.int32))
    dz = shell.face_position(signed_offset=.05)[2]-.05
    # Pressure 2 and support stiffness 100 give uniform lift 0.02.
    work = (2.-100.*dz)*ufl.split(v)[0][2]*ufl.dx
    shell.solve_increment(work,[bc],time=1.,dt=1.,options={
        "snes_rtol":1e-10,"snes_atol":1e-11,"snes_max_it":8,
        "ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"})
    displacement = q.sub(0).collapse().x.array.reshape(-1,3)
    np.testing.assert_allclose(displacement[:,2],.02,rtol=1e-8,atol=1e-11)
    assert shell.accepted_time == 1.


@shell_operators
def test_plastic_global_virtual_work_linearization(operator):
    domain, W, _, _ = roof(3, flat=True, distorted=True, comm=MPI.COMM_WORLD, operator=operator)
    q, delta, probe = (fem.Function(W) for _ in range(3))
    law = FiniteStrainJ2Logarithmic(young=210000., poisson=.3, yield_stress=250.,
                                   hardening_modulus=1000.)
    assembly = FlatPlasticShellAssembly(q, law, thickness=.02, layers=3)
    for f, scale in ((q, 1.), (delta, .13), (probe, -.27)):
        f.sub(0).interpolate(lambda x, scale=scale: scale*np.array([.02*x[0], .01*x[1], .25*x[0]**2]))
        f.sub(1).interpolate(lambda x, scale=scale: scale*np.array([.03*x[1], -.5*x[0], .01*x[1]]))
        f.x.scatter_forward()
    assembly.refresh(time=.1, dt=.1)
    assembly.section.commit()
    q.x.array[:] *= 1.1
    q.x.scatter_forward()
    base = q.x.array.copy()
    assembly.refresh(time=.2, dt=.1)
    jac = fem.form(ufl.action(ufl.action(assembly.jacobian, delta), probe))
    res = fem.form(ufl.action(assembly.residual, probe))
    def integral(form):
        return domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)
    expected = integral(jac)
    samples = []
    for sign in (-1., 1.):
        q.x.array[:] = base+sign*1e-6*delta.x.array
        q.x.scatter_forward()
        assembly.refresh(time=.2, dt=.1)
        samples.append(integral(res))
    assert abs(expected) > 1e-6
    assert abs((samples[1]-samples[0])/2e-6/expected-1) < 2e-6


def test_joint_shell_checkpoint(tmp_path):
    comm = MPI.COMM_WORLD
    _, W, _, _ = roof(3, flat=True, distorted=True, comm=comm)
    q = fem.Function(W)
    law = FiniteStrainJ2Logarithmic(young=210000., poisson=.3, yield_stress=250.,
                                   hardening_modulus=1000.)
    assembly = FlatPlasticShellAssembly(q, law, thickness=.02, layers=3)
    q.sub(0).interpolate(lambda x: np.array([.02*x[0], .01*x[1], .25*x[0]**2]))
    q.sub(1).interpolate(lambda x: np.array([.03*x[1], -.5*x[0], .01*x[1]]))
    q.x.scatter_forward()
    assembly.refresh(time=.1, dt=.1)
    assembly._accept_current(.1)
    accepted_q = q.x.array.copy()
    accepted_layers = assembly.section.snapshot()
    # A checkpoint taken while testing a predictor must represent one
    # accepted increment, not a mix of old history and predicted motion.
    q.x.array[:] *= 1.2
    q.x.scatter_forward()
    assembly.refresh(time=.2, dt=.1)
    path = comm.bcast(str(tmp_path/"joint.json") if comm.rank == 0 else None, root=0)
    saved = assembly.save(path, path_identity="prescribed-patch")
    assert saved.coordinate_value == .1 and saved.metadata["accepted_increment"] == 1
    assert saved.schema == "private-flat-plastic-shell.v1"
    assert str(saved.path) == path and not saved.portable
    # Same displacement space and path, wrong physical section. The vector
    # bundle can be read before the layer reader notices the mismatch.
    other = FlatPlasticShellAssembly(fem.Function(W), law,
                                     thickness=.03 if comm.rank == 0 else .02, layers=3)
    original_layers = other.section.snapshot()
    with pytest.raises(ValueError, match="differs from the current analysis"):
        other.load(path, path_identity="prescribed-patch")
    assert other.accepted_time == 0.
    np.testing.assert_array_equal(other.state.x.array, 0.)
    for key, value in other.section.snapshot().items():
        np.testing.assert_array_equal(value, original_layers[key])
    if comm.size > 1:
        with pytest.raises(ValueError, match="differs between ranks"):
            other.save(path, path_identity="prescribed-patch")
        # The failed replacement must leave the accepted manifest usable.
    fresh = FlatPlasticShellAssembly(fem.Function(W), law, thickness=.02, layers=3)
    with pytest.raises(ValueError, match="identity"):
        fresh.load(path, path_identity="different-load-program")
    fresh.load(path, path_identity="prescribed-patch")
    assert fresh.accepted_time == .1
    np.testing.assert_allclose(accepted_q, fresh.state.x.array, atol=1e-13)
    for key, value in fresh.section.snapshot().items():
        np.testing.assert_array_equal(value, accepted_layers[key])
    q.x.array[:] = accepted_q
    for run in (assembly, fresh):
        run.state.x.array[:] *= .9
        run.state.x.scatter_forward()
        run.refresh(time=.2, dt=.1)
    for key in assembly.section.transaction.trial:
        np.testing.assert_allclose(assembly.section.transaction.trial[key].values,
                                   fresh.section.transaction.trial[key].values, atol=1e-12)


@pytest.mark.parametrize("local_gradients",[False,True])
def test_rejected_global_increment_restores_fields_and_history(local_gradients):
    comm = MPI.COMM_WORLD
    _, W, v, _ = roof(3, flat=True, comm=comm)
    q = fem.Function(W)
    law = FiniteStrainJ2Logarithmic(young=1000., poisson=.3, yield_stress=5.,
                                   hardening_modulus=100.)
    assembly = FlatPlasticShellAssembly(q, law, thickness=.02, layers=3,local_gradients=local_gradients)
    q.sub(0).interpolate(lambda x: np.array([.03*x[0], .01*x[1], .02*x[0]**2]))
    q.sub(1).interpolate(lambda x: np.array([0.*x[0], -.04*x[0], 0.*x[1]]))
    q.x.scatter_forward()
    assembly.refresh(time=.1, dt=.1)
    assembly._accept_current(.1)
    accepted = q.x.array.copy()
    old = assembly.section.snapshot()
    q.x.array[:] *= 1.1  # Predict the next iterate without accepting it.
    force = ufl.split(v)[0][0]*ufl.dx
    from agentfem.diagnostics import ComputationalFailure
    with pytest.raises(ComputationalFailure, match="increment rejected") as failure:
        assembly.solve_increment(force, [], time=.2, dt=.1, options={"snes_max_it": 0})
    report = failure.value.as_dict()
    assert report["code"] == "AF-SHELL-NONLINEAR-DIVERGENCE"
    assert report["stage"] == "nonlinear_solve" and report["reason"] < 0
    assert report["time"] == .2 and report["iterations"] == 0
    assert assembly.accepted_time == .1
    np.testing.assert_array_equal(q.x.array, accepted)
    for key, value in old.items():
        np.testing.assert_array_equal(assembly.section.transaction.trial[key].values, value)
        np.testing.assert_array_equal(assembly.section.transaction.committed[key].values, value)


@pytest.mark.parametrize("local_gradients",[False,True])
def test_moment_loaded_strip_unloading(tmp_path, record_property,local_gradients):
    _moment_strip(3, tmp_path, record_property, local_gradients=local_gradients)


def _owned_j2_section_work(section,law,area,thickness_weights):
    F = section.transaction.committed["F"].owned_values
    energy = 0.
    for j,layer in enumerate(section.layers):
        old = layer.committed
        Fe = F[:,j] @ np.linalg.inv(old["plastic_deformation_gradient"].owned_values)
        logs = np.log(np.linalg.svd(Fe,compute_uv=False))
        density = law.shear_modulus*np.sum((logs-logs.mean(axis=1,keepdims=True))**2,axis=1)
        density += .5*law.bulk_modulus*logs.sum(axis=1)**2
        density += .5*law.hardening_modulus*old["equivalent_plastic_strain"].owned_values**2
        density += old["plastic_dissipation"].owned_values
        energy += thickness_weights[j]*np.dot(area,density)
    return energy


@pytest.mark.parametrize("tool_surface", ["edge", "face"])
def test_plastic_strip_between_reversing_edge_tools(record_property, tool_surface):
    """Compare tip line tools and distributed face tools; tip motion is free."""
    _reversing_tool_strip(record_property, tool_surface, subdivisions=2)


def _reversing_tool_strip(record_property, tool_surface, *, subdivisions):
    from dolfinx import mesh
    comm = MPI.COMM_WORLD
    domain,W,v,_ = roof(subdivisions,flat=True,comm=comm)
    q = fem.Function(W)
    E,t,Y = 1000.,.1,2.
    law = FiniteStrainJ2Logarithmic(young=E,poisson=0.,yield_stress=Y,hardening_modulus=100.)
    shell = FlatPlasticShellAssembly(q,law,thickness=t,layers=3)
    left = mesh.locate_entities_boundary(domain,1,lambda x: np.isclose(x[0],0.))
    right = mesh.locate_entities_boundary(domain,1,lambda x: np.isclose(x[0],1.))
    locked = [fem.locate_dofs_topological(W,1,left)]
    for part,axis in ((0,1),(1,0),(1,2)):
        locked.append(np.asarray(W.sub(part).sub(axis).collapse()[1]).ravel())
    bc = fem.dirichletbc(fem.Function(W),np.unique(np.concatenate(locked)).astype(np.int32))
    tags = mesh.meshtags(domain,1,np.sort(right),np.ones(len(right),np.int32))
    ds = ufl.Measure("ds",domain=domain,subdomain_data=tags)(1)
    clearance,k = .025,10.
    travel = fem.Constant(domain,0.)
    potential = 0
    probes = []
    distributed = tool_surface == "face"
    measure = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6}) if distributed else ds
    # A reference footprint avoids adding fictitious tangential edge forces.
    footprint = ufl.conditional(ufl.gt(ufl.SpatialCoordinate(domain)[0], .5), 1., 0.) if distributed else 1.
    active_area = []
    for side in (-1,1):
        face = shell.face_position(signed_offset=side*t/2)
        gap = clearance+t/2-side*(face[2]-travel)
        pressure = -k*ufl.min_value(gap,0.)
        potential += .5/k*pressure**2*footprint*measure
        probes.extend((fem.form(pressure*footprint*measure),fem.form(face[0]*pressure*footprint*measure)))
        if distributed:
            active_area.append(fem.form(ufl.conditional(ufl.lt(gap,0.), footprint, 0.)*measure))
    work = -ufl.derivative(potential,q,v)
    tip = fem.form(ufl.split(q)[0][2]*ds)
    residual = shell.residual-work
    support = fem.Function(W)
    support.sub(0).interpolate(lambda x: np.broadcast_to([[0.],[0.],[1.]],x.shape))
    mask = np.zeros(support.x.array.size,bool)
    mask[locked[0]] = True
    support.x.array[~mask] = 0.
    support.x.scatter_forward()
    reaction = fem.form(ufl.action(residual,support))
    support_rotation = fem.Function(W)
    support_rotation.sub(1).interpolate(lambda x: np.broadcast_to([[0.],[1.],[0.]],x.shape))
    support_rotation.x.array[~mask] = 0.
    support_rotation.x.scatter_forward()
    root_moment = fem.form(ufl.action(residual,support_rotation))
    opts = {"snes_linesearch_type":"bt","snes_atol":1e-10,"snes_rtol":1e-10,
        "snes_max_it":40,"ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"}
    def total(form):
        return comm.allreduce(fem.assemble_scalar(form),op=MPI.SUM)
    rows, errors = [], []
    patches = []
    previous_d = previous_force = external = absolute_work = 0.
    extra_energy = fem.form(shell.auxiliary_energy+potential)
    area = shell.section.reference_field.owned_physical_weights()
    weights = .5*t*np.polynomial.legendre.leggauss(3)[1]
    travel_path = np.r_[np.linspace(0,.11,23)[1:],np.linspace(.11,-.09,41)[1:],
                        np.linspace(-.09,-.03,13)[1:]]
    for i,d in enumerate(travel_path,1):
        travel.value = d
        shell.solve_increment(work,[bc],time=float(i),dt=1.,options=opts)
        lower,ml,upper,mu = [total(form) for form in probes]
        if distributed:
            patches.append([total(form) for form in active_area])
        assert abs(total(reaction)+lower-upper)<1e-8
        # Clamp lies on the global Y axis: its force has no arm about Y.
        # At the tools the arm is the *current* face position, not X=1.
        np.testing.assert_allclose(total(root_moment),ml-mu,rtol=1e-4,atol=1e-8)
        rows.append((d,total(tip),lower,upper,mu-ml))
        force = lower-upper
        increment = .5*(force+previous_force)*(d-previous_d)
        external += increment
        absolute_work += abs(increment)
        previous_d,previous_force = d,force
        internal = total(extra_energy) + comm.allreduce(
            _owned_j2_section_work(shell.section,law,area,weights),op=MPI.SUM)
        errors.append(abs(external-internal))
    assert max(r[2] for r in rows)>1e-3 and max(r[3] for r in rows)>1e-3
    if distributed:
        # Each side must sweep multiple distinct, nonzero quadrature areas.
        for side_areas in np.asarray(patches).T:
            assert np.unique(np.round(side_areas[side_areas>0.], 10)).size >= 3
        record_property("active_reference_area_lower_upper", patches)
    else:
        assert max(r[2]*r[3] for r in rows)<1e-12
    assert max(rows[-1][2:4])<1e-9 and abs(rows[-1][1])>1e-4
    peak = max(np.max(layer.committed["equivalent_plastic_strain"].values,initial=0.)
               for layer in shell.section.layers)
    assert comm.allreduce(peak,op=MPI.MAX)>1e-4
    record_property("tool_travel_tip_lower_upper_moment",rows)
    record_property("max_work_gap_over_total_absolute_tool_work", max(errors)/absolute_work)
    assert max(errors)/absolute_work < .01


@pytest.mark.parametrize("local", [False, True])
def test_quad_rigid_rotation_preserves_five_elastic_layers(local):
    domain, W, _, _ = roof(3, flat=True, distorted=True, comm=MPI.COMM_WORLD,
                          operator=mitc4_operator)
    q = fem.Function(W)
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10.,
                                   hardening_modulus=100.)
    shell = FlatPlasticShellAssembly(q, law, thickness=.1, layers=5, local_gradients=local)
    angle = 1.9
    direction = np.array([1., 2., -1.])/np.sqrt(6.)
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec(angle*direction).as_matrix()
    q.sub(0).interpolate(lambda x: (rotation-np.eye(3))@x+np.array([[2.], [-3.], [.4]]))
    q.sub(1).interpolate(lambda x: np.broadcast_to(angle*direction[:, None], x.shape))
    q.x.scatter_forward()
    shell.refresh(time=1., dt=1.)
    trial = shell.section.transaction.trial
    np.testing.assert_allclose(trial["resultants"].values, 0., atol=1e-10)
    assert domain.comm.allreduce(fem.assemble_scalar(fem.form(shell.auxiliary_energy))) < 1e-20
    for layer in shell.section.layers:
        np.testing.assert_array_equal(layer.trial["equivalent_plastic_strain"].values, 0.)


def test_quad_moment_loaded_strip_unloading(tmp_path, record_property):
    _moment_strip(8, tmp_path, record_property, quad=True)


def _moment_strip(subdivisions, tmp_path, record_property, *, layers=5,local_gradients=False,
                  quad=False):
    from dolfinx import mesh
    comm = MPI.COMM_WORLD
    if quad:
        from agentfem import fields
        from agentfem.mesh import mapped_grid
        domain = mapped_grid(axes=(np.linspace(0., 1., subdivisions+1), [0., 1.]),
                             mapping=lambda xy: np.vstack((xy, 0*xy[0])),
                             cell_type="quadrilateral", comm=comm)
        W = fields.shell(domain).space
        v = ufl.TestFunction(W)
    else:
        domain, W, v, _ = roof(subdivisions, flat=True, comm=comm)
    q = fem.Function(W)
    zero = fem.Function(W)
    left = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0.))
    right = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 1.))
    dofs = list(fem.locate_dofs_topological(W, 1, left))
    for part, axis in ((0, 1), (1, 0), (1, 2)):
        _, ids = W.sub(part).sub(axis).collapse()
        dofs.extend(np.asarray(ids).ravel())
    bcs = [fem.dirichletbc(zero, np.unique(dofs).astype(np.int32))]
    tags = mesh.meshtags(domain, 1, np.sort(right), np.ones(len(right), np.int32))
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    E, t, Y = 1000., .1, 15.
    law = FiniteStrainJ2Logarithmic(young=E, poisson=0., yield_stress=Y, hardening_modulus=200.)
    assembly = FlatPlasticShellAssembly(q, law, thickness=t, layers=layers,local_gradients=local_gradients)
    load = fem.Constant(domain, 0.)
    work = -load*ufl.split(v)[1][1]*ds
    tip = fem.form(-ufl.split(q)[1][1]*ds)
    peak = 1.25*Y*t*t/6
    # Unit virtual rotation on the restrained left edge. Use the unmodified
    # residual: the Dirichlet-modified solver vector has no support reactions.
    lift = fem.Function(W)
    lift.sub(1).interpolate(lambda x: np.broadcast_to([[0.], [1.], [0.]], x.shape))
    left_dofs = fem.locate_dofs_topological(W, 1, left)
    keep = np.zeros(lift.x.array.size, bool)
    keep[left_dofs] = True
    lift.x.array[~keep] = 0.
    lift.x.scatter_forward()
    reaction = fem.form(ufl.action(assembly.residual-work, lift))
    aux = fem.form(assembly.auxiliary_energy)
    area = assembly.section.reference_field.owned_physical_weights()
    thickness_weights = .5*t*np.polynomial.legendre.leggauss(layers)[1]
    errors, reactions = [], []
    previous_tip = previous_load = external = 0.
    options = {"snes_linesearch_type": "bt", "snes_atol": 1e-10, "snes_rtol": 1e-10,
               "snes_max_it": 60, "ksp_type": "preonly", "pc_type": "lu",
               "pc_factor_mat_solver_type": "mumps"}
    values = []
    checkpoint = comm.bcast(str(tmp_path/"peak.json") if comm.rank == 0 else None, root=0)
    path = tuple(np.linspace(.1, 1., 10))+(.75, .5, .25, 0.)
    for i, factor in enumerate(path):
        load.value = peak*factor
        assembly.solve_increment(work, bcs, time=i+1., dt=1., options=options)
        values.append(comm.allreduce(fem.assemble_scalar(tip), op=MPI.SUM))
        moment = peak*factor
        external += .5*(moment+previous_load)*(values[-1]-previous_tip)
        previous_tip, previous_load = values[-1], moment
        energy = fem.assemble_scalar(aux)
        energy += _owned_j2_section_work(assembly.section,law,area,thickness_weights)
        errors.append(abs(external-comm.allreduce(energy, op=MPI.SUM)))
        reactions.append(abs(comm.allreduce(fem.assemble_scalar(reaction), op=MPI.SUM)-moment)/peak)
        if factor == 1.:
            assembly.save(checkpoint, path_identity="unit-strip-end-moment-v1")
    # Unit-width, unit-length cylindrical strip: elastic release M*L/(EI).
    recovery = peak/(E*t**3/12)
    assert values[-1] > 0
    assert values[9] > .3  # finite tip rotation, not a small-angle patch
    equivalent = max(np.max(layer.committed["equivalent_plastic_strain"].values, initial=0.)
                     for layer in assembly.section.layers)
    assert comm.allreduce(equivalent, op=MPI.MAX) > 1e-5
    record_property("loaded_unloaded_reference_recovery", [values[9], values[-1], recovery])
    energy_error = max(errors)/(peak*values[9]/2)
    record_property("energy_relative_error", energy_error)
    record_property("reaction_relative_error", max(reactions))
    assert energy_error < .01
    assert max(reactions) < 1e-6
    assert abs((values[9]-values[-1])/recovery-1) < .02, values
    expected = q.x.array.copy()
    history = assembly.section.snapshot()
    fresh = FlatPlasticShellAssembly(fem.Function(W), law, thickness=t, layers=layers,local_gradients=local_gradients)
    fresh.load(checkpoint, path_identity="unit-strip-end-moment-v1")
    assert fresh.accepted_time == 10.
    for i, factor in enumerate(path[10:], 10):
        load.value = peak*factor
        fresh.solve_increment(work, bcs, time=i+1., dt=1., options=options)
    np.testing.assert_allclose(fresh.state.x.array, expected, rtol=1e-9, atol=1e-10)
    for name, value in fresh.section.snapshot().items():
        np.testing.assert_allclose(value, history[name], rtol=1e-9, atol=1e-10)


def test_joint_tangent_reuses_graph_only_for_cell_terms(monkeypatch):
    from dolfinx import mesh
    from agentfem.backends import _serial_linear
    from agentfem.operators._coupled_shell_tool import _tangent_assembler

    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    space = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    scale = fem.Constant(domain, 1.)
    bulk = fem.form(u * v * ufl.dx)
    drift = fem.form(scale * u.dx(0) * v * ufl.dx)
    edge = fem.form(u * v * ufl.ds)
    terms = ((bulk, "mass"), (drift, "drift"))
    assemble = _tangent_assembler(terms)
    for value in (1., 0., -2., 1.):
        scale.value = value
        expected = _serial_linear._matrix(terms).toarray()
        actual = assemble().toarray()
        np.testing.assert_allclose(actual, expected, atol=1.e-15, rtol=1.e-13)
        if value:
            assert not np.allclose(actual, actual.T)

    mixed = (*terms, (edge, "boundary"))
    expected = _serial_linear._matrix(mixed).toarray()
    original = _serial_linear._matrix
    calls = []

    def fallback(forms):
        calls.append(forms)
        return original(forms)

    monkeypatch.setattr(_serial_linear, "_matrix", fallback)
    np.testing.assert_allclose(_tangent_assembler(mixed)().toarray(), expected)
    assert calls == [mixed]


def test_tool_ordering_never_overrides_requested_factor(monkeypatch):
    import dolfinx
    from scipy.sparse import csc_matrix, linalg
    from agentfem.backends._local_lu import solve_columns
    from agentfem.backends._compiled_forms import UnsupportedForm

    matrix = csc_matrix([[3., 1.], [-1., 2.]])
    rhs = np.eye(2)
    calls = []
    original = linalg.splu

    def record(*args, **kwargs):
        calls.append(kwargs["permc_spec"])
        return original(*args, **kwargs)

    monkeypatch.setattr(linalg, "splu", record)
    for spatial in (False, True):
        x = solve_columns(matrix, rhs, None, spatial=spatial)
        np.testing.assert_allclose(matrix @ x, rhs, atol=1.e-14)
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    with pytest.raises(UnsupportedForm):
        solve_columns(matrix, rhs, "unavailable", spatial=True)
    assert calls == ["COLAMD", "MMD_AT_PLUS_A"]
