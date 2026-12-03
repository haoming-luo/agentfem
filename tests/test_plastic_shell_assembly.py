"""Global virtual-work differential with actual finite-plastic layer updates."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from agentfem.operators._plastic_shell import FlatPlasticShellAssembly
from test_linear_shell_foundation import roof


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


def test_two_face_plane_open_close_cycle():
    """Two rigid parallel planes: no force in clearance, only the closer face loads."""
    from agentfem.operators._finite_shell import shell_face_position

    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_WORLD)
    q, probe = fem.Function(W), fem.Function(W)
    axis = ufl.as_vector((0., 0., 1.))
    probe.sub(0).interpolate(lambda x: np.broadcast_to([[0.], [0.], [1.]], x.shape))
    probe.x.scatter_forward()
    reactions = []
    for side in (-1, 1):
        face = shell_face_position(q, axis, signed_offset=side*.05)
        gap = .06-side*face[2]
        potential = .5*1000*ufl.min_value(gap, 0.)**2*ufl.dx
        reactions.append(fem.form(ufl.derivative(potential, q, probe)))
    for shift, expected in ((0., (0., 0.)), (.02, (0., 10.)),
                            (0., (0., 0.)), (-.02, (-10., 0.)), (0., (0., 0.))):
        q.sub(0).interpolate(lambda x, shift=shift: np.broadcast_to([[0.], [0.], [shift]], x.shape))
        q.x.scatter_forward()
        values = [domain.comm.allreduce(fem.assemble_scalar(r), op=MPI.SUM) for r in reactions]
        np.testing.assert_allclose(values, expected, atol=1e-11)


def test_plastic_global_virtual_work_linearization():
    domain, W, _, _ = roof(3, flat=True, distorted=True, comm=MPI.COMM_WORLD)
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
    assembly.section.commit()
    assembly.accepted_time = .1
    path = comm.bcast(str(tmp_path/"joint.json") if comm.rank == 0 else None, root=0)
    assembly.save(path, path_identity="prescribed-patch")
    fresh = FlatPlasticShellAssembly(fem.Function(W), law, thickness=.02, layers=3)
    with pytest.raises(ValueError, match="identity"):
        fresh.load(path, path_identity="different-load-program")
    fresh.load(path, path_identity="prescribed-patch")
    assert fresh.accepted_time == .1
    np.testing.assert_allclose(q.x.array, fresh.state.x.array, atol=1e-13)
    for run in (assembly, fresh):
        run.state.x.array[:] *= .9
        run.state.x.scatter_forward()
        run.refresh(time=.2, dt=.1)
    for key in assembly.section.transaction.trial:
        np.testing.assert_allclose(assembly.section.transaction.trial[key].values,
                                   fresh.section.transaction.trial[key].values, atol=1e-12)


def test_rejected_global_increment_restores_fields_and_history():
    comm = MPI.COMM_WORLD
    _, W, v, _ = roof(3, flat=True, comm=comm)
    q = fem.Function(W)
    law = FiniteStrainJ2Logarithmic(young=1000., poisson=.3, yield_stress=5.,
                                   hardening_modulus=100.)
    assembly = FlatPlasticShellAssembly(q, law, thickness=.02, layers=3)
    old = assembly.section.snapshot()
    force = ufl.split(v)[0][0]*ufl.dx
    with pytest.raises(RuntimeError, match="increment rejected"):
        assembly.solve_increment(force, [], time=.1, dt=.1, options={"snes_max_it": 0})
    assert assembly.accepted_time == 0.
    assert not np.any(q.x.array)
    for key, value in old.items():
        np.testing.assert_array_equal(assembly.section.transaction.trial[key].values, value)
        np.testing.assert_array_equal(assembly.section.transaction.committed[key].values, value)


def test_moment_loaded_strip_unloading(tmp_path, record_property):
    _moment_strip(3, tmp_path, record_property)


def _moment_strip(subdivisions, tmp_path, record_property, *, layers=5):
    from dolfinx import mesh
    comm = MPI.COMM_WORLD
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
    assembly = FlatPlasticShellAssembly(q, law, thickness=t, layers=layers)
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
        F = assembly.section.transaction.committed["F"].owned_values
        for j, layer in enumerate(assembly.section.layers):
            old = layer.committed
            Fe = F[:, j] @ np.linalg.inv(old["plastic_deformation_gradient"].owned_values)
            logs = np.log(np.linalg.svd(Fe, compute_uv=False))
            density = law.shear_modulus*np.sum((logs-logs.mean(axis=1, keepdims=True))**2, axis=1)
            density += .5*law.bulk_modulus*logs.sum(axis=1)**2
            density += .5*law.hardening_modulus*old["equivalent_plastic_strain"].owned_values**2
            density += old["plastic_dissipation"].owned_values
            energy += thickness_weights[j]*np.dot(area, density)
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
    fresh = FlatPlasticShellAssembly(fem.Function(W), law, thickness=t, layers=layers)
    fresh.load(checkpoint, path_identity="unit-strip-end-moment-v1")
    assert fresh.accepted_time == 10.
    for i, factor in enumerate(path[10:], 10):
        load.value = peak*factor
        fresh.solve_increment(work, bcs, time=i+1., dt=1., options=options)
    np.testing.assert_allclose(fresh.state.x.array, expected, rtol=1e-9, atol=1e-10)
    for name, value in fresh.section.snapshot().items():
        np.testing.assert_allclose(value, history[name], rtol=1e-9, atol=1e-10)
