# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Axial two-cell strip. One free section driven by central differences."""
import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI
from agentfem import mesh, models, operators, studies
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic


def strip():
    grid = mesh.mapped_grid(axes=([0., .5, 1.], [0., 1.]),
                            mapping=lambda xy: np.vstack((xy, 0*xy[0])),
                            cell_type="quadrilateral", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid)
    model.material(FiniteStrainJ2Logarithmic(young=1000., poisson=0., yield_stress=15.,
                                            hardening_modulus=200.))
    shell = operators.plastic_shell(model, thickness=.1, layers=5)
    W = shell.state.function_space
    scalar, dofs = W.sub(0).sub(0).collapse()
    x = scalar.tabulate_dof_coordinates()[:, 0]
    groups = [np.asarray(dofs).ravel()[np.isclose(x, pos)] for pos in (.5, 1.)]
    return shell, *groups


def history(shell):
    return np.stack([layer.committed["equivalent_plastic_strain"].values.copy()
                     for layer in shell.section.layers])


def stretch(shell, middle, end, duration):
    # Reference density 1000. Two half-length cells share the centre pair.
    mass = 1000. * .1 / 2
    dt = .1
    x = shell.state.x.array
    R = fem.form(shell.residual)
    velocity = 0.
    work = force = 0.
    for n in range(1, round(duration/dt)+1):
        t = n*dt
        s = t/duration
        u = .03*s**3*(10-15*s+6*s*s)
        delta = u-x[end[0]]
        x[middle] += dt*velocity
        x[end] = u
        shell.refresh(time=t, dt=dt)
        residual = fem.assemble_vector(R)
        r = residual.array
        accel = -r[middle].sum()/mass
        shell._accept_current(t)
        work += .5*(force+r[end].sum())*delta
        force = r[end].sum()
        velocity += dt*accel
    kinetic = .5*mass*(velocity-.5*dt*accel)**2
    assert work > 0 and force > 0
    return float(kinetic/work), float(np.linalg.norm(r[middle])/force)


def equilibrate(shell, middle, end, *, travel=None):
    W = shell.state.function_space
    fixed = np.setdiff1d(np.arange(shell.state.x.array.size), np.r_[middle, end])
    bc = fem.dirichletbc(fem.Function(W), fixed.astype(np.int32))
    bcs = [bc]
    if travel is not None:
        target = fem.Function(W)
        target.x.array[end] = travel
        bcs.append(fem.dirichletbc(target, np.sort(end).astype(np.int32)))
    opts = {"snes_atol": 1.e-11, "snes_rtol": 1.e-11, "ksp_type": "preonly", "pc_type": "lu"}
    work = fem.Constant(W.mesh, 0.) * ufl.split(ufl.TestFunction(W))[0][0] * ufl.dx
    shell.solve_increment(work, bcs, time=shell.accepted_time+1., dt=1., options=opts)
    return float(shell.state.x.array[end].mean())


def test_explicit_stretch_to_static_release(tmp_path, record_property):
    # Compare the slow transient against a separate displacement-controlled
    # equilibrium path. Rate-independent J2; no contact or imposed rotations.
    control, mid, right = strip()
    # Refine the quasi-static path too: a coarse return map has its own
    # plastic integration error, independent of the transient's inertia.
    for u in np.linspace(0., .03, 121)[1:]:
        equilibrate(control, mid, right, travel=u)
    reference = equilibrate(control, mid, right)
    record_property("static_residual_extension", reference)
    assert reference > .005
    errors = []
    for duration in (2., 30., 60.):
        src, mid, end = strip()
        kinetic_ratio, imbalance = stretch(src, mid, end, duration)
        record_property(f"transfer_{int(duration)}", [kinetic_ratio, imbalance])
        # End velocity of the imposed ramp is zero, not necessarily the
        # velocity of the free section. Never just discard a dynamic state.
        ready = kinetic_ratio < 1.e-4 and imbalance < 1.e-3
        if duration == 2.:
            assert not ready
            continue
        assert ready
        path = tmp_path/f"stretch-{int(duration)}.json"
        identity = f"unit-membrane:quintic:{duration}"
        src.save(path, path_identity=identity)
        dst, centre, right = strip()
        dst.load(path, path_identity=identity)
        assert dst.accepted_time == duration
        np.testing.assert_array_equal(src.state.x.array, dst.state.x.array)
        snap = src.section.snapshot()
        restored = dst.section.snapshot()
        assert restored.keys() == snap.keys()
        for name, value in snap.items():
            np.testing.assert_array_equal(restored[name], value)
        released = equilibrate(dst, centre, right)
        np.testing.assert_allclose(history(dst), history(control), rtol=.01, atol=1e-9)
        errors.append(abs(released/reference-1))
    record_property("relative_release_errors", errors)
    assert errors[1] < errors[0] < .01
