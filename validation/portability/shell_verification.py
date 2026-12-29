# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Installed finite-rotation and spatial-tool gates, independent of forming projects."""
from pathlib import Path
import sys
import tempfile

import numpy as np


def sheet(kind, *, bending):
    from agentfem import constitutive, mesh, models, operators, studies

    domain = mesh.mapped_grid(axes=(np.linspace(0., 1., 9 if bending else 2),
                                    [0., 1. if bending else 2.]),
                              cell_type=kind, mapping=lambda xy: np.vstack((xy, 0.*xy[0])))
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    law = (constitutive.FiniteStrainJ2Logarithmic(
        young=1000., poisson=0., yield_stress=15., hardening_modulus=200.)
        if bending else constitutive.Hill48Plasticity(
            young=1000., poisson=.3, plastic_strain=(0., 1.),
            yield_stress=(20., 220.), ratios=(1.,)*6))
    model.material(law)
    shell = operators.plastic_shell(model, thickness=.1 if bending else .2, layers=5)
    return model, shell


def stage(model, shell, count, amplitude, *, max_it=40):
    from agentfem import steps, solvers
    return model.step(kind="nonlinear_static", target=shell, duration=float(count),
                      amplitude=amplitude, incrementation=steps.fixed(count),
                      solver_options=solvers.NonlinearSolverOptions(
                          atol=1.e-10, rtol=1.e-10, max_it=max_it))


def snapshot(shell):
    return dict(U=shell.displacement.collapse().x.array.copy(),
                UR=shell.rotation.collapse().x.array.copy(),
                **{k: v.copy() for k, v in shell.section.snapshot().items()})


def same(a, b, *, exact=False):
    assert a.keys() == b.keys()
    for name in a:
        if exact:
            np.testing.assert_array_equal(a[name], b[name])
        else:
            np.testing.assert_allclose(a[name], b[name], rtol=1.e-9, atol=1.e-10, err_msg=name)


def bend(kind, root):
    from agentfem import amplitudes, loads, mesh
    from agentfem.diagnostics import ComputationalFailure
    peak = 1.25 * 15. * .1**2 / 6.

    def setup():
        model, shell = sheet(kind, bending=True)
        for field in (shell.displacement, shell.rotation):
            model.fix(field, on=mesh.plane("x", 0.), components=("x", "y", "z"))
        model.fix(shell.displacement, on=mesh.everywhere(), components="y")
        model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "z"))
        edge = mesh.face(model.domain, axis="x", value=1., name="end")
        model.load(loads.shell_edge_moment((0., -peak, 0.), on=edge))
        return model, shell

    model, shell = setup()
    loading = amplitudes.ramp(0., 1.)
    initial = snapshot(shell)
    try:
        stage(model, shell, 1, loading, max_it=1).solve()
    except ComputationalFailure as error:
        assert error.as_dict()["code"] == "AF-SHELL-NONLINEAR-DIVERGENCE"
    else:
        raise AssertionError("Single nonlinear correction cannot equilibrate this load")
    same(initial, snapshot(shell), exact=True)
    assert shell.accepted_time == 0.
    stage(model, shell, 10, loading).solve()
    loaded = snapshot(shell)
    assert max(loaded[f"layer_{i}_equivalent_plastic_strain"].max() for i in range(5)) > 1.e-5
    path = root / "peak.json"
    shell.save(path, path_identity="bending")
    release = amplitudes.ramp(1., 0.)
    stage(model, shell, 4, release).solve()
    free = snapshot(shell)
    fresh, restored = setup()
    restored.load(path, path_identity="bending")
    same(loaded, snapshot(restored))
    stage(fresh, restored, 4, release).solve()
    same(free, snapshot(restored))
    # Constant moment, unit width and length: elastic release = M L / EI.
    peak_rotation, springback = (-s["UR"].reshape(-1, 3)[:, 1].min() for s in (loaded, free))
    expected = peak / (1000.*.1**3/12.)
    assert peak_rotation > .3 and springback > 0.
    assert abs((peak_rotation-springback)/expected - 1.) < .02
    return {phase+"_"+key: value for phase, data in (("peak", loaded), ("free", free))
            for key, value in data.items()}


def press(kind, root):
    from agentfem import amplitudes, boundary_models as bm, interactions, mesh

    def setup():
        model, shell = sheet(kind, bending=False)
        model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
        model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
        normal = bm.frictionless_penalty_contact_law(1000.)
        lower = interactions.ContactProperty(normal=normal)
        upper = interactions.ContactProperty(normal=normal, friction=bm.penalty_coulomb_friction_law(.25, 100.))
        die = bm.rigid_plane(point=(0., 0., -.1), normal=(0., 0., 1.))
        punch = bm.triangulated_rigid_surface(
            vertices=[(-2, -2, .1), (-2, 4, .1), (4, 4, .1), (4, -2, .1)],
            triangles=[(0, 1, 2), (0, 2, 3)])
        motion = bm.PrescribedRigidMotionSchedule.translation((.06, .08, -.02), end_time=2.)
        model.add_boundary_model(lower.shell_surface(die, side="bottom", name="die"))
        model.add_boundary_model(upper.shell_surface(punch, name="punch", side="top", rim="reject", motion=motion))
        return shell, stage(model, shell, 1, amplitudes.constant(1.))

    shell, step = setup()
    step.solve()
    path = root / "slide.json"
    shell.save(path, path_identity="biaxial-slide")
    step.solve()
    other, resumed = setup()
    other.load(path, path_identity="biaxial-slide")
    resumed.solve()
    same(snapshot(shell), snapshot(other))
    same(step.contact_samples("punch"), resumed.contact_samples("punch"))
    assert np.all(step.contact_samples("punch")["dissipation"] > 0.)
    # Area 2, half the approach per interface. At sliding the shear vector
    # follows the 3:4 translation; the current top face is at z=.09.
    load = step.contact_resultant("punch")
    np.testing.assert_allclose(load.force, (3., 4., -20.), atol=1.e-8, rtol=0)
    np.testing.assert_allclose(load.moment, np.cross((.5, 1., .09), (3., 4., -20.)), atol=1.e-8, rtol=0)
    np.testing.assert_allclose(step.contact_resultant("die").force, (0., 0., 20.), atol=1.e-8, rtol=0)
    work = step.contact_work("punch")
    np.testing.assert_allclose([work, resumed.contact_work("punch")], .45, atol=1.e-10, rtol=0)
    return dict(force=load.force, moment=load.moment, work=work, **step.contact_samples("punch"))


def coordinated(kind, root):
    """Three reference patches; one free tool position, two imposed poses."""
    from agentfem import amplitudes, boundary_models as bm, interactions, mesh, steps, solvers
    from agentfem.diagnostics import ComputationalFailure

    def setup(limit):
        model, shell = sheet(kind, bending=False)
        model.fix(shell.displacement, on=mesh.everywhere(), components=("x", "y"))
        model.fix(shell.rotation, on=mesh.everywhere(), components=("x", "y", "z"))
        law = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(1000.))
        top = bm.rigid_plane(point=(0., 0., .1), normal=(0., 0., -1.))
        base = bm.rigid_plane(point=(0., 0., -.1), normal=(0., 0., 1.))
        ramp = amplitudes.tabular([0., 1., 2.], [0., 10., 20.])
        control = interactions.ForceControlledTranslation((0., 0., -1.), ramp, (0., limit), .006, 1.e-8)
        drive = bm.PrescribedRigidMotionSchedule.translation((0., 0., -.018), end_time=2.)
        model.add_boundary_model(law.shell_surface(top, side="top", name="holder", force_control=control))
        model.add_boundary_model(law.shell_surface(top, side="top", name="punch", motion=drive))
        model.add_boundary_model(law.shell_surface(base, side="bottom", name="die"))
        shell.guess_translation(component="z", value=-.003)
        step = model.step(kind="nonlinear_static", target=shell, duration=1.,
                          amplitude=amplitudes.constant(1.),
                          incrementation=steps.automatic(initial=.5, maximum=.5, minimum=.125, max_cutbacks=2),
                          solver_options=solvers.NonlinearSolverOptions(atol=1.e-9, max_it=20))
        return shell, step

    limited, blocked = setup(.0121)
    blocked.solve()
    before = snapshot(limited)
    samples = blocked.contact_samples("holder")
    try:
        blocked.solve()
    except ComputationalFailure:
        assert limited.accepted_time == 1. and abs(blocked.tool_travel-.012) < 1.e-10
        same(before, snapshot(limited), exact=True)
        same(samples, blocked.contact_samples("holder"), exact=True)
    else:
        raise AssertionError("Holder cannot reach target inside the specified travel bounds")

    shell, step = setup(.05)
    step.solve()
    path = root / "holder.json"
    shell.save(path, path_identity="joint")
    other, resumed = setup(.05)
    other.load(path, path_identity="joint")
    for current in (step, resumed):
        current.solve()
        # Unit width x length 2: 2k*z = 20 + 2k*(.018-z).
        assert abs(current.tool_travel-.024) < 1.e-10
        forces = [current.contact_resultant(n).force[2] for n in ("holder", "punch", "die")]
        np.testing.assert_allclose(forces, (-20., -8., 28.), atol=1.e-7, rtol=0.)
    same(snapshot(shell), snapshot(other))
    return dict(forces=forces, travel=step.tool_travel, **snapshot(shell))


def verify(mode, destination):
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    import agentfem
    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    for kind in ("triangle", "quadrilateral"):
        for probe in (press, coordinated, bend):
            with tempfile.TemporaryDirectory() as tmp:
                print(kind, probe.__name__, flush=True)
                values = probe(kind, Path(tmp))
                assert all(np.isfinite(x).all() for x in values.values())
                np.savez(destination / f"{kind}_{probe.__name__}.npz", **values)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    verify(sys.argv[1], Path(sys.argv[2]))
