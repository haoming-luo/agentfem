# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

import agentfem
from agentfem import amplitudes, boundary_models as bm, interactions, procedures, project, results, solvers, steps


def test_properties_bind_legacy_assets_without_copying_history():
    assert "interactions" in agentfem.public_api("advanced")
    normal = bm.ExponentialPressureOverclosure(clearance=.39, pressure_at_touch=5.)
    friction = bm.penalty_coulomb_friction_law(coefficient=.144, tangential_penalty=20.)
    prop = interactions.ContactProperty(normal=normal, friction=friction)
    binding = interactions.ShellContact(property=prop, plane="zx", signed_offset=0., track_work=True)
    plane = bm.rigid_plane(point=(0., 0.), normal=(0., 1.))
    motion = bm.PrescribedRigidMotionSchedule.translation((0., -.2), end_time=1.)
    legacy = bm.ShellProfileContact.from_profile(
        plane, axes=(2, 0), law=normal, signed_offset=0., name="top",
        motion=motion, friction=friction, track_work=True)
    current = binding.tool(plane, name="top", motion=motion)
    assert current.summary() == legacy.summary()
    assert binding.tool(plane, name="bottom").body.motion_schedule is None
    control = bm.ForceControlledTranslation((0., -1.), 10., (0., 1.), .1, 1.e-5)
    with pytest.raises(ValueError, match="not both"):
        binding.tool(plane, motion=motion, force_control=control)
    for axes in ("xx", "x", "xyz", "ax"):
        with pytest.raises(ValueError, match="axes"):
            interactions.ShellContact(property=prop, plane=axes, signed_offset=0.)


def test_rigid_pair_keeps_identity_and_provider_restrictions():
    from dolfinx import mesh
    from mpi4py import MPI
    from agentfem import mesh as am
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    boundary = am.face(domain, axis="x", value=0., name="left")
    body = bm.rigid_body(bm.rigid_plane(point=(0., 0.), normal=(1., 0.)))
    old = bm.rigid_contact_pair(boundary, body, penalty=20., name="wall")
    prop = interactions.ContactProperty(normal=old.law)
    assert prop.rigid_pair(boundary, body, name="wall").scientific_identity == old.scientific_identity
    shell_only = interactions.ContactProperty(normal=bm.ExponentialPressureOverclosure(
        clearance=.1, pressure_at_touch=5.))
    with pytest.raises(TypeError, match="FrictionlessPenalty"):
        shell_only.rigid_pair(boundary, body, name="wall")


def test_static_plan_does_not_leak_overrides():
    options = solvers.NonlinearSolverOptions(max_it=25)
    base = amplitudes.constant(1.)
    plan = procedures.NonlinearStaticPlan(SimpleNamespace(step=dict), object(), options, base)
    unload = amplitudes.ramp(1., 0.)
    stage = SimpleNamespace(name="release")
    adaptive = steps.automatic(initial=.1, maximum=.1, minimum=.01)
    call = plan.step(stage, adaptive, duration=2., amplitude=unload, max_it=80)
    assert call["solver_options"].max_it == 80 and call["amplitude"] is unload
    assert call["incrementation"] is adaptive and call["duration"] == 2.
    assert call["configuration"] is stage and call["target"] is plan.target
    other = plan.step(stage, steps.fixed(2), duration=1.)
    assert other["solver_options"] is options and options.max_it == 25
    assert other["amplitude"] is base
    with pytest.raises(ValueError):
        plan.step(stage, steps.fixed(1), duration=1., max_it=0)


def test_resultant_and_station_cli(tmp_path, monkeypatch):
    wrench = results.ForceMomentResultant(np.array([3., -7.]), 0., np.zeros(2), 1., "test")
    assert wrench.force_component("y") == -7.
    with pytest.raises(ValueError):
        wrench.force_component("z")
    monkeypatch.setattr(project, "current_run", lambda project_root: project_root)
    path = tmp_path / "case.py"
    assert project.station_run(path, unit="mm", argv=[]) == (tmp_path, None, None)
    args = ["--until", ".125", "--resume", str(tmp_path)]
    assert project.station_run(path, unit="mm", argv=args) == (tmp_path, .125, tmp_path)
    with pytest.raises(SystemExit):
        project.station_run(path, unit="s", argv=["--until", "nan"])


@pytest.mark.parametrize("entry", ["interactions.ContactProperty", "interactions.ShellContact",
                                   "procedures.NonlinearStaticPlan", "project.station_run"])
def test_installed_callable_inventory(entry):
    from agentfem._api_discovery import callable_record
    assert callable_record(entry)["case_executed"] is False
