# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A failed concurrent trial cannot leak its pose, traction or material tangent."""
from threading import get_ident

import numpy as np
import pytest
from dolfinx import fem

from agentfem import boundary_models as bm
from test_explicit_plastic_shell import study
from test_spatial_shell_contact import blank, pair


def _stage():
    model, shell = blank("quadrilateral", study=study(), layers=7)
    for name, side, sign in (("die", "bottom", -1), ("punch", "top", 1)):
        xy = [(-2, -2), (4, -2), (4, 4), (-2, 4)]
        if sign > 0:
            xy.reverse()
        tool = bm.triangulated_rigid_surface(
            vertices=[(x, y, .1*sign) for x, y in xy], triangles=[(0, 1, 2), (0, 2, 3)])
        motion = bm.PrescribedRigidMotionSchedule.translation((.06, .08, -.02), end_time=2.)
        model.add_boundary_model(pair(.25).shell_surface(
            tool, side=side, name=name, rim="reject", motion=motion if sign > 0 else None))
    # Stretch the sheet beyond yield before the injected failure.
    velocity = fem.Function(shell.state.function_space)
    velocity.sub(0).sub(0).interpolate(lambda x: .5*x[0])
    return model.step(target=shell, density=1000., dt=.01, steps=12, initial_velocity=velocity)


def _same(a, b):
    assert a.summary() == b.summary()
    for key in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(a.state, key).x.array, getattr(b.state, key).x.array)
    for key, field in a.shell.section.transaction.committed.items():
        expected = b.shell.section.transaction.committed[key].values
        np.testing.assert_array_equal(field.values, expected)
        np.testing.assert_array_equal(a.shell.section.transaction.trial[key].values, expected)
    for left, right in zip(a._evaluate(), b._evaluate(), strict=True):
        np.testing.assert_array_equal(left, right)
    for name in a.contacts:
        for key, value in b.contact_samples(name).items():
            np.testing.assert_array_equal(a.contact_samples(name)[key], value)


@pytest.mark.parametrize("failure", ["contact", "forces"])
def test_failed_parallel_increment_recovers_accepted_section(tmp_path, monkeypatch, failure):
    _hill_surface = pytest.importorskip("agentfem._hill_surface")

    if not hasattr(_hill_surface, "_section_force_mask"):
        pytest.skip("requires native force-only extension")
    ref, step = _stage(), _stage()
    ref.solve(until=6, accepted=lambda *_: None)
    for layer in ref.shell.section.layers:
        assert layer.committed["equivalent_plastic_strain"].values.max() > 0
    owner = get_ident()
    calls = []
    with monkeypatch.context() as mp:
        original = _hill_surface._section_force_mask
        def record(*args):
            calls.append(1)
            return original(*args)
        mp.setattr(_hill_surface, "_section_force_mask", record)
        target = step.contacts["punch"].projector if failure == "contact" else step
        method = "evaluate" if failure == "contact" else "_evaluate"
        evaluate = getattr(target, method)
        def stop(*args):
            assert (get_ident() == owner) == (failure == "forces")
            if step.shell.accepted_increment == 6:
                raise RuntimeError("stop on seventh trial")
            return evaluate(*args)
        mp.setattr(target, method, stop)
        with pytest.raises(RuntimeError, match="seventh trial"):
            step.solve(workers=2)
    assert len(calls) >= 6
    _same(step, ref)
    path = tmp_path/"stage.json"
    step.save(path, path_identity="concurrent-shell")
    resumed = _stage()
    resumed.load(path, path_identity="concurrent-shell")
    resumed.solve(workers=2)
    ref.solve(accepted=lambda *_: None)
    _same(resumed, ref)
