# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Recover an off-axis punch trajectory from measured loads, N and mm."""

import json
import numpy as np

from agentfem import amplitudes, interactions, steps
from off_axis import CASE


def press(control=None):
    model, shell = CASE["build"](stroke=0.4, stiffness=2000.0, punch_control=control)
    options, _ = CASE["controls"](0.25)
    draw = model.step(
        kind="nonlinear_static",
        target=shell,
        amplitude=amplitudes.constant(1.0),
        duration=1.0,
        incrementation=steps.fixed(4),
        solver_options=options,
    )
    history = []

    def record(state, fraction):
        forces = [-draw.contact_resultant(name).force[2] for name in ("punch", "left", "right")]
        travel = 0.4 * fraction if control is None else draw.tool_travel
        history.append([travel, *forces, draw.contact_work("punch")])

    draw.solve(accepted=record)
    return np.array(history), shell.displacement.collapse().x.array.copy()


def compare():
    direct, u = press()
    loads = direct[:, 1]
    assert np.all(np.diff(np.r_[0.0, loads]) > 0.0)
    target = amplitudes.tabular(np.linspace(0.0, 1.0, 5).tolist(), [0.0, *loads])
    control = interactions.ForceControlledTranslation(
        direction=(0.0, 0.0, -1.0),
        target=target,
        travel_bounds=(0.0, 0.5),
        initial_travel=0.09,
        force_atol=1.0e-6,
    )
    inverse, v = press(control)
    error = np.abs(inverse - direct).max(axis=0)
    print(
        json.dumps(
            dict(
                prescribed=direct.tolist(),
                recovered=inverse.tolist(),
                max_error=error.tolist(),
                displacement_error_mm=float(abs(u - v).max()),
            )
        )
    )
    np.testing.assert_allclose(inverse[:, 0], direct[:, 0], atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(inverse[:, 1:4], direct[:, 1:4], atol=1.0e-5, rtol=0.0)
    np.testing.assert_allclose(inverse[:, 4], direct[:, 4], atol=1.0e-5, rtol=0.0)
    np.testing.assert_allclose(u, v, atol=1.0e-6, rtol=0.0)


if __name__ == "__main__":
    compare()
