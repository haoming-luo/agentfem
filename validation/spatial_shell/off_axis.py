# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check full-sheet mirror, change of frame and release against the same evidence."""

import json
from pathlib import Path
from runpy import run_path
import numpy as np
from agentfem import amplitudes, results

CASE = run_path(str(Path(__file__).resolve().parents[2] / "examples/spatial_shell_press/case.py"))


def frozen_release(model, shell, draw, increment):
    options, policy = CASE["controls"](increment)
    release = model.stage("Release", inherit_model_boundaries=False)
    for name in draw.contacts:
        release.activate_load(draw.frozen_contact_load(name))
    return model.step(
        kind="nonlinear_static",
        target=shell,
        configuration=release,
        amplitude=amplitudes.ramp(1.0, 0.0),
        duration=1.0,
        incrementation=policy,
        solver_options=options,
    )


def press(*, mirror=False, rotate=False, increment=0.05, retract=True, **settings):
    model, shell = CASE["build"](eccentricity=-8.0 if mirror else 8.0, quarter_turn=rotate, **settings)
    draw = CASE["forming_step"](model, shell, increment)
    Q = np.diag([1.0, -1.0, 1.0]) if mirror else np.eye(3)
    if rotate:
        Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    xs = np.linspace(-60, 60, 61)
    paths = np.array([(x, y, 0.0) for y in (-16, 0, 16) for x in xs])

    def displacement():
        return results.sample_points(shell.displacement.collapse(), paths @ Q.T) @ Q

    history = []
    penetration = []

    def record(s, f):
        wrenches = [draw.contact_resultant(n) for n in draw.contacts]
        history.append([f] + [float(row.force[2]) for row in wrenches])
        for name in draw.contacts:
            data = draw.contact_samples(name)
            penetration.append(float(np.maximum(0.0, -data["gap"][~data["outside"]]).max(initial=0.0)))

    draw.solve(accepted=record)
    arr = np.asarray(history)
    peak = abs(arr[:, 1]).max()
    both = np.all(abs(arr[:, 1:]) > 0.01 * peak, axis=1)
    if np.convolve(both.astype(int), np.ones(3)).max() < 3 or peak < 1:
        raise AssertionError("Dual support was not sustained")
    sample = draw.contact_samples("punch")
    centre = np.average(sample["x"], axis=0, weights=sample["pressure"] * sample["weight"])
    work = draw.contact_work("punch")
    loads = [draw.contact_resultant(k) for k in draw.contacts]
    if work <= 0 or np.sign(centre[1]) != (-1 if mirror else 1) and not rotate:
        raise AssertionError("Check work and contact centroid")
    values = dict(
        peak=float(peak),
        work=work,
        centre=centre @ Q,
        displacement=displacement(),
        force=np.array([r.force for r in loads]) @ Q,
        moment=np.linalg.det(Q) * np.array([r.moment for r in loads]) @ Q,
    )
    if retract:
        draw.solve()
        for name in draw.contacts:
            np.testing.assert_allclose(draw.contact_resultant(name).force, 0.0, atol=1.0e-8)
    else:
        frozen_release(model, shell, draw, increment).solve()
    values["free"] = displacement()
    if np.linalg.norm(values["free"] - values["displacement"]) < 1e-3:
        raise AssertionError("Missing springback")
    summary = dict(
        release="trajectory" if retract else "frozen",
        peak=values["peak"],
        work=work,
        centre=centre.tolist(),
        force=values["force"].tolist(),
        max_penetration=max(penetration),
        simultaneous_frames=int(both.sum()),
        steps=len(arr),
        loaded_min=float(values["displacement"][:, 2].min()),
        free_min=float(values["free"][:, 2].min()),
    )
    if summary["max_penetration"] > 0.01:
        raise AssertionError(summary)
    print(json.dumps(summary), flush=True)
    return values


def compare(reference, row):
    return {
        k: float(np.linalg.norm(row[k] - v) / max(1.0e-12, np.linalg.norm(v))) for k, v in reference.items()
    }


if __name__ == "__main__":
    settings = dict(friction=0.12, subdivisions=40, stiffness=100000.0, increment=0.025)
    baseline = press(**settings)
    press(**settings, retract=False)
    for mode in ("mirror", "rotate"):
        errors = compare(baseline, press(**settings, **{mode: True}))
        print(json.dumps({mode: errors}), flush=True)
        if max(errors.values()) > 1.0e-3:
            raise AssertionError(errors)
