# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Time refinement, restart and a separate mesh probe for the public press."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import numpy as np

build = run_path(str(Path(__file__).resolve().parents[2] / "examples/explicit_shell_press/case.py"))["build"]


def run(steps, grid=4, *, checkpoint=None, workers=1, **physics):
    step = build(steps=steps, n=grid, **physics)
    rows = []
    stations = []

    def observe(sheet, fraction):
        if sheet.accepted_increment % (steps // 400) == 0:
            rows.append(np.concatenate([step.contact_resultant(k).force for k in ("punch", "die")]))
        if 20 * sheet.accepted_increment in (9 * steps, 13 * steps, 20 * steps):
            screen = step.recheck_stability()
            assert step.dt <= screen.selected
            # Reversal, lift and release, on the accepted physical clock.
            energy = step.energy
            stations.append([sheet.accepted_time, screen.selected,
                             step.contact_work("punch"), step.contact_work("die"),
                             energy["kinetic"], energy["internal_work"], energy["external_work"]])

    if checkpoint is not None:
        step.solve(until=steps // 2, accepted=observe, workers=workers)
        step.save(checkpoint, path_identity="press-v1")
        step = build(steps=steps, n=grid, **physics)
        step.load(checkpoint, path_identity="press-v1")
    step.solve(accepted=observe, workers=workers)
    assert len(stations) == 3
    en = step.energy
    residual = abs((en["kinetic"] - en["initial_kinetic"] + en["internal_work"]
                    - en["external_work"]) / en["external_work"])
    peeq = np.stack([layer.committed["equivalent_plastic_strain"].values
                     for layer in step.shell.section.layers])
    history = dict(forces=np.array(rows), peeq=peeq, stations=np.array(stations),
                   motion=step.shell.state.x.array.copy(),
                   velocity=step.state.v.x.array.copy(), acceleration=step.state.a.x.array.copy(),
                   displacement=step.shell.displacement.collapse().x.array.copy())
    for k in ("punch", "die"):
        samples = step.contact_samples(k)
        history[k] = samples["elastic_slip"]
        history[k + "_loss"] = samples["dissipation"]
        assert samples["dissipation"].max() > 0.
    assert peeq.max() > 0. and history["forces"][:, 2].min() < 0.
    assert history["forces"][:, 5].max() > 0.
    print(steps, grid, physics, "peak PEEQ", peeq.max(), "relative work defect", residual,
          "upper/lower extrema", history["forces"][:, 2].min(), history["forces"][:, 5].max(),
          flush=True)
    return history, residual


def check():
    coarse, error = run(400)
    with TemporaryDirectory() as root:
        resumed, replay = run(400, checkpoint=Path(root) / "press.json", workers=2)
    for key, values in coarse.items():
        np.testing.assert_array_equal(resumed[key], values, err_msg=key)
    assert error == replay
    fine, refined = run(800)
    np.testing.assert_array_equal(coarse["stations"][:, 0], fine["stations"][:, 0])
    print("tool work at reversal, lift and release", fine["stations"][:, 2], flush=True)
    np.testing.assert_array_equal(fine["stations"][:, 3], 0.)
    np.testing.assert_allclose(coarse["stations"][:, 2], fine["stations"][:, 2], rtol=.01, atol=1.e-9)
    assert refined < error < .001
    for key, section, limit in (("displacement", slice(None), .01),
                                ("forces", slice(3), .03), ("forces", slice(3, 6), .03)):
        a, b = coarse[key][..., section], fine[key][..., section]
        change = np.linalg.norm(a-b) / np.linalg.norm(b)
        print(key, section, "relative L2", change, flush=True)
        assert change < limit
    run(800, grid=8)  # Sensitivity only; no claim of mesh convergence.

    # Change only one physical or integration assumption at a time. Doubling
    # duration and count preserves dt, not the force or deformation history.
    for options in (dict(duration=8.e-6), dict(contact_degree=8),
                    dict(contact_degree=16), dict(thickness_mode="isochoric")):
        probe, imbalance = run(800, **options)
        assert imbalance < .001
        assert np.isfinite(probe["motion"]).all()
        assert probe["stations"][-1, 0] == options.get("duration", 4.e-6)
        assert len(probe["peeq"]) == len(fine["peeq"])


if __name__ == "__main__":
    check()
