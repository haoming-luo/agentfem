# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Time refinement, restart and a separate mesh probe for the public press."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import numpy as np

build = run_path(str(Path(__file__).resolve().parents[2] / "examples/explicit_shell_press/case.py"))["build"]


def run(steps, grid=4, *, checkpoint=None):
    step = build(steps=steps, n=grid)
    rows = []

    def observe(sheet, fraction):
        if sheet.accepted_increment % (steps // 400) == 0:
            rows.append(np.concatenate([step.contact_resultant(k).force for k in ("punch", "die")]))

    if checkpoint is not None:
        step.solve(until=steps // 2, accepted=observe)
        step.save(checkpoint, path_identity="press-v1")
        step = build(steps=steps, n=grid)
        step.load(checkpoint, path_identity="press-v1")
    step.solve(accepted=observe)
    en = step.energy
    residual = abs((en["kinetic"] - en["initial_kinetic"] + en["internal_work"]
                    - en["external_work"]) / en["external_work"])
    peeq = np.stack([layer.committed["equivalent_plastic_strain"].values
                     for layer in step.shell.section.layers])
    history = dict(forces=np.array(rows), peeq=peeq, motion=step.shell.state.x.array.copy(),
                   velocity=step.state.v.x.array.copy(), acceleration=step.state.a.x.array.copy(),
                   displacement=step.shell.displacement.collapse().x.array.copy())
    for k in ("punch", "die"):
        samples = step.contact_samples(k)
        history[k] = samples["elastic_slip"]
        history[k + "_loss"] = samples["dissipation"]
        assert samples["dissipation"].max() > 0.
    assert peeq.max() > 0. and history["forces"][:, 2].min() < 0.
    assert history["forces"][:, 5].max() > 0.
    print(steps, grid, "peak PEEQ", peeq.max(), "relative work defect", residual,
          "upper/lower extrema", history["forces"][:, 2].min(), history["forces"][:, 5].max(),
          flush=True)
    return history, residual


def check():
    coarse, error = run(400)
    with TemporaryDirectory() as root:
        resumed, replay = run(400, checkpoint=Path(root) / "press.json")
    for key, values in coarse.items():
        np.testing.assert_array_equal(resumed[key], values, err_msg=key)
    assert error == replay
    fine, refined = run(800)
    assert refined < error < .001
    for key, section, limit in (("displacement", slice(None), .01),
                                ("forces", slice(3), .03), ("forces", slice(3, 6), .03)):
        a, b = coarse[key][..., section], fine[key][..., section]
        change = np.linalg.norm(a-b) / np.linalg.norm(b)
        print(key, section, "relative L2", change, flush=True)
        assert change < limit
    run(800, grid=8)  # Sensitivity only; no claim of mesh convergence.


if __name__ == "__main__":
    check()
