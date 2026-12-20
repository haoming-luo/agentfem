# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic only: compare the first plastic state of the existing square-cup model.

Run from the source checkout using an installed AgentFEM. No final shape or
full-draw assertion is made. The model, mesh, force and material come from the
original case. Keep its actual schedule through the first plastic station.
"""
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation" / "portability"))
from shell_verification import snapshot

SHELL_FIELDS = ("U", "UR", "F", "resultants", "tangent",
                *(f"layer_{i}_{field}" for i in range(5)
                  for field in ("equivalent_plastic_strain", "plastic_deformation_gradient")))


class FirstPlasticState(Exception):
    """Exit from the accepted callback; do not interrupt a trial state."""


def probe():
    from agentfem import amplitudes, solvers, steps

    case = ROOT / "examples" / "numisheet93_square_cup" / "case.py"
    model, shell = runpy.run_path(str(case))["build"]()
    evidence = {}
    for name, duration, initial, maximum in [("seat", 1., 1., 1.), ("draw", 15., .02, .18)]:
        policy = steps.automatic(initial=initial/duration, maximum=maximum/duration,
                                 minimum=1.e-7, max_cutbacks=18, max_increments=5000,
                                 slow_iterations=19, fast_iterations=10)
        step = model.step(kind="nonlinear_static", target=shell, amplitude=amplitudes.constant(1.),
                          duration=duration, incrementation=policy,
                          solver_options=solvers.NonlinearSolverOptions(atol=1.e-5, rtol=1.e-10, max_it=32))

        def observe(current, fraction):
            if name == "seat" and fraction < 1.:
                return
            state = snapshot(current)
            ep = [state[f"layer_{i}_equivalent_plastic_strain"].max() for i in range(5)]
            first = name == "draw" and "initial_time" not in evidence
            if name == "seat":
                assert max(ep) == 0.
                key = "seat"
            elif max(ep) > 1.e-7:
                key = "plastic"
            else:
                assert current.accepted_time < 4., "No plastic station inside diagnostic window."
                if not first:
                    return
                key = "initial"
            forces = np.array([step.contact_resultant(t).force for t in ("holder", "punch", "die")])
            assert abs(forces[0, 2] + 4150.) < .01 and abs(forces[:, 2].sum()) < 1.e-3
            print(key, current.accepted_time, forces[:, 2], max(ep), flush=True)
            for k, v in dict(forces=forces, time=[current.accepted_time], travel=[step.tool_travel],
                             **state).items():
                assert np.isfinite(v).all()
                evidence[f"{key}_{k}"] = v
            if key == "plastic":
                raise FirstPlasticState

        try:
            step.solve(accepted=observe)
        except FirstPlasticState:
            return evidence
    raise AssertionError("No accepted plastic station.")


def compare(a, b, *, required=None):
    if required is None:
        keys = ("time", "travel", "forces", *SHELL_FIELDS)
        required = tuple(f"{phase}_{key}" for phase in ("seat", "initial", "plastic") for key in keys)
    with np.load(a) as ref, np.load(b) as run:
        assert set(ref.files) == set(run.files) and set(required) <= set(ref.files)
        for key in ref.files:
            x, y = ref[key], run[key]
            assert x.shape == y.shape and x.size and np.isfinite(x).all() and np.isfinite(y).all()
            if key.endswith("_time"):
                np.testing.assert_array_equal(x, y)
            error = float(np.max(np.abs(x - y)))
            assert error <= 1.e-10 + 1.e-8*np.max(np.abs(x)), (key, error)
            print(key, error)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        if sys.argv[1] != "petsc":
            from verify_installed import guard
            guard(sys.argv[1])
        import agentfem
        assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        with Path(sys.argv[2]).open("xb") as stream:
            np.savez(stream, **probe())
