# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Write and reopen the installed J2 Step in two independent processes."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
from agentfem import constitutive, solvers
from agentfem.backends import _cudss
import j2
import nonlinear_verification as reference


def capture(step):
    state = step.state
    return dict(
        U=step.solution.x.array.copy(),
        RF=step.reaction_field().x.array.copy(),
        S=state.stress.values.copy(),
        PE=state.plastic_strain.values.copy(),
        PEEQ=state.equivalent_plastic_strain.values.copy(),
        energy=np.array([e.internal_energy for e in step.energy_history]),
    )


def check(directory, device, stage, tabulated):
    cuda = device == "cuda"
    os.environ["AGENTFEM_J2_DEVICE"] = device
    step = j2.specimen()
    if tabulated:
        curve = constitutive.TabulatedIsotropicHardening(
            (0.0, 0.0004, 0.0015, 0.003), (200.0e6, 204.0e6, 215.0e6, 230.0e6)
        )
        step.material = constitutive.J2TabulatedIsotropicHardening(200.0e9, 0.3, curve)
    if cuda:
        step.solver_options = replace(
            step.solver_options, linear_solver=solvers.direct_solver(package=_cudss.PACKAGE)
        )
    prefix = directory / ("table" if tabulated else "linear")
    checkpoint = prefix.with_suffix(".npz")
    errors = {}

    def verify():
        i = len(step.accepted_increments)
        path = prefix.with_name(prefix.name + f"-{i}.npz")
        arrays = capture(step)
        if stage == "write":
            np.savez(path, **arrays)
        else:
            with np.load(path, allow_pickle=False) as ref:
                for name, a in arrays.items():
                    np.testing.assert_allclose(
                        a,
                        ref[name],
                        rtol=1e-11,
                        atol={"RF": 1e-7, "S": 1e-5, "energy": 1e-10}.get(name, 1e-15),
                    )
                    errors[name] = max(errors.get(name, 0.0), float(np.max(np.abs(a - ref[name]))))

    with _cudss.measure() as stats:
        if stage == "write":
            step.solve(until=5 / 8)
            reference.reject(step, "extension")
            step.save_checkpoint(checkpoint)
        else:
            step.load_checkpoint(checkpoint)
            assert stats["solves"] == 0 and stats["plans"] == 0
        assert step.accepted_load_factor == 5 / 8 and len(step.accepted_increments) == 5
        verify()
        for i in (6, 7, 8):
            step.solve(until=i / 8)
            verify()
        assert len(step.accepted_increments) == 8
    assert step.state.summary()["integration_device"] == device
    if cuda:
        assert step.summary()["equilibrium"]["algebra"] == _cudss.ALGEBRA
        assert stats["plans"] == stats["frees"] > 0 and stats["solves"] > 0
    return dict(
        stage=stage,
        device=device,
        max_abs=errors,
        plans=stats["plans"],
        solves=stats["solves"],
        frees=stats["frees"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["write", "read"])
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if args.stage == "write":
        args.directory.mkdir()
    data = {k: check(args.directory, args.device, args.stage, k == "table") for k in ("linear", "table")}
    (args.directory / (args.stage + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2))
