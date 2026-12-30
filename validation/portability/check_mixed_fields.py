# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare all owned mixed DOFs by coordinates, not by partition or storage order."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_installed import guard
from verify_mixed_patches import plane_model


def measure():
    from mpi4py import MPI
    from agentfem import operators, problems, results

    comm = MPI.COMM_WORLD
    fields = {}
    for degree in (1, 2):
        for nu in (.485, .4999, .499999):
            model, u, pair, mat, *_ = plane_model(nu, 10, degree=degree, alternate=True)
            k = operators.mixed_elastic_stiffness(pair, mat, study=model.study)
            result = problems.linear_system(k, model.external_force(u), unknown=pair,
                                             constraints=model.constraints).solve_result()
            for key in ("U", "P"):
                xy, values = results.nodal_values(result.field(key))
                rows = comm.gather(np.column_stack((xy, values)), root=0)
                if comm.rank == 0:
                    nodes = np.concatenate(rows)
                    coords = nodes[:, :2].round(9)
                    expected = (10 * (degree if key == "U" else 1) + 1)**2
                    if not len(nodes) == len(np.unique(coords, axis=0)) == expected:
                        raise AssertionError(f"{key}: missing or duplicate nodes")
                    if not np.isfinite(nodes).all():
                        raise AssertionError(f"{key}: nonfinite field")
                    fields[f"{key}_{degree}_{nu}"] = nodes[np.lexsort(coords.T)]
    return fields


def compare(fields, reference):
    if set(fields) != set(reference):
        raise AssertionError("Different field selection")
    delta = {}
    for key, rows in fields.items():
        expected = reference[key]
        atol = 1.e-13 if key.startswith("U_") else .01
        np.testing.assert_allclose(rows[:, :2], expected[:, :2], rtol=0., atol=1.e-10)
        np.testing.assert_allclose(rows[:, 2:], expected[:, 2:], rtol=0., atol=atol)
        delta[key] = float(abs(rows[:, 2:] - expected[:, 2:]).max())
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("petsc", "windows", "emulate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.route != "petsc":
        guard(args.route)
    fields = measure()
    if fields:
        if args.reference:
            with np.load(args.reference) as ref:
                print(json.dumps(compare(fields, ref), allow_nan=False))
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **fields)
