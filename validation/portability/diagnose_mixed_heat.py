# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Separate the literal boundary data from the convergence of the interior scheme.

Only the literal first two levels count for the source check. Keep the cells,
material, volume source and observation points fixed in each paired solve.
"""

import json

import numpy as np

from agentfem.finite_volume import solve_mpfa
from validation.portability.verify_mpfa_heat import SQUARE, data, exact, metrics


def histories():
    records = []
    for level in range(5):
        points, cells, options = data(SQUARE, level)
        literal = options["boundary"]
        _, _, independent = data(SQUARE, level, literal=False)
        compatible = independent["boundary"]
        row = {"level": level, "cells": len(cells)}
        for tag, bc in (
            ("literal", literal),
            ("compatible", compatible),
            ("all_fixed", lambda x, n: ("temperature", exact(x), 0.0)),
        ):
            options["boundary"] = bc
            result = solve_mpfa(points, cells, **options)
            check = metrics(points, cells, result)
            row[tag] = {
                "L2": check["L2"],
                "defect": check["correction"],
                "peak": check["Linf"],
                "max_flux_jump": float(np.max(abs(result.subface_defect))),
            }
        records.append(row)
    return records


if __name__ == "__main__":
    print(json.dumps(histories(), allow_nan=False, indent=2))
