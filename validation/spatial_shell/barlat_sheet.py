# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent direction and biaxial predictions. No cup response enters identification."""

import json
import numpy as np

from agentfem.constitutive import BarlatLianPlasticity, Hill48Plasticity

# NUMISHEET 2008 FOMM, Tables 4 and 6. Tensile and hydraulic bulge tests.
# https://users.utcluj.ro/~banabic/documents/researchfields/NUMISHEET%202008_1.pdf
# material, r0/r45/r90, m, Y0 (MPa), independent Y45/Y90/Yb (MPa)
SHEETS = (
    ("DC04", (1.83, 1.39, 2.11), 6, 151.0, (166.0, 163.0, 192.0)),
    ("Ac121-T4", (0.65, 0.40, 0.77), 8, 126.0, (122.0, 121.0, 137.0)),
)


def compare():
    report = {}
    for name, (r0, r45, r90), m, y0, held_out in SHEETS:
        # Only the initial locus is probed; the elastic constants and the
        # post-yield table slope do not enter the yield stress ratios.
        table = dict(
            young=200000.0,
            poisson=0.3,
            plastic_strain=(0.0, 1.0),
            yield_stress=(y0, y0),
        )
        r = dict(r0=r0, r45=r45, r90=r90)
        law = BarlatLianPlasticity(**table, exponent=m, **r)
        hill = Hill48Plasticity(
            **table, ratios=Hill48Plasticity.ratios_from_lankford(**r)
        )
        loads = [np.full((2, 2), 0.5), np.diag([0.0, 1.0]), np.eye(2)]
        report[name] = {}
        for label, tensor, measured in zip(
            ("45deg", "90deg", "biaxial"), loads, held_out, strict=True
        ):
            predicted = y0 / law.equivalent_stress(tensor)
            hill_q, _ = hill.law.response(np.pad(tensor, (0, 1)))
            report[name][label] = dict(
                hill48_MPa=y0 / hill_q,
                measured_MPa=measured,
                predicted_MPa=predicted,
                relative_error=predicted / measured - 1.0,
            )
    return report


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
