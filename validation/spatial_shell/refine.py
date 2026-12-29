# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Change one input at a time. Report unresolved convergence explicitly."""

import json
from off_axis import press, compare


def run():
    options = dict(increment=0.025, subdivisions=40, stiffness=100000.0, refinement=1, friction=0.12)
    reference = press(**options)
    missed = []
    for key, sequence in dict(
        subdivisions=[80], increment=[0.0125], stiffness=[200000.0], refinement=[2, 3]
    ).items():
        previous = reference
        for value in sequence:
            current = press(**{**options, key: value})
            errors = compare(previous, current)
            print(json.dumps(dict(change=key, value=value, errors=errors)), flush=True)
            previous = current
        if max(errors[k] for k in ("peak", "work", "free")) > 0.03:
            missed.append(key)
    if missed:
        raise RuntimeError(f"Not converged: {missed}")


if __name__ == "__main__":
    run()
