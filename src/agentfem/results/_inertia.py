# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Mass diagnostics shared by result publication and accepted journal review."""
import numpy as np


def scaled_energy_history(rows):
    """Ratios at recorded stations only. Never infer a physical-mass trajectory."""
    if not rows:
        raise ValueError("Expected a nonempty scaled energy history.")

    def values(name):
        data = [r[name] for r in rows]
        if not all(type(v) in (int, float) for v in data) or not np.isfinite(data).all():
            raise ValueError(f"Expected finite numbers for {name}.")
        return np.asarray(data, dtype=float)

    total = values("kinetic_energy")
    physical = values("physical_mass_kinetic_energy")
    added = values("added_inertia_kinetic_energy")
    work = values("external_work")
    time = values("time")
    if (np.any(np.diff(time) <= 0) or np.any(physical < 0.) or np.any(total < 0.)
            or np.any(added < -1e-12*total)
            or not np.allclose(total, physical+added, rtol=1e-12, atol=0)):
        raise ValueError("Inconsistent time or kinetic energy split.")
    balance = values("energy_balance_error")
    scale = float(np.max(np.abs(work)))
    active = np.flatnonzero(np.abs(work) > .01*scale)

    def station(i):
        return {
            "increment": rows[i].get("increment"), "time": float(time[i]),
            "kinetic_energy": float(total[i]), "external_work": float(work[i]),
            "added_fraction_of_kinetic": float(added[i]/total[i]) if total[i] else None,
            "kinetic_over_abs_work": (float(total[i]/abs(work[i]))
                                      if abs(work[i]) > .01*scale else None),
        }

    return {
        "stations": len(rows), "stations_above_floor": len(active),
        "work_floor": .01*scale,
        "peak_kinetic": station(int(total.argmax())),
        "peak_ratio": (station(active[np.argmax(total[active]/np.abs(work[active]))])
                       if active.size else None),
        "last_station": station(-1),
        "maximum_balance_error_over_peak_abs_work": (
            float(np.max(abs(balance))/scale) if scale else None),
    }
