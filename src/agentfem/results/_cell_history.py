# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact evidence at saved stations of a fixed, serial DG0 cell series."""

import numpy as np

from ..events import first_passage


def scalar_sample(values, volume):
    """One scalar per cell, both arrays in accepted material order."""
    positive = values > 0
    sample = {"min": float(values.min()), "max": float(values.max()),
              "positive_cells": int(positive.sum()), "cells": int(values.size)}
    if volume is not None:
        weights = np.asarray(volume)
        if (weights.shape != values.shape or weights.dtype.kind not in "fiu"
                or not np.isfinite(weights).all() or np.any(weights <= 0)):
            raise ValueError("AFM-EXPORT-VOLUME: expected one positive reference volume per cell")
        total = weights.sum(dtype=float)
        sample["positive_volume_fraction"] = float(np.sum(weights, where=positive, dtype=float)/total)
        sample["volume_mean"] = float(np.sum((weights/total)*values))
    return sample


def register_saved_scalars(result, stations, units):
    """Keep extrema and counts separate from point histories and volume measures."""
    times = [s["time"] for s in stations]
    clock = result.histories.get("accepted_increment")
    time_unit = units.get("time", getattr(clock, "abscissa_unit", None))
    summaries = {}
    for name in stations[0]["scalar_cells"]:
        samples = [s["scalar_cells"][name] for s in stations]
        unit = units.get(name)
        if not isinstance(unit, str):
            unit = None
        channels = {}
        for key, description in (
            ("min", "Minimum over cells"),
            ("max", "Maximum over cells"),
            ("positive_cells", "Number of cells strictly above zero, not a volume fraction"),
            ("positive_volume_fraction", "Fraction of reference volume strictly above zero"),
            ("volume_mean", "Mean weighted by reference cell volume"),
        ):
            if not all(key in s for s in samples):
                continue
            history_name = f"cells.{name}.{key}"
            if history_name in result.histories:  # respect existing case-owned histories
                continue
            result.add_history(
                history_name, times, [sample[key] for sample in samples],
                unit="1" if key in ("positive_cells", "positive_volume_fraction") else unit,
                abscissa_unit=time_unit, description=f"{description}: {name} at saved frames.",
            )
            channels[key] = history_name

        # Apply the event to a binary predicate. An initial positive value
        # predates or coincides with the segment start, not a new crossing.
        event = first_passage(times, [s["positive_cells"] > 0 for s in samples],
                              threshold=.5, localization="sample")
        summaries[name] = {
            "unit": unit, "histories": channels, "cells": samples[-1]["cells"],
            "peak_max": max(s["max"] for s in samples),
            "last_positive_cells": samples[-1]["positive_cells"],
            "first_positive": {"status": event.status,
                               "bracket": event.bracket if event.observed else None},
        }
        if "positive_volume_fraction" in channels:
            summaries[name]["last_positive_volume_fraction"] = samples[-1]["positive_volume_fraction"]
    result.metadata["saved_cell_scalars"] = {
        "time_unit": time_unit, "time_range": [times[0], times[-1]],
        "frames": len(times), "fields": summaries,
    }
