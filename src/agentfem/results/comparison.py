# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only comparison of explicitly selected result quantities/histories.

No field mapping, unit conversion, implicit resampling or scientific trust promotion.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import numpy as np


def _stations(stations, sampling, histories):
    if stations is None and sampling is None:
        return None
    if not histories or stations is None or sampling not in ("exact", "linear"):
        raise ValueError("AFM-COMPARE-STATIONS: specify histories, common stations and exact or linear sampling together")
    raw = np.asarray(stations)
    if (raw.dtype.kind not in "iuf" or raw.ndim != 1 or not raw.size
            or any(isinstance(x, (bool, np.bool_)) for x in stations)):
        raise ValueError("AFM-COMPARE-STATIONS: provide a nonempty vector of numeric coordinates")
    grid = raw.astype(float)
    if not np.all(np.isfinite(grid)) or not np.all(grid[1:] > grid[:-1]):
        raise ValueError("AFM-COMPARE-STATIONS: coordinates must be finite and strictly increasing")
    return grid


def _sample(axis, data, grid, method):
    if grid[0] < axis[0] or grid[-1] > axis[-1]:
        raise ValueError("Extrapolation outside either history is not allowed")
    indices = np.searchsorted(axis, grid)
    if np.array_equal(axis[indices], grid):
        return data[indices]
    if method == "exact":
        raise ValueError("A requested station is absent from a history")
    # Interpolate every component separately. Never bridge duplicate or reversed times.
    columns = data.reshape(len(axis), -1).T
    sampled = np.stack([np.interp(grid, axis, values) for values in columns], axis=1)
    if not np.isfinite(sampled).all():
        raise ValueError("Nonfinite sampled value")
    return sampled.reshape((len(grid), *data.shape[1:]))


def compare_records(reference: Mapping, candidate: Mapping, *,
                    quantities: Sequence[str] = (), histories: Sequence[str] = (),
                    stations: Sequence[float] | None = None, sampling: str | None = None,
                    atol: float = 0.0, rtol: float = 0.0, include_samples: bool = False) -> dict:
    """Compare selected observables with explicit componentwise tolerances.

    Admission requires completed result manifests, identical declared units and
    shapes, and identical history coordinates unless stations and an explicit
    sampling rule are supplied. Extrapolation is forbidden. Unknown units fail closed: use
    an explicit dimensionless unit such as ``1`` where appropriate.
    ``scientific_inputs_equal`` compares only declared inputs, not physical
    equivalence. It is None unless both manifests are complete, nonempty and
    fingerprint-checked. It does not affect trust or tolerances. Relative error
    at zero reference norm is unavailable; absolute error remains reported.
    Set include_samples=True to retain aligned values for export.
    """
    for name, tolerance in (("atol", atol), ("rtol", rtol)):
        if isinstance(tolerance, (bool, np.bool_)) or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"AFM-COMPARE-TOLERANCE: {name} must be finite and nonnegative")
    if isinstance(quantities, str) or isinstance(histories, str):
        raise ValueError("AFM-COMPARE-SELECTION: pass a sequence of names, not a string")
    quantities, histories = tuple(quantities), tuple(histories)
    grid = _stations(stations, sampling, histories)
    if not quantities and not histories:
        raise ValueError("AFM-COMPARE-SELECTION: select at least one quantity or history")
    for selection in (quantities, histories):
        if any(not isinstance(n, str) or not n.strip() for n in selection) or len(set(selection)) != len(selection):
            raise ValueError("AFM-COMPARE-SELECTION: names must be nonempty and unique")
    for record in (reference, candidate):
        if (not isinstance(record, Mapping) or record.get("schema") != "agentfem.simulation-result"
                or record.get("schema_version") != "0.1.0"
                or record.get("status") != "completed"):
            raise ValueError("AFM-COMPARE-RECORD: require completed supported SimulationResult manifests")

    from .._result_menu import observable_index

    checks = []
    for kind, names, key in (("quantity", quantities, "quantity_records"),
                             ("history", histories, "history_records")):
        left = observable_index(reference, key, code="AFM-COMPARE-RECORD")
        right = observable_index(candidate, key, code="AFM-COMPARE-RECORD")
        for name in names:
            item = {"name": name, "kind": kind, "status": "incompatible"}
            checks.append(item)
            if name not in left or name not in right:
                item.update(code="AFM-COMPARE-MISSING", message="Observable missing from one result")
                continue
            a, b = left[name], right[name]
            fields = ("unit", "kind") if kind == "quantity" else ("unit", "abscissa_name", "abscissa_unit")
            if any(not isinstance(a.get(k), str) or not a[k].strip() or a.get(k) != b.get(k) for k in fields):
                item.update(code="AFM-COMPARE-SEMANTICS", message="Units or observable conventions missing/different")
                continue
            try:
                value_key = "value" if kind == "quantity" else "values"
                x, y = (np.asarray(r[value_key], dtype=float) for r in (a, b))
                if not x.size or not y.size or not (np.isfinite(x).all() and np.isfinite(y).all()):
                    raise ValueError("Values must have matching nonempty shapes and be finite")
                if kind == "quantity" and any(tuple(r.get("shape", ())) != x.shape for r in (a, b)):
                    raise ValueError("Declared quantity shape differs from values")
                if kind == "history":
                    u, v = (np.asarray(r["abscissa"], dtype=float) for r in (a, b))
                    for meta, axis, data in ((a, u, x), (b, v, y)):
                        if (axis.ndim != 1 or not data.ndim or len(axis) != len(data)
                                or not np.isfinite(axis).all() or np.any(axis[1:] <= axis[:-1])):
                            raise ValueError("History coordinates must be finite and strictly increasing")
                        if (meta.get("sample_count", len(axis)) != len(axis)
                                or tuple(meta.get("value_shape", data.shape[1:])) != data.shape[1:]):
                            raise ValueError("Declared history count or component shape differs from stored data")
                    if grid is None:
                        if not np.array_equal(u, v):
                            raise ValueError("History coordinates must match exactly; no automatic interpolation")
                    else:
                        item.update(stations=grid.tolist(), sampling=sampling,
                                    abscissa_name=a["abscissa_name"], abscissa_unit=a["abscissa_unit"])
                        x, y = _sample(u, x, grid, sampling), _sample(v, y, grid, sampling)
                if x.shape != y.shape:
                    raise ValueError("Values must have matching shapes")
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    delta = np.abs(y - x)
                    allowance = atol + rtol * np.abs(x)
                    maximum = float(delta.max())
                    # Scaled L2 avoids overflow from squaring large finite data.
                    scale = float(np.max(np.abs(x)))
                    relative = None if scale == 0 else float(np.linalg.norm((y-x)/scale) / np.linalg.norm(x/scale))
                if relative is not None and not math.isfinite(relative):
                    raise ValueError("Relative error is not representable")
            except (KeyError, TypeError, ValueError, FloatingPointError) as error:
                item.update(code="AFM-COMPARE-DATA", message=str(error))
                continue
            if include_samples:
                item["samples"] = {"reference": x.tolist(), "candidate": y.tolist()}
                if kind == "history":
                    item.update(stations=(grid if grid is not None else u).tolist(), sampling=sampling or "exact",
                                abscissa_name=a["abscissa_name"], abscissa_unit=a["abscissa_unit"])
            if grid is not None and kind == "history":
                item["maximum_error_station"] = float(grid[np.unravel_index(delta.argmax(), delta.shape)[0]])
            item.update(status="within_tolerance" if bool(np.all(delta <= allowance)) else "outside_tolerance",
                        unit=a["unit"], maximum_absolute_error=maximum,
                        relative_l2_error=relative, shape=list(x.shape), atol=atol, rtol=rtol)
    status = ("incompatible" if any(c["status"] == "incompatible" for c in checks)
              else "outside_tolerance" if any(c["status"] == "outside_tolerance" for c in checks)
              else "within_tolerance")
    from ..provenance import _declared_input_identity

    left_inputs = _declared_input_identity(reference.get("scientific_inputs"))
    right_inputs = _declared_input_identity(candidate.get("scientific_inputs"))
    return {"schema": "agentfem.result-comparison", "schema_version": "0.1.0",
            "status": status, "checks": checks,
            "reference_trust": reference.get("trust_level"),
            "candidate_trust": candidate.get("trust_level"),
            "scientific_inputs_scope": "declared_inputs_only",
            "scientific_inputs_equal": (None if left_inputs is None or right_inputs is None
                                        else left_inputs == right_inputs),
            "scope": "selected_observables_only_not_scientific_validation"}


def write_comparison_csv(record, path):
    """Export one row per component and station without overwriting existing files."""
    import csv
    from pathlib import Path

    if record["status"] not in ("within_tolerance", "outside_tolerance") or any(
            "samples" not in item for item in record["checks"]):
        raise ValueError("CSV export requires compatible records with include_samples=True.")

    def label(text):
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "unit", "axis", "axis_unit", "station", "sampling",
                         "component", "reference", "candidate", "absolute_error"))
        for item in record["checks"]:
            samples = item["samples"]
            x, y = (np.asarray(samples[k]) for k in ("reference", "candidate"))
            for index in np.ndindex(x.shape):
                history = item["kind"] == "history"
                component = index[1:] if history else index
                writer.writerow((label(item["name"]), label(item["unit"]),
                                 label(item.get("abscissa_name", "")), label(item.get("abscissa_unit", "")),
                                 item["stations"][index[0]] if history else "", item.get("sampling", ""),
                                 ".".join(map(str, component)), x[index], y[index], abs(y[index]-x[index])))
