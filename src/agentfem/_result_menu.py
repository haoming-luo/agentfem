# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only result inventory from manifest metadata; never opens field arrays."""
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

from ._series_artifacts import frame_file_count, frame_files


def _visualization_path(metadata, artifacts, base):
    """Resolve recorded roles against portable artifact paths, not old roots."""
    output = metadata.get("field_output") or {}
    primary = (metadata.get("visualization") or {}).get("primary_artifact")
    selected = artifacts.get(primary)
    recorded = output.get("recommended_visualization_artifact")
    if not selected and recorded:
        selected = next((value for value in artifacts.values() if value == recorded), None)
        if not selected:
            if recorded == output.get("scientific_artifact"):
                selected = artifacts.get("fields_xdmf")
            elif recorded == output.get("paraview") or output.get("scientific_xdmf_layout") == "not_emitted":
                selected = artifacts.get("fields_paraview")
    if not selected and metadata.get("output_plan"):
        selected = artifacts.get("field_history")
    if not selected and isinstance(recorded, str):
        # Before relative roles, some results stored the original absolute
        # name next to a portable artifact. Never jump back to that old run.
        matches = [value for value in artifacts.values() if isinstance(value, str)
                   and Path(value).name == Path(recorded).name]
        if len(matches) == 1:
            selected = matches[0]
        elif not artifacts and not Path(recorded).is_absolute():
            selected = recorded
    if not isinstance(selected, str):
        return None
    path = Path(selected).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def visualization_path(record, path):
    """Return only the recorded display role, never a guess from a directory."""
    metadata, artifacts = record.get("metadata") or {}, record.get("artifacts") or {}
    if not isinstance(metadata, Mapping) or not isinstance(artifacts, Mapping):
        raise ValueError("AFM-RECORD-FORMAT: invalid artifact or metadata inventory.")
    return _visualization_path(metadata, artifacts, Path(path).parent)


def result_files(record, path):
    """One presence check for CLI inventories, result menus and brief answers."""
    metadata = record.get("metadata") or {}
    artifacts = record.get("artifacts", {})
    if not isinstance(artifacts, dict) or any(
            not isinstance(value, str) or not value for value in artifacts.values()):
        raise ValueError("AFM-RECORD-ARTIFACTS: expected named file paths")
    series = metadata.get("visualization") or {}
    count = frame_file_count(metadata)
    files = []
    for name, value in artifacts.items():
        selected = Path(value).expanduser()
        selected = selected if selected.is_absolute() else Path(path).parent / selected
        exists = selected.is_file()
        if name == "process_arrays" and (count is not None or (
                series.get("kind") == "accepted_time_series" and "storage" not in series
                and selected.is_dir())):
            # Older manifests did not record a count. Check mesh and first
            # frame for presence only; this cannot upgrade a historical seal.
            exists = (count != 0 and selected.is_dir() and not selected.is_symlink()
                      and all(p.is_file() and not p.is_symlink()
                              for p in frame_files(selected, count or 1)))
        files.append({"name": name, "path": str(selected.resolve()), "exists": exists})
    return files


def _brief_value(value):
    return type(value) in (int, float) or (
        isinstance(value, (list, tuple)) and 1 <= len(value) <= 3
        and all(type(component) in (int, float) for component in value))


def _key_quantities(record, maximum_quantities):
    quantities = [item for item in record.get("quantity_records", ())
                  if _brief_value(item.get("value"))]
    priorities = (
        "relative_force_balance_error",
        "relative_energy_balance_error",
        "energy_balance_error",
        "displacement_max_abs",
        "temperature_maximum",
        "temperature_minimum",
        "reaction",
        "tip_",
        "maximum",
    )
    def rank(item):
        # An explicit probe or region wins over a similarly named diagnostic.
        name = str(item.get("name", ""))
        return (item.get("kind") != "qoi",
                next((i for i, key in enumerate(priorities) if key in name), len(priorities)))

    # A provider contribution is not a second support force. Keep it in the
    # complete record and available by name, never as a competing headline.
    return sorted((q for q in quantities if q.get("name") != "provider_reaction_force_resultant"
                   or q.get("kind") != "diagnostic"), key=rank)[:maximum_quantities]


def field_run_brief(metadata):
    """Display recorded facts only. A self-contained digest isn't authentication."""
    if "field_run" not in metadata:
        return None
    try:
        from .learning import field_run_summary

        saved = metadata["field_run"]
        return {"status": "recorded", **field_run_summary(saved, expected_run=saved["run_id"])}
    except ImportError:
        return {"status": "unavailable"}
    except (KeyError, TypeError, ValueError, IndexError, RecursionError):
        return {"status": "invalid"}


def format_field_run(brief):
    if brief is None:
        return []
    if brief["status"] != "recorded":
        return [f"Field run: {brief['status']}"]
    counts = brief["counts"]
    checks = brief["direct_checks"]
    test = brief["evaluation"]
    limit = brief["call_limit"]
    calls = "not authorized" if limit is None else f"{brief['reference_calls']}/{limit}"
    reviewed = (f"{checks['misses']}/{checks['resolved']} missed"
                if checks["resolved"] else "none resolved")
    return [
        f"Recorded run: {counts['direct']}/{brief['planned']} direct · {counts['reference']} reference · "
        f"{counts['deferred']} deferred · {counts['failed']} failed · {brief['missing']} missing",
        f"Reference calls: {calls}",
        f"Direct checks: {reviewed} · {checks['inconclusive']} inconclusive · "
        f"{checks['unreviewed']} unreviewed",
        f"Holdout: {test['test_groups'] - test['outside_bound']}/{test['test_groups']} within calibration "
        f"bound · {test['outside_limits']} over limits",
    ]


def result_menu(record, path):
    metadata = record.get("metadata") or {}
    output = metadata.get("field_output") or {}
    plan = metadata.get("output_plan") or {}
    series = metadata.get("visualization") or {}
    files = result_files(record, path)
    recommended = visualization_path(record, path)
    histories = []
    for item in record.get("history_records", ()):
        interval = item.get("abscissa_range")
        if interval is None and item.get("abscissa"):
            interval = [item["abscissa"][0], item["abscissa"][-1]]
        histories.append({key: item.get(key) for key in (
            "name", "unit", "abscissa_name", "abscissa_unit", "sample_count", "value_shape")}
            | {"abscissa_range": interval})
    claims = (record.get("verification") or {}).get("claims") or ()
    menu = {"recommended_visualization": recommended,
        "geometry": output.get("geometry", (plan.get("field") or {}).get("configuration")),
        "frame_count": output.get("frame_count", plan.get("frame_count", series.get("frame_count"))),
        "frame_times": output.get("frame_times"),
        "saved_load_factors": plan.get("saved_load_factors"),
        "fields": [{key: item.get(key) for key in ("name", "location", "value_shape", "unit")}
            for item in record.get("field_records", ())],
        "histories": histories, "files": files,
        "missing_files": [item["name"] for item in files if not item["exists"]],
        "failed_requirements": [item for item in claims if item.get("status") == "failed"],
        "source": "recorded_metadata; missing values are unknown; no field arrays loaded"}
    if "field_run" in metadata:
        menu["field_run"] = field_run_brief(metadata)
    return menu


def verification_decision(verification):
    """An unassessed calculation is not a failed scientific check."""
    accepted = verification.get("acceptable")
    if accepted is None or (
        accepted is False and verification.get("claims") == []
        and not verification.get("quality_policy") and not verification.get("minimum_trust_level")
    ):
        return None
    return accepted


def scaled_inertia(record):
    """Only report measured step data, never substitute a user's mass budget."""
    step = (record.get("metadata") or {}).get("step")
    inertia = step.get("numerical_inertia") if isinstance(step, Mapping) else None
    if not isinstance(inertia, Mapping) or type(inertia.get("added_mass_ratio")) not in (int, float):
        return None
    brief = {key: inertia[key] for key in (
        "fixed", "added_mass_ratio", "maximum_factor", "material_density_changed",
        "automatic_stability_certificate") if key in inertia}
    # Project the solver's evidence, never load field files, infer missing
    # samples or substitute a nominal limit for the selected run.
    def child(parent, key):
        value = parent.get(key)
        return value if isinstance(value, Mapping) else {}

    prep = child(step, "mass_scaling_preparation")
    physical = child(child(prep, "increment_diagnostics"), "physical_mass")
    if physical:
        screen = {k: physical[k] for k in (
            "selected_increment", "requested_increment", "node_count", "nodes_above_roundoff_band",
            "nonlinear_path_certified") if k in physical and type(physical[k]) in (float, int, bool)}
        controllers = physical.get("controllers")
        if isinstance(controllers, (tuple, list)) and controllers and isinstance(controllers[0], Mapping):
            first = controllers[0]
            cells = first.get("leading_body_cells")
            if isinstance(cells, (tuple, list)):
                screen["leading_body_cells"] = [c["input_cell_index"] for c in cells[:3]
                    if isinstance(c, Mapping) and type(c.get("input_cell_index")) is int]
            rows = child(first, "contribution_demand_ratios")
            terms = [k for k, v in rows.items() if type(v) in (float, int) and v > 0]
            if terms:
                screen["largest_term_at_requested_increment"] = max(terms, key=rows.get)
        brief["physical_mass_reference"] = screen
    history = child(child(record["metadata"], "transient"), "inertia_history")
    if history:
        values = {k: history[k] for k in ("stations", "stations_above_floor", "work_floor",
                                          "maximum_balance_error_over_peak_abs_work")
                  if type(history.get(k)) in (float, int)}
        if isinstance(history.get("time_unit"), str):
            values["time_unit"] = history["time_unit"]
        for key in ("peak_ratio", "peak_kinetic", "last_station"):
            station = child(history, key)
            values[key] = {k: station[k] for k in ("time", "kinetic_over_abs_work", "added_fraction_of_kinetic")
                           if type(station.get(k)) in (float, int)} or None
        brief["inertia_history"] = values
    return brief


def saved_cell_scalars(record):
    """Bound routine queries by field count; the full curves stay in histories."""
    saved = (record.get("metadata") or {}).get("saved_cell_scalars")
    if not isinstance(saved, Mapping) or not isinstance(saved.get("fields"), Mapping):
        return None
    brief = {k: saved.get(k) for k in ("frames", "time_unit", "time_range")}
    brief["field_count"] = len(saved["fields"])
    brief["fields"] = dict(islice(saved["fields"].items(), 4))
    return brief


def observable_index(record, key, *, code):
    """Read by exact name; never pick the first of two ambiguous values."""
    items = record.get(key, [])
    if not isinstance(items, (list, tuple)) or any(not isinstance(x, Mapping) for x in items):
        raise ValueError(f"{code}: malformed observable records")
    result = {}
    for item in items:
        name = item.get("name")
        if not isinstance(name, str) or name in result:
            raise ValueError(f"{code}: invalid or duplicate observable name")
        result[name] = item
    return result


def result_summary(record, path, *, names=()):
    """Small, read-only projection of a manifest, not a new verification."""
    menu = result_menu(record, path)
    verification = record.get("verification") or {}
    run = (record.get("metadata") or {}).get("run") or {}
    if names:
        index = observable_index(record, "quantity_records", code="AFM-RECORD-QUANTITY")
        for name in names:
            if name not in index:
                raise ValueError(f"AFM-RECORD-QUANTITY: unknown quantity {name!r}. "
                                 f"Available: {list(index)[:20]}")
        selected = [index[name] for name in dict.fromkeys(names)]
    else:
        selected = _key_quantities(record, 6)
    quantities = [
        {key: item.get(key) for key in ("name", "value", "unit")}
        | ({"description": str(item["description"])[:180]} if item.get("description") else {})
        for item in selected
    ]
    summary = {
        "schema": "agentfem.result-summary", "schema_version": "0.1.0",
        "record": str(path), "run_id": record.get("run_id") or run.get("run_id"),
        "name": record.get("name"), "status": record.get("status"),
        "trust_level": record.get("trust_level"),
        "acceptable": verification_decision(verification),
        "claim_count": len(verification.get("claims") or ()),
        "failed_requirements": [item.get("name") for item in menu["failed_requirements"]],
        "key_quantities": quantities,
        "quantity_count": len(record.get("quantity_records", ())),
        "field_count": len(menu["fields"]), "history_count": len(menu["histories"]),
        "frame_count": menu["frame_count"],
        "recommended_visualization": menu["recommended_visualization"],
        "missing_files": menu["missing_files"],
    }
    inertia = scaled_inertia(record)
    if "field_run" in menu:
        summary["field_run"] = menu["field_run"]
    fields = menu["fields"]
    if fields:
        summary["fields"] = fields[:12]
    if inertia is not None:
        summary["numerical_inertia"] = inertia
    saved = saved_cell_scalars(record)
    if saved is not None:
        summary["saved_cell_scalars"] = saved
    performance = record.get("performance")
    if isinstance(performance, Mapping):
        solver = performance.get("solver")
        counts = solver.get("dispatch_counts") if isinstance(solver, Mapping) else None
        if counts:
            summary["dispatch_counts"] = counts
    return summary


def format_menu(menu):
    lines = ["  " + line for line in format_field_run(menu.get("field_run"))]
    if menu["recommended_visualization"]:
        lines.append(f"  visualization: {menu['recommended_visualization']}; "
            f"geometry={menu['geometry'] or 'unknown'}")
    for item in menu["fields"]:
        lines.append(f"  field {item['name']}: {item['location'] or 'unknown location'}; "
            f"shape={item['value_shape']}; unit={item['unit'] or 'unknown'}")
    for item in menu["histories"]:
        lines.append(f"  history {item['name']}: {item['sample_count']} samples; "
            f"{item['abscissa_name']}={item['abscissa_range']} {item['abscissa_unit'] or 'unknown unit'}; "
            f"value unit={item['unit'] or 'unknown'}")
    lines.append(f"  saved field frames: {menu['frame_count'] if menu['frame_count'] is not None else 'unknown'}")
    if menu['missing_files']:
        lines.append("  MISSING files: " + ", ".join(menu['missing_files']))
    for item in menu["failed_requirements"]:
        lines.append(f"  FAILED check {item.get('name')}: {item.get('actual')}")
    return lines
