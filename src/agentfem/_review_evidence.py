# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only projections. No imports of the solver, no execution of case.py."""
import math
from pathlib import Path
import json

from ._result_menu import field_run_brief, format_field_run, verification_decision


def _mapping(value, key):
    item = value.get(key)
    if not isinstance(item, dict):
        raise ValueError(f"AFM-REVIEW-RECORD: missing or invalid {key}")
    return item


def check_saved_review(path):
    """Check a supplied snapshot independently of project syntax or file freshness."""
    card = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(card, dict) or card.get("schema") != "agentfem.model-review.v1"
            or card.get("solver_executed") is not False):
        raise ValueError("AFM-REVIEW-RECORD: expected an unsolved model.review() card")
    errors = []
    model = _mapping(card, "model")
    units = model.get("unit_system")
    from .units import consistent

    if not isinstance(units, dict) or units.get("kind") != "consistent_unit_system":
        errors.append("Declare the model's consistent unit system.")
    else:
        base = _mapping(units, "base")
        derived = _mapping(units, "derived")
        if not all(isinstance(base.get(k), str) and base[k].strip() for k in ("length", "time", "mass", "temperature")):
            errors.append("Incomplete base units.")
        else:
            system = consistent(**{k: base[k] for k in ("length", "time", "mass", "temperature")})
            if derived != system.summary()["derived"]:
                force = derived.get("force")
                other = consistent(length=system.length, time=system.time, force=force, temperature=system.temperature) if force else None
                if other is None or other.mass != system.mass or other.summary()["derived"] != derived:
                    errors.append("Derived units disagree with the base unit declaration.")
    if _mapping(card, "validation").get("valid") is not True:
        errors.append("Review the model validation issues, including region coverage.")
    capability = _mapping(card, "capability")
    if capability.get("ready") is not True or capability.get("supported") is not True:
        errors.append("The selected procedure is not ready.")
    if not isinstance(card.get("findings"), list):
        raise ValueError("AFM-REVIEW-RECORD: missing findings")
    unchecked = []
    for name in ("constraints", "loads", "material_regions"):
        rows = card.get(name)
        declarations = model.get("materials" if name == "material_regions" else name)
        if not isinstance(rows, list) or not isinstance(declarations, list):
            raise ValueError(f"AFM-REVIEW-RECORD: missing {name}")
        if any(not isinstance(row, dict) or "definition" not in row for row in rows):
            raise ValueError(f"AFM-REVIEW-RECORD: malformed {name}")
        if [row["definition"] for row in rows] != declarations:
            errors.append(f"Saved {name} do not match model declarations.")
        if name == "material_regions":
            continue
        for index, row in enumerate(rows):
            if row.get("status") == "not_checked":
                unchecked.append(f"{name}[{index}]")
            elif row.get("status") != "checked":
                errors.append(f"Missing check status for {name}[{index}].")
            elif name == "constraints":
                n = row.get("owned_scalar_dof_count")
                if type(n) is not int or n <= 0:
                    errors.append(f"Empty or invalid constraint at index {index}.")
            else:
                area = row.get("reference_measure")
                if type(area) not in (int, float) or not math.isfinite(area) or area <= 0:
                    errors.append(f"Empty or invalid load region at index {index}.")
    cells = _mapping(card, "discretization").get("global_cells")
    if type(cells) is not int or cells <= 0:
        errors.append("Invalid global mesh cell count.")
    coverage = 0
    for assignment in card["material_regions"]:
        region = _mapping(assignment, "region")
        count = cells if region.get("status") == "whole_domain" else region.get("global_owned_entities")
        if (region.get("status") not in ("checked", "whole_domain")
                or type(count) is not int or count <= 0):
            errors.append("Empty or unverified material region.")
        else:
            coverage += count
    if card["material_regions"] and coverage != cells:
        errors.append("Material coverage disagrees with the mesh cell count.")
    for finding in card["findings"]:
        errors.append(str(finding.get("code", "Unresolved model finding")) if isinstance(finding, dict)
                      else "Invalid model finding")
    rigid = _mapping(card, "rigid_modes")
    if rigid.get("status") == "not_checked":
        unchecked.append("rigid_modes")
    elif (rigid.get("status") != "checked" or rigid.get("remaining_modes") != 0
          or rigid.get("stable") is not True):
        errors.append("Invalid rigid mode audit or unrestrained global modes. Review the supports.")
    audit = card.get("element_audit")
    quality = audit.get("quality") if isinstance(audit, dict) else None
    if not isinstance(quality, dict):
        errors.append("No element quality evidence. Save model.review(..., check_quality=True).")
    elif (audit.get("acceptable") is not True or quality.get("valid") is not True
          or quality.get("invalid_cells") != 0 or quality.get("acceptable") is not True
          or not quality.get("global_cells")
          or quality["global_cells"] != _mapping(card, "discretization").get("global_cells")):
        errors.append("Review the element audit, mesh quality and invalid cells.")
    return {"scope": "provided_snapshot_only", "path": str(Path(path).resolve()),
            "current_case_match": "not_checked", "errors": errors, "units": units,
            "quality": quality, "rigid_modes": rigid, "regions": len(card["material_regions"]),
            "constraints": len(card["constraints"]), "loads": len(card["loads"]),
            "unchecked": unchecked}


def result_evidence(record, path, *, integrity=None):
    """Keep numerical observations separate from recorded claims and file checks."""
    if record.get("schema") != "agentfem.simulation-result":
        raise ValueError("AFM-EVIDENCE-RESULT: select a published result.")
    from ._result_menu import observable_index

    meta = record.get("metadata") or {}
    quantities = observable_index(record, "quantity_records", code="AFM-EVIDENCE-RESULT")
    checks = {}
    for kind in ("force", "moment", "energy"):
        keys = (f"{kind}_balance_error", f"relative_{kind}_balance_error")
        checks[kind] = {key: {"value": quantities[key].get("value"), "unit": quantities[key].get("unit")}
                        for key in keys if key in quantities} or None
    equilibrium = meta.get("static_equilibrium")
    moment = equilibrium.get("moment_about_origin") if isinstance(equilibrium, dict) else None
    if checks["moment"] is None and isinstance(moment, dict) and moment.get("absolute_error") is not None:
        checks["moment"] = {
            "moment_balance_error": {"value": moment["absolute_error"], "unit": moment.get("unit")}
        }
        if moment.get("relative_error") is not None:
            checks["moment"]["relative_moment_balance_error"] = {"value": moment["relative_error"], "unit": "1"}
    verification = record.get("verification") or {}
    step = meta.get("step") or {}
    attempts = step.get("attempted_increments") if isinstance(step, dict) else None
    numerical = {key: meta.get(key) for key in (
        "static_equilibrium", "static_work", "mechanical_energy_ledger", "solve",
        "local_convergence", "global_convergence", "recovery")}
    if isinstance(attempts, list) and attempts and all(isinstance(r, dict) for r in attempts):
        numerical["increments"] = {
            "attempted": len(attempts),
            "accepted": sum(r.get("accepted") is True for r in attempts),
            "rejected": sum(r.get("accepted") is False for r in attempts),
            "last_attempt": {key: attempts[-1].get(key) for key in (
                "coordinate", "time", "dt", "iterations", "residual_norm", "accepted", "reason")},
        }
    if meta.get("restart") is not None:
        numerical["restart_recorded"] = True
    return {
        "schema": "agentfem.result-evidence.v1", "path": str(path), "status": record.get("status"),
        "file_integrity": integrity, "balances": checks,
        "numerical_records": numerical,
        **({"field_run": field_run_brief(meta)} if "field_run" in meta else {}),
        "recorded_verification": {"claims": verification.get("claims", []),
                                  "acceptable": verification_decision(verification)},
        "independent_physical_validation": "not_performed_by_this_command",
    }


def format_evidence(data):
    lines = [f"Recorded numerical evidence: {data['path']}"]
    lines.extend(format_field_run(data.get("field_run")))
    for key, values in data["balances"].items():
        lines.append(f"  {key}: {values or 'not recorded'}")
    for key, values in data["numerical_records"].items():
        if values is not None:
            lines.append(f"  {key}: {values}")
    lines.append(f"Recorded claims: {len(data['recorded_verification']['claims'])}. No independent physical validation.")
    return "\n".join(lines)


def read_curve(path, name, plot=None):
    """Read the archived time or path coordinate without remapping it."""
    from .results.history_archive import read_histories

    selected = [h for h in read_histories(path) if h.name == name]
    if len(selected) != 1:
        raise ValueError(f"Choose one uniquely recorded history, got {len(selected)} for {name!r}.")
    history = selected[0]
    if plot is not None:
        if Path(plot).suffix.lower() != ".png" or not len(history.abscissa):
            raise ValueError("Select a nonempty history and a new PNG path.")
        from io import BytesIO
        from matplotlib.figure import Figure
        from matplotlib import rc_context

        with rc_context({"text.usetex": False, "text.parse_math": False}):
            figure = Figure(figsize=(7, 4), layout="constrained")
            ax = figure.subplots()
            columns = history.values.reshape(len(history.abscissa), -1).T
            for index, column in enumerate(columns):
                ax.plot(history.abscissa, column, marker="." if len(column) < 50 else None,
                        label=f"Component {index}")
            if len(columns) > 1:
                ax.legend()
            ax.set_xlabel(f"{history.abscissa_name} [{history.abscissa_unit or 'unit not recorded'}]")
            ax.set_ylabel(f"{history.name} [{history.unit or 'unit not recorded'}]")
            ax.grid(alpha=.25)
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=180)
            with Path(plot).open("xb") as output:
                output.write(buffer.getvalue())
    return history.as_dict()
