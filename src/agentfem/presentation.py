# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Human and scoped machine views of AgentFEM's records.

This module owns presentation only.  It does not decide capability, mutate a
result, or weaken verification.  The same records remain available in full to
agents, GUIs, and automation through ``capabilities --json``. Topic queries
select existing record sections; they do not infer new scientific capability.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import textwrap


_CAPABILITY_TOPICS = {
    "materials": "Constitutive models and material-point capabilities",
    "meshes": "Mesh-cell import, solver, and quality compatibility",
    "procedures": "Analysis procedures and finite-element step providers",
    "workflow": "Public workflow and project commands",
    "runtime": "Current numerical runtime",
    "extensions": "Installed extension packages",
}

_CAPABILITY_SECTIONS = {
    "materials": ("constitutive", "constitutive_evidence"),
    "meshes": ("mesh_cells",),
    "procedures": ("step_providers",),
    "workflow": ("commands", "templates", "public_api", "model_api",
                 "model_api_contract", "ownership_contract"),
    "runtime": ("runtime",),
    "extensions": ("extensions",),
}


def capability_sections(topic: str | None = None) -> tuple[str, ...]:
    """Sections needed to build a view; material names use the material catalog."""

    if topic is None:
        return ("public_modules", *(key for keys in _CAPABILITY_SECTIONS.values() for key in keys))
    selected = str(topic).strip().lower().replace("-", "_")
    return _CAPABILITY_SECTIONS.get(selected, _CAPABILITY_SECTIONS["materials"])


def _capability_topic(record, topic):
    selected = None if topic is None else str(topic).strip().lower().replace("-", "_")
    materials = tuple(record.get("constitutive", ()))
    names = {str(item.get("name", "")).lower().replace("-", "_") for item in materials}
    if selected is not None and selected not in _CAPABILITY_TOPICS and selected not in names:
        if 'constitutive' in record.get('unavailable_sections', {}):
            return selected  # Cannot validate a material name without its runtime catalog.
        available = ", ".join(sorted(str(item.get("name")) for item in materials))
        raise ValueError(
            f"Unknown capability topic {topic!r}. Use one of "
            f"{tuple(_CAPABILITY_TOPICS)} or a material name: {available}."
        )
    return selected


def capability_record(record: Mapping[str, object], topic: str | None = None) -> dict:
    """Select existing capability evidence without changing its meaning.

    No topic retains the full historical JSON contract. Scoped records explicitly
    declare their scope; missing unrelated sections do not mean unsupported.
    """

    selected = _capability_topic(record, topic)
    if selected is None:
        return dict(record)
    result = {key: record[key] for key in ("schema", "schema_version", "agentfem_version")}
    result["scope"] = {"topic": selected, "complete": False}
    sections = _CAPABILITY_SECTIONS.get(selected, _CAPABILITY_SECTIONS["materials"])
    unavailable = {key: value for key, value in record.get("unavailable_sections", {}).items()
                   if key in sections}
    if unavailable:
        result["unavailable_sections"] = unavailable
    if selected in _CAPABILITY_SECTIONS:
        result.update({key: record[key] for key in _CAPABILITY_SECTIONS[selected]})
        if selected == "workflow" and "remote_commands" in record:
            result["remote_commands"] = record["remote_commands"]
    else:
        result["constitutive"] = tuple(
            item for item in record["constitutive"]
            if str(item.get("name", "")).lower().replace("-", "_") == selected
        )
        result["constitutive_evidence"] = tuple(
            item for item in record["constitutive_evidence"]
            if str(item.get("capability", "")).lower().replace("-", "_") == selected
        )
    return result


def _compact(text: object, *, width: int = 92) -> str:
    return textwrap.shorten(
        " ".join(str(text).split()),
        width=width,
        placeholder="…",
    )


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        shown = ", ".join(_value(item) for item in value[:3])
        return f"[{shown}{', …' if len(value) > 3 else ''}]"
    return str(value)


def format_capabilities(record: Mapping[str, object], topic: str | None = None) -> str:
    """Return a progressive human view of the full capability record."""

    selected = _capability_topic(record, topic)
    unavailable = record.get("unavailable_sections", {})
    if selected is not None:
        sections = _CAPABILITY_SECTIONS.get(selected, _CAPABILITY_SECTIONS["materials"])
        if any(name in unavailable for name in sections):
            return (f"{_CAPABILITY_TOPICS.get(selected, selected)}\n"
                    "  Not checked: the numerical runtime could not be loaded.\n"
                    "  Prepare the environment using INSTALL.md, then run agentfem doctor.")
    materials = tuple(record.get("constitutive", ()))
    providers = tuple(record.get("step_providers", ()))
    mesh_cells = tuple(record.get("mesh_cells", ()))
    if selected is None:
        maturity = {}
        for item in materials:
            key = str(item.get("maturity", "unspecified"))
            maturity[key] = maturity.get(key, 0) + 1
        stable = sum(
            count
            for key, count in maturity.items()
            if not key.startswith("experimental") and "contract" not in key
        )
        runtime = record.get("runtime", {})
        packages = runtime.get("packages", {}) if isinstance(runtime, Mapping) else {}
        extensions = record.get("extensions", {})
        installed = extensions.get("installed", ()) if isinstance(extensions, Mapping) else ()
        summary = "\n".join(
            (
                f"AgentFEM {record.get('agentfem_version', '')} capabilities",
                f"  workflow    {len(record.get('templates', ()))} project templates · "
                f"{len(record.get('commands', ()))} CLI commands",
                ("  materials   not checked (runtime unavailable)" if "constitutive" in unavailable else
                 f"  materials   {len(materials)} declared capabilities · {stable} beyond experimental maturity"),
                ("  meshes      not checked (runtime unavailable)" if "mesh_cells" in unavailable else
                 f"  meshes      {sum(bool(item.get('solver_ready')) for item in mesh_cells)} verified · "
                 f"{sum(item.get('import_maturity') == 'conditional' for item in mesh_cells)} conditional cell routes"),
                ("  procedures  not checked (runtime unavailable)" if "step_providers" in unavailable else
                 f"  procedures  {len(providers)} finite-element step providers"),
                f"  runtime     DOLFINx {packages.get('fenics-dolfinx') or 'not found'} · "
                f"PETSc {packages.get('petsc4py') or 'not found'}",
                f"  extensions  {len(installed)} installed",
                "",
                "Explore one area:",
                "  agentfem capabilities materials|meshes|procedures|workflow|runtime|extensions",
                "  agentfem capabilities <material-name>",
                "Full machine record: agentfem capabilities --json",
            )
        )

        if unavailable:
            summary += ("\n  Numerical sections not checked: " + ", ".join(unavailable) +
                        ". Prepare the runtime using INSTALL.md, then run doctor.")
        return summary

    if selected in _CAPABILITY_TOPICS:
        if selected == "materials":
            lines = ["Materials", "  NAME                         MATURITY"]
            for item in materials:
                lines.append(
                    f"  {str(item.get('name', '')):<28} {item.get('maturity', 'unspecified')}"
                )
            lines.append("\nDetails: agentfem capabilities <material-name>")
            return "\n".join(lines)
        if selected == "meshes":
            lines = ["Mesh and cell compatibility", "  CELL           TOPOLOGY       STATUS       QUALITY"]
            for item in mesh_cells:
                lines.append(
                    f"  {str(item.get('source_cell_type', '')):<14} "
                    f"{str(item.get('topology') or '-'):<14} "
                    f"{str(item.get('import_maturity', 'blocked')):<12} "
                    f"{item.get('quality_metric') or '-'}"
                )
            lines.append(
                "\nVerified means neutral geometry plus named sets, not source-element formulation equivalence."
            )
            lines.append("Inspect a file: agentfem inspect-mesh PATH")
            return "\n".join(lines)
        if selected == "procedures":
            lines = ["Analysis procedures"]
            for item in providers:
                analyses = ", ".join(item.get("analyses", ())) or "declared analysis"
                lines.append(f"  {item.get('name', '<unnamed>')}: {_compact(analyses, width=68)}")
            return "\n".join(lines)
        if selected == "workflow":
            core = record.get("public_api", {}).get("core", ())
            return "\n".join(
                (
                    "Public workflow",
                    "  Study → Model → scientific assets → model.step() → SimulationResult",
                    f"  core modules: {', '.join(core)}",
                    f"  templates: {', '.join(record.get('templates', ())) or '<none>'}",
                    "  commands: " + ", ".join(record.get("commands", ())),
                )
            )
        if selected == "runtime":
            runtime = record.get("runtime", {})
            platform = runtime.get("platform", {})
            packages = runtime.get("packages", {})
            return "\n".join(
                (
                    "Numerical runtime",
                    f"  platform: {platform.get('route', platform.get('system', 'unknown'))}",
                    f"  support: {platform.get('level', 'unknown')}",
                    f"  Python: {runtime.get('python', 'unknown')}",
                    f"  DOLFINx: {packages.get('fenics-dolfinx') or 'not installed'}",
                    f"  PETSc/petsc4py: {packages.get('petsc4py') or 'not installed'}",
                    "Full diagnostics: agentfem doctor",
                )
            )
        extensions = record.get("extensions", {})
        installed = extensions.get("installed", ()) if isinstance(extensions, Mapping) else ()
        lines = ["Installed extensions"]
        lines.extend(
            f"  {item.get('name', '<unnamed>')} ({item.get('distribution') or 'unknown package'})"
            for item in installed
        )
        if not installed:
            lines.append("  <none>")
        return "\n".join(lines)

    for item in materials:
        if str(item.get("name", "")).lower().replace("-", "_") != selected:
            continue
        lines = [
            str(item["name"]),
            f"  model: {item.get('model', '')}",
            f"  maturity: {item.get('maturity', 'unspecified')}",
            f"  scope: {_compact(item.get('available_scope', ''), width=100)}",
        ]
        limitations = tuple(item.get("limitations", ()))
        if limitations:
            lines.append("  current boundaries:")
            lines.extend(f"    - {_compact(value, width=94)}" for value in limitations)
        return "\n".join(lines)

    available = ", ".join(sorted(str(item.get("name")) for item in materials))
    raise ValueError(
        f"Unknown capability topic {topic!r}. Use one of "
        f"{tuple(_CAPABILITY_TOPICS)} or a material name: {available}."
    )


def format_record(record: Mapping[str, object], path: Path) -> str:
    """Summarize a result, execution, or pointer without dumping raw JSON."""

    schema = record.get("schema")
    if schema == "agentfem.simulation-result":
        return format_result(record, path)
    lines = [f"AgentFEM record · {schema or 'unknown'}"]
    for key in ("project", "run_name", "run_number", "run_id", "status", "stage"):
        value = record.get(key)
        if value is not None:
            lines.append(f"  {key.replace('_', ' ')}: {_value(value)}")
    if schema == "agentfem.step-execution":
        lines.append(f"  accepted steps: {_value(record.get('accepted_steps', 'unknown'))}")
        view, artifacts = record.get('visualization', {}), record.get('artifacts', {})
        if isinstance(view, Mapping) and isinstance(artifacts, Mapping):
            key = view.get('primary_artifact')
            primary = artifacts.get(key) if isinstance(key, str) else None
            if isinstance(primary, str) and primary:
                lines.append(f"  open in ParaView: {primary}")
        if record.get('status') == 'paused':
            lines.append("  result: accepted partial run; not a completed scientific result")
    error = record.get("error")
    if isinstance(error, Mapping):
        code = error.get("code")
        message = error.get("message")
        if code:
            lines.append(f"  error: {code}")
        if message:
            lines.append(f"  reason: {_compact(message)}")
    lines.append(f"  record: {path}")
    return "\n".join(lines)


def format_result(record: Mapping[str, object], path: Path, *, maximum_quantities: int = 6, display_path: Path | None = None, portable: bool = False) -> str:
    """Return the small result view most users need after a run."""

    verification = record.get("verification")
    accepted = None
    policy = None
    if isinstance(verification, Mapping):
        accepted = verification.get("acceptable")
        policy = verification.get("quality_policy")
    lines = [
        f"AgentFEM result · {record.get('name', 'simulation')}",
        f"  status: {record.get('status', 'unknown')}",
        f"  trust: {record.get('trust_level', 'unrated')}",
    ]
    if accepted is not None:
        suffix = f" ({policy})" if policy else ""
        from ._result_menu import verification_decision
        decision = ("not assessed" if verification_decision(verification) is None
                    else "accepted" if accepted else "not accepted")
        lines.append(f"  verification: {decision}{suffix}")

    from ._result_menu import _key_quantities, saved_cell_scalars, scaled_inertia
    inertia = scaled_inertia(record)
    if inertia is not None:
        lines.append(f"  added numerical mass / physical mass: {inertia['added_mass_ratio']:.6g}")
        screen = inertia.get("physical_mass_reference", {})
        if screen.get("selected_increment") is not None:
            lines.append(f"  initial physical-mass step estimate: {screen['selected_increment']:.6g}")
        history = inertia.get("inertia_history", {})
        peak = history.get("peak_ratio") or {}
        if peak.get("kinetic_over_abs_work") is not None:
            lines.append(f"  peak kinetic / |external work| above 1% work floor: "
                         f"{peak['kinetic_over_abs_work']:.4%} (recorded stations)")
        added = (history.get("peak_kinetic") or {}).get("added_fraction_of_kinetic")
        if added is not None:
            lines.append(f"  added mass share at peak kinetic energy: {added:.4%}")
        balance = history.get("maximum_balance_error_over_peak_abs_work")
        if balance is not None:
            lines.append(f"  max |energy imbalance| / peak |external work|: {balance:.4g}")
    saved = saved_cell_scalars(record)
    if saved:
        for name, info in saved["fields"].items():
            fraction = info.get("last_positive_volume_fraction") if isinstance(info, Mapping) else None
            if type(fraction) in (int, float):
                lines.append(f"  {name} > 0 at last frame: {fraction:.4%} of reference volume")
    ordered = _key_quantities(record, maximum_quantities)
    if ordered:
        lines.append("  key results:")
        for item in ordered:
            unit = f" {item['unit']}" if item.get("unit") else ""
            lines.append(f"    {item.get('name')}: {_value(item.get('value'))}{unit}")

    fields = tuple(item.get("name") for item in record.get("field_records", ()))
    if fields:
        lines.append("  fields: " + ", ".join(str(item) for item in fields))
    artifacts = record.get("artifacts", {})
    if isinstance(artifacts, Mapping) and artifacts:
        metadata = record.get("metadata", {})
        view = metadata.get("visualization", {}) if isinstance(metadata, Mapping) else {}
        primary = artifacts.get(view.get("primary_artifact")) if isinstance(view, Mapping) else None
        if isinstance(primary, str) and primary:
            lines.append("  open in ParaView: " + primary)
        paths = sorted(set(str(value) for value in artifacts.values()),
                       key=lambda value: (Path(value).suffix not in (".xdmf", ".h5", ".vtu", ".pvd"), value))
        lines.append("  files: " + ", ".join(paths[:6]))
        if len(paths) > 6:
            lines.append(f"  + {len(paths) - 6} more files; use agentfem show <record-or-run> --files")
    lines.append(f"  record: {path if display_path is None else display_path}")
    from ._result_menu import result_menu, format_menu
    menu = None if portable else record.get("result_menu")
    menu = menu or result_menu(record, path)
    if portable and menu["recommended_visualization"]:
        target = Path(menu["recommended_visualization"])
        base = path.parent.resolve()
        if target.is_relative_to(base):
            menu["recommended_visualization"] = target.relative_to(base).as_posix()
    lines.extend(format_menu(menu))
    return "\n".join(lines)


def result_summary_markdown(record: Mapping[str, object], path: Path) -> str:
    """Create a disposable human index whose source of truth is result.json."""

    text = format_result(record, path, display_path=Path(path.name), portable=True)
    return "# AgentFEM run summary\n\n```text\n" + text + "\n```\n\n"


def format_run_table(records: Sequence[Mapping[str, object]]) -> str:
    """Format recent execution records as a compact, stable table."""

    if not records:
        return "No AgentFEM runs found."
    lines = ["Recent AgentFEM runs", "  #    STATUS      NAME                 RUN"]
    for index, item in enumerate(records, start=1):
        name = str(item.get("run_name") or item.get("project") or "run")
        identifier = str(item.get("directory_name") or item.get("run_id") or "unknown")
        lines.append(
            f"  {index:<4} {str(item.get('status', 'unknown')):<11} "
            f"{_compact(name, width=20):<20} {_compact(identifier, width=34)}"
        )
    lines.append("\nInspect the latest result: agentfem show latest")
    return "\n".join(lines)


__all__ = [
    "format_capabilities",
    "format_record",
    "format_result",
    "format_run_table",
    "result_summary_markdown",
]
