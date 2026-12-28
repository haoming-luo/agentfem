# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Unsmoothed shell-face samples and tool motion at accepted increments."""

import json
from pathlib import Path
import numpy as np

from ..checkpointing import atomic_savez, atomic_write_text


def shell_resultant(faces, name, about):
    """Report the global wrench. Profile areas retain the original reference convention."""
    from .quantities import ForceMomentResultant, integral

    origin = np.asarray(about, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite three-component moment origin.")
    if getattr(faces, "spatial", False):
        face, data = faces._accepted(name)
        moment = face.weights @ np.cross(data["x"] - origin, data["traction"])
        return ForceMomentResultant(
            data["force"].copy(),
            moment,
            origin,
            float(face.weights[data["pressure"] > 0].sum()),
            "shell_active_reference_area",
        )
    import ufl

    point, traction, _, measure = faces._accepted_face(name)
    from dolfinx import has_petsc
    if not has_petsc:
        from ..constitutive.quadrature import QuadratureField, _QuadratureExpressionEvaluator
        anchor = QuadratureField.create(faces.shell.section.domain, name="face", degree=4,
                                        value_shape=(3,))
        weights = anchor.owned_physical_weights()

        def sample(expr):
            return _QuadratureExpressionEvaluator.create(expr, anchor, value_shape=(3,)).evaluate()

        values = sample(traction)
        return ForceMomentResultant(
            weights @ values, weights @ np.cross(sample(point) - origin, values), origin,
            float(weights.sum()), "shell_profile_reference_area",
        )
    moment = ufl.cross(point - ufl.as_vector(origin.tolist()), traction)

    def integrate(expr):
        return integral(expr, measure=measure, comm=faces.shell.section.domain.comm)

    return ForceMomentResultant(
        integrate(traction),
        integrate(moment),
        origin,
        integrate(ufl.as_ufl(1.0)),
        "shell_profile_reference_area",
    )


def spatial_samples(step, units, version):
    from .contact_points import _ARRAY_FIELDS

    rows, pairs = [], []
    shell = step.shell
    location = "reference_shell_face_quadrature"
    measure = "penalty_force_per_reference_midsurface_area"
    for index, (name, face) in enumerate(step.contacts.items()):
        d = step.contact_samples(name)
        count = len(d["gap"])
        zeros = np.zeros_like(d["gap"])
        vectors = np.zeros_like(d["x"])
        rows.append(
            dict(
                point_ids=np.arange(count),
                slave_positions=d["x"],
                master_closest_points=d["closest"],
                surface_normals=d["normal"],
                signed_gaps=d["gap"],
                reference_weights=d["weight"],
                normal_pressures=d["pressure"],
                active=d["pressure"] > 0,
                entity_ids=d["facets"],
                surface_friction_tractions=-d.get("friction", vectors),
                penetrations=np.where(d["outside"], 0.0, np.maximum(0.0, -d["gap"])),
                accepted_elastic_tangential_slips=d.get("elastic_slip", vectors),
                cumulative_friction_dissipation_densities=d.get("dissipation", zeros),
                cumulative_separation_release_densities=d.get("released", zeros),
                outside_rim=d["outside"],
                original_cell=d["cell"],
                quadrature_index=d["point"],
                sliding=d.get("sliding", np.zeros(count, bool)),
            )
        )
        pairs.append(
            dict(
                pair_index=index,
                constraint_name=name,
                point_count=count,
                surface_name=face.pair.body.surface.name,
                side=face.pair.side,
                offset=face.offset,
                contact_fingerprint=face.identity,
                definition=face.pair.summary(),
                location=location,
                pressure_measure=measure,
                translation=step._faces.translation(name).tolist(),
                point_identity_scope="contact_fingerprint_and_pair",
                resultant_on_shell=step.contact_resultant(name).as_dict(),
                work=step.contact_work(name),
            )
        )
    metadata = dict(
        schema="agentfem.accepted-contact-points.shell.v1",
        agentfem_version=version,
        step_name=step.name,
        coordinate_name="accepted_time",
        coordinate_value=shell.accepted_time,
        accepted_increment=shell.accepted_increment,
        location=location,
        pressure_measure=measure,
        units=dict(units or {}),
        pairs=pairs,
        gap_sign="positive_admissible_negative_penetration_ignore_outside_rim",
        friction_traction_sign="force_on_rigid_surface_per_reference_area",
        restart_archive=False,
        scientifically_validated=False,
        smoothing="none",
    )
    return (
        rows,
        metadata,
        (
            *_ARRAY_FIELDS,
            "outside_rim",
            "original_cell",
            "quadrature_index",
            "sliding",
            "cumulative_separation_release_densities",
        ),
    )


def _nodal_frame(step):
    """Nodal contact reports one combined spring energy, not face quadrature."""
    energy, reports = step.diagnostics()
    tools = {}
    for name, d in reports.items():
        tools[name] = dict(
            translation=d["position"].tolist(),
            resultant=dict(force=d["force"].tolist(), moment=d["moment"].tolist(),
                           about=[0., 0., 0.], source="shell_nodal_envelope"),
            active_points=d["active"], max_penetration=d["penetration"],
            work=d["tool_work"], spring_energy=d["spring_energy"],
            friction_dissipation=d["friction_dissipation"],
            damping_dissipation=d["damping_dissipation"],
            separation_release=d["separation_release"],
        )
    return dict(time=step.accepted_time, increment=step.accepted_increment,
                tools=tools, energy=energy)


def tool_frame(step):
    """Summarize accepted forces on the sheet, about the global origin."""
    if hasattr(step, "_nodal_tool_pairs"):
        return _nodal_frame(step)
    tools = {}
    for name, face in step.contacts.items():
        _, d = step._faces._accepted(name)
        pressure = d["pressure"]
        law = face.pair.friction
        # Stored spring energy, not additional work on the sheet. Inactive
        # rim samples have zero traction even when their signed gap is < 0.
        normal = .5 * float(face.weights @ (pressure**2)) / face.pair.law.penalty
        shear = 0.
        if law is not None:
            slip2 = np.einsum("ij,ij->i", d["elastic_slip"], d["elastic_slip"])
            shear = .5 * law.tangential_penalty * float(face.weights @ slip2)
        tools[name] = dict(
            translation=d["position"].tolist(),
            resultant=step.contact_resultant(name).as_dict(),
            work=step.contact_work(name),
            active_points=int(np.count_nonzero(pressure > 0.)),
            normal_elastic_energy=normal,
            tangential_elastic_energy=shear,
            max_pressure=float(pressure.max(initial=0.0)),
            max_penetration=float(-d["gap"][~d["outside"]].min(initial=0.0)),
            sliding_points=int(d["sliding"].sum()) if "sliding" in d else 0,
            friction_dissipation=float(face.weights @ d["dissipation"]) if "dissipation" in d else 0.0,
            separation_release=float(face.weights @ d["released"]) if "released" in d else 0.0,
        )
    frame = dict(time=step.shell.accepted_time, increment=step.shell.accepted_increment, tools=tools)
    if hasattr(step, "energy"):
        frame["energy"] = step.energy
    return frame


def tool_recorder(frames, step, directory, result, *, prefix=""):
    """Save geometry once and stream one recoverable index per accepted frame."""
    from ..operators._spatial_shell import SpatialShellEquilibrium

    nodal = getattr(step, "_nodal_tool_pairs", None)
    if nodal is not None:
        from ..provenance import content_fingerprint

        owner = step
        identity = step.summary()["identity"]
        pairs = {p.name: (p, content_fingerprint([identity, p.name]),
                          step.shell.thickness * (.5 if p.side == "top" else -.5))
                 for p in nodal}
    elif isinstance(getattr(step, "_faces", None), SpatialShellEquilibrium):
        owner = step.shell
        pairs = {name: (f.pair, f.identity, f.offset) for name, f in step.contacts.items()}
    else:
        raise ValueError("Tool history requires a spatial shell step.")
    directory = Path(directory)
    index = directory / "tools.json"
    history = directory / "history.jsonl"
    shapes = directory / "triangles.npz"
    if any(p.exists() for p in (history, index, shapes)):
        raise FileExistsError("Choose a fresh tool output directory.")
    geometries, arrays = {}, {}
    for i, (name, (pair, fingerprint, offset)) in enumerate(pairs.items()):
        tool = pair.body.surface
        info = dict(definition=pair.summary(), contact_fingerprint=fingerprint, offset=offset)
        if nodal is not None:
            info.update(sampling="nodal_envelope", active_points="positive_overlap")
        if hasattr(tool, "triangles"):
            info["geometry_key"] = key = f"tool{i}"
            for attr in ("vertices", "triangles", "facet_ids"):
                arrays[f"{key}_{attr}"] = getattr(tool, attr)
        geometries[name] = info
    if arrays:
        atomic_savez(shapes, **arrays)
        result.add_artifact(prefix + "tool_geometry", shapes)
    manifest = dict(
        schema="agentfem.spatial-tool-history.v1",
        tools=geometries,
        force_on="shell",
        moment_origin=[0.0, 0.0, 0.0],
        area="reference_midsurface",
        coordinate="shell.accepted_time",
        stage=step.name,
    )
    atomic_write_text(index, json.dumps(manifest, allow_nan=False, indent=2) + "\n")
    result.add_artifact(prefix + "tool_definitions", index)
    result.add_artifact(prefix + "tool_history", history)
    previous = -1

    def record(shell, fraction=None):
        nonlocal previous
        if shell is not owner:
            raise ValueError("Recorder is bound to a different shell.")
        if shell.accepted_increment <= previous:
            raise ValueError("Tool increments must be strictly increasing.")
        if shell.accepted_increment == 0 and shell.accepted_time == 0.0:
            if nodal is None:  # Native plans already checked every initial gap at construction.
                step.contact_preflight()
            data = dict(
                time=0.0,
                increment=0,
                initial=True,
                tools={
                    name: dict(translation=pair.position(0.0).tolist())
                    for name, (pair, _, _) in pairs.items()
                },
            )
        else:
            data = tool_frame(step)
        if shell.accepted_increment == 0:
            if nodal is not None:
                data["energy"] = step.state.energy
            elif hasattr(step, "energy"):
                data["energy"] = step.energy
        row = json.dumps(data, allow_nan=False)
        frames(shell, fraction)
        with history.open("a", encoding="utf-8") as stream:
            stream.write(row + "\n")
        previous = shell.accepted_increment

    return record
