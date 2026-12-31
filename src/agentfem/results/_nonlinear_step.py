# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private result assembly for nonlinear load-path procedures."""

from __future__ import annotations

from .. import constraints as constraint_api
from .. import fields as field_api
from ._field_metadata import field_location, generated_field_processing
from .core import from_solution
from .execution import add_execution_trace
from .lifecycle import complete_result
from .quantities import static_force_balance


def from_incremental_nonlinear_step(
    step,
    solution,
    *,
    output=None,
    fields=(),
    strict_output: bool = False,
    metadata=None,
):
    """Build a result after an ordinary nonlinear load path has converged."""

    result = _base_nonlinear_result(step, solution, fields=fields)
    for checkpoint in step.checkpoints:
        result.add_checkpoint(checkpoint)
    _add_nonlinear_constraint_evidence(step, result)
    add_execution_trace(result, step.execution_events)
    return complete_result(
        step,
        result,
        output=output,
        fields=fields,
        strict_output=strict_output,
        metadata=metadata,
    )


def _add_nonlinear_constraint_evidence(step, result) -> None:
    assets = tuple(getattr(step, "constraint_assets", ()))
    if not assets:
        return
    provider_duals = constraint_api.collect_provider_duals(assets, step)
    result.metadata["constraint_duals"] = tuple(
        item.summary() for item in provider_duals
    )
    for item in provider_duals:
        distribution = item.distribution
        if distribution is not None:
            result.add_field(
                getattr(distribution, "name", f"{item.constraint_name}_reaction"),
                distribution,
                location="nodes",
                description=(
                    "Provider-owned reaction distribution reconstructed from "
                    "the converged nonlinear constraint contribution."
                ),
                processing={
                    "source": item.source,
                    "constraint": item.constraint_name,
                    "role": item.role,
                    "method": "provider_dual_reaction_distribution",
                },
            )
        prefix = item.constraint_name.lower().replace(" ", "_")
        if item.resultant is not None:
            result.add_quantity(
                f"{prefix}_reaction_resultant",
                item.resultant,
                kind="diagnostic",
            )
        for key, value in item.diagnostics.items():
            if key in {
                "contact_energy",
                "contact_moment",
                "penetration_l2_norm",
                "active_contact_measure",
            }:
                result.add_quantity(f"{prefix}_{key}", value, kind="diagnostic")

    constraint_work, work_evidence = _add_nonlinear_constraint_path_work(
        step,
        result,
    )
    contract = constraint_api.constraint_balance_contract(
        assets,
        provider_duals=provider_duals,
        provider_work=work_evidence,
    )
    result.metadata["constraint_balance_contract"] = contract
    result.metadata["constraint_work_evidence"] = tuple(
        item.summary() for item in work_evidence
    )
    try:
        equilibrium = static_force_balance(
            step,
            axisymmetric=getattr(getattr(step, "study", None), "assumption", None) == "axisymmetric",
            constraints=assets,
            provider_duals=provider_duals,
        )
    except (NotImplementedError, TypeError) as exc:
        result.metadata["static_equilibrium"] = {
            "status": "unavailable",
            "reason": str(exc),
            "reaction_scope": contract["reaction_scope"],
        }
    else:
        result.add_quantities(
            {
                "external_force_resultant": equilibrium.external,
                "reaction_force_resultant": equilibrium.reaction,
                "provider_reaction_force_resultant": equilibrium.provider_reaction,
                "force_balance_residual": equilibrium.residual,
                "relative_force_balance_error": equilibrium.relative_error,
            },
            kind="diagnostic",
        )
        result.metadata["static_equilibrium"] = equilibrium.as_dict()
    _add_nonlinear_energy_evidence(
        step,
        result,
        constraint_work=constraint_work,
    )


def _add_nonlinear_constraint_path_work(
    step,
    result,
) -> tuple[dict[str, object], tuple[object, ...]]:
    history = step.constraint_dual_history
    complete = history.complete(accepted_factor=step.accepted_load_factor)
    channels = {}
    work_evidence = []
    total = 0.0
    assets_by_name = {
        str(getattr(item, "name", type(item).__name__)): item
        for item in constraint_api.constraint_assets(step.constraint_assets)
    }
    for name in history.constraint_names:
        channel = history.channel(name)
        prefix = name.lower().replace(" ", "_")
        coordinate = channel["coordinate"]
        if coordinate is None:
            channels[name] = {
                "status": "unavailable",
                "reason": "provider did not publish a work-conjugate coordinate",
            }
            complete = False
            continue
        work = history.work(name)
        total += work
        channels[name] = {
            "status": "complete",
            "value": work,
            "role": channel["role"],
            "source": channel["source"],
        }
        result.add_history(
            f"{prefix}_generalized_force",
            history.factors,
            channel["force"],
            abscissa_name="load_factor",
            abscissa_unit="1",
            description=(
                "Provider-owned generalized constraint force at accepted "
                "nonlinear stations."
            ),
        )
        result.add_history(
            f"{prefix}_generalized_coordinate",
            history.factors,
            coordinate,
            abscissa_name="load_factor",
            abscissa_unit="1",
            description=(
                "Work-conjugate constraint coordinate at accepted nonlinear "
                "stations."
            ),
        )
        result.add_quantity(
            f"{prefix}_path_work",
            work,
            kind="diagnostic",
            description=(
                "Trapezoidal provider-dual work over accepted nonlinear states."
            ),
        )
        if complete:
            work_evidence.append(
                constraint_api.constraint_work(
                    assets_by_name[name],
                    value=work,
                    integration="accepted_force_coordinate_trapezoidal",
                    sample_count=len(history.records),
                    role=channel["role"],
                    source=channel["source"],
                )
            )
    record = {
        "status": "complete" if complete else "unavailable",
        "sample_count": len(history.records),
        "integration": "accepted_force_coordinate_trapezoidal",
        "channels": channels,
        "total": total if complete else None,
    }
    result.metadata["constraint_path_work"] = record
    return record, tuple(work_evidence)


def _add_nonlinear_energy_evidence(
    step,
    result,
    *,
    constraint_work: dict[str, object],
) -> None:
    recorder = getattr(step, "accepted_history_recorders", {}).get(
        "conservative_energy"
    )
    if recorder is None:
        result.metadata["static_work"] = {
            "status": "unavailable",
            "reason": (
                "The nonlinear provider did not publish accepted natural-load "
                "and stored-energy histories."
            ),
        }
        return
    evidence = dict(recorder.evidence(accepted_factor=step.accepted_load_factor))
    frames = tuple(recorder.frames)
    factors = tuple(item.load_factor for item in frames)
    result.add_history(
        "natural_load_generalized_coordinate",
        factors,
        tuple(item.natural_load_coordinate for item in frames),
        abscissa_name="load_factor",
        abscissa_unit="1",
        description=(
            "Dual product of the fixed dead-load pattern with the accepted "
            "displacement field."
        ),
    )
    for name in recorder.stored_energy_evaluators:
        result.add_history(
            name,
            factors,
            tuple(item.stored_energy_components[name] for item in frames),
            abscissa_name="load_factor",
            abscissa_unit="1",
            description=f"Accepted conservative energy component {name}.",
        )
    result.add_history(
        "stored_energy",
        factors,
        tuple(item.stored_energy for item in frames),
        abscissa_name="load_factor",
        abscissa_unit="1",
        description="Total recoverable energy at accepted nonlinear boundaries.",
    )

    reasons = []
    if evidence.get("status") != "complete":
        reasons.append(str(evidence.get("reason") or "energy history is incomplete"))
    if constraint_work.get("status") != "complete":
        reasons.append("constraint provider work history is incomplete")
    provider_work = (
        0.0
        if constraint_work.get("total") is None
        else float(constraint_work["total"])
    )
    natural_work = float(evidence.get("natural_load_work", 0.0))
    stored_change = float(evidence.get("stored_energy_change", 0.0))
    external_work = natural_work + provider_work
    balance_error = external_work - stored_change
    scale = max(abs(external_work), abs(stored_change), 1.0e-30)
    relative_error = abs(balance_error) / scale
    record = {
        **evidence,
        "status": "complete" if not reasons else "unavailable",
        "reason": None if not reasons else "; ".join(reasons),
        "prescribed_motion_work": 0.0 if recorder.zero_prescribed_motion else None,
        "provider_constraint_work": provider_work,
        "external_work": external_work,
        "energy_balance_error": balance_error,
        "relative_energy_balance_error": relative_error,
        "reaction_scope": "accepted nonlinear natural and provider-dual paths",
    }
    result.metadata["static_work"] = record
    if record["status"] != "complete":
        return
    quantities = {
        "natural_load_work": natural_work,
        "provider_constraint_work": provider_work,
        "external_work": external_work,
        "stored_energy_change": stored_change,
        "energy_balance_error": balance_error,
        "relative_energy_balance_error": relative_error,
    }
    quantities.update(evidence.get("stored_energy_components", {}))
    result.add_quantities(quantities, kind="diagnostic")


def from_affine_nonlinear_step(
    step,
    solution,
    *,
    output=None,
    fields=(),
    strict_output: bool = False,
    metadata=None,
):
    """Build a result with state, checkpoint and affine-dual evidence."""

    result = _base_nonlinear_result(
        step,
        solution,
        fields=fields,
        extra_metadata={"state": _state_summary(step.state_transaction)},
    )
    if step.state_transaction is not None and hasattr(
        step.state_transaction, "populate_result"
    ):
        step.state_transaction.populate_result(result)
    for checkpoint in step.checkpoints:
        result.add_checkpoint(checkpoint)
    _add_affine_constraint_evidence(step, result)
    _add_affine_material_energy(step, result)
    add_execution_trace(result, step.execution_events)
    return complete_result(
        step,
        result,
        output=output,
        strict_output=strict_output,
        metadata=metadata,
    )


def _add_affine_material_energy(step, result):
    """Combine observed energy changes with the existing accepted work paths."""
    recorder = step.accepted_history_recorders.get("material_energy")
    if recorder is None:
        if hasattr(step, "material_energy_scope"):
            result.metadata["mechanical_energy_ledger"] = {
                "status": "unavailable", "reason": step.material_energy_scope,
                "automatic_energy_verification": False,
            }
        return
    frames = recorder.frames
    reasons = []
    if not recorder.complete or not frames or frames[0].index != 0:
        reasons.append("Initial or earlier accepted energy evidence is missing.")
    if not frames or frames[-1].index != len(step.accepted_increments) or abs(
        frames[-1].factor - step.accepted_load_factor
    ) > 1e-12:
        reasons.append("Energy evidence does not end at the accepted boundary.")
    affine = result.metadata.get("affine_constraint_path_work", {})
    if affine.get("status") != "complete":
        reasons.append("Affine prescribed-motion work history is incomplete.")
    moving = any(getattr(operator, "has_prescribed_motion", False)
                 for operator in step.full_space_operators)
    tool = result.metadata.get("affine_operator_path_work", {})
    if moving and tool.get("status") != "complete":
        reasons.append("Moving-tool work history is incomplete.")
    ledger = {"status": "unavailable" if reasons else "complete",
              "reason": "; ".join(reasons) if reasons else None,
              "integration": "accepted_path_trapezoidal",
              "roles": dict(recorder.roles), "sample_count": len(frames),
              "scope": "primal_material_and_physical_penalty_energy",
              "automatic_energy_verification": False,
              "balance": "affine_work + tool_work - change_of_recorded_energy_components"}
    result.metadata["mechanical_energy_ledger"] = ledger
    if not frames:
        return
    for column, (name, role) in enumerate(recorder.roles.items()):
        values = tuple(frame.values[column] for frame in frames)
        result.add_history(name, tuple(f.factor for f in frames), values,
                           abscissa_name="load_factor", abscissa_unit="1",
                           description=f"Accepted {role} energy component; not an automatic verification claim.")
        # Contact/friction quantities may already have been published by their
        # Operator. The recorder adds histories, not a competing definition.
        if name not in result.quantities:
            result.add_quantity(name, values[-1], kind="diagnostic")
    if reasons:
        return
    changes = {name: frames[-1].values[i] - frames[0].values[i]
               for i, name in enumerate(recorder.roles)}
    tool_work = sum(tool.get("channels", {}).values()) if moving else 0.
    external = float(affine["value"]) + float(tool_work)
    internal = sum(changes.values())
    residual = external - internal
    ledger.update(initial_components=dict(zip(recorder.roles, frames[0].values, strict=True)),
                  component_changes=changes, affine_path_work=float(affine["value"]),
                  tool_work=float(tool_work), external_work=external,
                  internal_energy_change=internal, mechanical_energy_residual=residual,
                  relative_mechanical_energy_residual=abs(residual) / max(abs(external), abs(internal), 1e-30))
    result.add_quantities({name: ledger[name] for name in (
        "external_work", "internal_energy_change", "mechanical_energy_residual",
        "relative_mechanical_energy_residual")}, kind="diagnostic")


def _base_nonlinear_result(
    step,
    solution,
    *,
    fields=(),
    extra_metadata=None,
):
    generated = (
        () if step.result_field_factory is None else tuple(step.result_field_factory())
    )
    primary = solution if not generated else generated[0]
    selected_metadata = {
        "problem": step.summary(),
        "solve": step.last_solve_info.as_dict(),
    }
    if extra_metadata:
        selected_metadata.update(dict(extra_metadata))
    result = from_solution(primary, name=step.name, metadata=selected_metadata)
    for generated_field in generated[1:]:
        result.add_field(
            getattr(generated_field, "name", type(generated_field).__name__),
            generated_field,
            location=field_location(generated_field),
            processing=generated_field_processing(step, generated_field),
        )
    for selected in fields:
        function = field_api.unwrap(selected)
        result.add_field(
            getattr(function, "name", type(function).__name__),
            function,
            location=field_location(function),
        )
    return result


def _add_affine_constraint_evidence(step, result) -> None:
    contacts = getattr(step, "contact_providers", None)
    if contacts is None:
        contact = getattr(step, "contact_provider", None)
        contacts = () if contact is None else (contact,)
    assets = (step.constraint, *contacts)
    provider_duals = constraint_api.collect_provider_duals(
        assets,
        step,
    )
    work_evidence = _add_affine_path_work(step, result)
    if any(
        getattr(operator, "has_prescribed_motion", False)
        for operator in step.full_space_operators
    ):
        work_evidence = (*work_evidence, *_add_affine_operator_path_work(
            step, result,
        ))
    if contacts:
        contact_potential = 0.0
        contact_potential_available = True
        friction_dissipation = 0.0
        friction_release = 0.0
        has_friction = False
        point_records = []
        face_records = []
        for contact in contacts:
            contact_contribution = contact.evaluate()
            if not getattr(contact, "physical_contact_potential_available", True):
                contact_potential_available = False
                point_evidence = contact.current_point_diagnostics()
                point_records.append({"constraint": contact.name, **point_evidence})
                for name in (
                    "active_point_count", "active_reference_area",
                    "maximum_pressure", "maximum_penetration",
                ):
                    result.add_quantity(
                        f"{contact.name}_{name}", point_evidence[name], kind="diagnostic",
                    )
                if not contact.has_prescribed_motion:
                    work_evidence = (*work_evidence, constraint_api.constraint_work(
                        contact, value=0., integration="fixed_rigid_surface_zero_coordinate",
                        sample_count=len(step.accepted_increments) + 1,
                        role="contact_constraint", source="fixed_normal_contact_constraint",
                    ))
                _add_affine_normal_work(step, contact, result)
                continue
            if hasattr(contact, "current_face_diagnostics"):
                contact_potential += contact_contribution.potential_energy
                evidence = contact.current_face_diagnostics()
                face_records.append({"constraint": contact.name, **evidence})
                result.add_quantity(
                    f"{contact.name}_active_reference_area",
                    sum(evidence["active_reference_areas"]),
                    kind="diagnostic",
                    description="Certified active P1 boundary-face reference area.",
                )
                if not contact.has_prescribed_motion:
                    work_evidence = (*work_evidence, constraint_api.constraint_work(
                        contact,
                        value=0.0,
                        integration="fixed_rigid_surface_zero_coordinate",
                        sample_count=len(step.accepted_increments) + 1,
                        role="contact_constraint",
                        source="rigid_penalty_potential",
                    ))
                continue
            contact_potential += contact_contribution.potential_energy
            point_evidence = contact.current_point_diagnostics()
            point_records.append({
                "constraint": contact.name, **point_evidence,
            })
            for name in (
                "active_point_count", "active_reference_area",
                "maximum_pressure", "maximum_penetration",
            ):
                result.add_quantity(
                    f"{contact.name}_{name}", point_evidence[name],
                    kind="diagnostic",
                )
            initial = point_evidence["initial_contact"]
            result.add_quantity(
                f"{contact.name}_initial_maximum_penetration",
                initial["maximum_penetration"],
                kind="diagnostic",
                description=(
                    "Reference-trace sampled initial overlap; no mesh or "
                    "rigid tool adjustment was applied."
                ),
            )
            if initial["face_wise_bound_certified"]:
                result.add_quantity(
                    f"{contact.name}_initial_maximum_penetration_bound",
                    initial["maximum_penetration_bound"],
                    kind="diagnostic",
                    description=(
                        "Certified face-wise initial penetration bound for an "
                        "admitted first-order rigid geometry; see the recorded "
                        "bound method."
                    ),
                )
            if "sampled_mixed_feature_slave_faces" in point_evidence:
                result.add_quantity(
                    f"{contact.name}_sampled_mixed_feature_slave_faces",
                    point_evidence["sampled_mixed_feature_slave_faces"],
                    kind="diagnostic",
                    description=(
                        "Observed mixed-feature slave faces at accepted "
                        "quadrature; not a certified transition integral."
                    ),
                )
            if contact_contribution.friction_assembly is not None:
                has_friction = True
                friction_dissipation += (
                    contact_contribution.friction_assembly.cumulative_dissipation
                )
                friction_release += (
                    contact_contribution.friction_assembly.cumulative_separation_release
                )
            if not contact.has_prescribed_motion:
                work_evidence = (*work_evidence, constraint_api.constraint_work(
                    contact,
                    value=0.0,
                    integration="fixed_rigid_surface_zero_coordinate",
                    sample_count=len(step.accepted_increments) + 1,
                    role="contact_constraint",
                    source="rigid_penalty_potential",
                ))
        if contact_potential_available:
            result.add_quantity(
                "contact_potential", contact_potential,
                kind="diagnostic",
                description="Recoverable rigid penalty contact potential.",
            )
        if point_records:
            result.metadata["rigid_contact_point_diagnostics"] = (
                point_records[0] if len(point_records) == 1
                else tuple(point_records)
            )
        if face_records:
            result.metadata["rigid_contact_face_diagnostics"] = (
                face_records[0] if len(face_records) == 1
                else tuple(face_records)
            )
            recorder = step.accepted_history_recorders.get("contact_faces")
            if recorder is not None:
                result.metadata["rigid_contact_face_path"] = recorder.evidence()
            else:
                result.metadata["rigid_contact_face_path"] = {
                    "schema": "agentfem.contact-face-path.v1",
                    "complete": False,
                    "accepted_station_count": len(step.accepted_increments) + 1,
                    "pairs": (),
                }
        # The accepted observer shares the affine material/Operator rollback
        # and checkpoint boundary. A manually composed older problem without
        # it retains an explicitly incomplete final-sample fallback.
        polyhedral_records = tuple(
            record for record in point_records
            if "sampled_mixed_feature_slave_faces" in record
        )
        if polyhedral_records:
            recorder = step.accepted_history_recorders.get("contact_features")
            if recorder is not None:
                result.metadata["rigid_contact_feature_path"] = recorder.evidence()
            else:
                result.metadata["rigid_contact_feature_path"] = {
                    "schema": "agentfem.contact-feature-path.v1",
                    "complete": False,
                    "accepted_station_count": len(step.accepted_increments) + 1,
                    "pairs": tuple({
                        "constraint": record["constraint"],
                        "accepted_station_count": 1,
                        "maximum_sampled_mixed_feature_slave_faces": int(
                            record["sampled_mixed_feature_slave_faces"]
                        ),
                        "maximum_active_edge_points": int(
                            record.get("active_feature_counts", {}).get("edge", 0)
                        ),
                        "maximum_active_vertex_points": int(
                            record.get("active_feature_counts", {}).get("vertex", 0)
                        ),
                        "all_observed_integrals_certified": bool(
                            record["feature_transition_integral_certified"]
                        ),
                    } for record in polyhedral_records),
                }
        if has_friction:
            result.add_quantity(
                "friction_dissipation", friction_dissipation,
                kind="diagnostic",
                description="Accepted cumulative Coulomb sliding dissipation.",
            )
            result.add_quantity(
                "friction_separation_release", friction_release,
                kind="diagnostic",
                description="Accepted cumulative released tangential penalty energy.",
            )
    result.metadata["constraint_balance_contract"] = (
        constraint_api.constraint_balance_contract(
            assets,
            provider_duals=provider_duals,
            provider_work=work_evidence,
        )
    )
    result.metadata["constraint_duals"] = tuple(
        item.summary() for item in provider_duals
    )
    result.metadata["constraint_work_evidence"] = tuple(
        item.summary() for item in work_evidence
    )
    affine_duals = tuple(
        dual for dual in provider_duals
        if dual.constraint_name == step.constraint.name
    )
    if len(affine_duals) == 1:
        dual = affine_duals[0]
        result.add_quantities(
            {
                "affine_path_generalized_reaction": float(dual.force[0]),
                "affine_constraint_force_resultant": dual.resultant,
            },
            kind="diagnostic",
            descriptions={
                "affine_path_generalized_reaction": (
                    "Virtual work of the converged full residual against a "
                    "unit increment of the prescribed affine path."
                ),
                "affine_constraint_force_resultant": (
                    "Physical-space resultant of the converged displacement "
                    "residual owned by the affine constraint provider."
                ),
            },
        )


def _add_affine_normal_work(step, contact, result):
    """Publish signed normal work without inventing a contact spring energy."""

    key = f"normal_contact_work:{contact.name}"
    recorder = step.accepted_history_recorders.get(key)
    if recorder is None:
        result.metadata[key] = {
            "status": "unavailable", "reason": "No accepted fixed-normal work history.",
            "automatic_energy_verification": False,
        }
        return
    result.metadata[key] = {
        **recorder.summary(), "status": "complete" if recorder.complete else "incomplete",
        "scope": "signed_relative_work_not_stored_energy_or_dissipation",
    }
    if not recorder.complete:
        return
    rows = recorder.records
    for field, suffix, description in (
        ("work", "relative_work", "Signed accepted normal contact work relative to the tool."),
        ("absolute_bound", "absolute_work_bound", "Absolute bound on discrete endpoint work, not time error."),
        ("open_gap_work", "open_gap_work", "Signed accepted normal work associated with open-gap change."),
    ):
        result.add_history(
            f"{contact.name}_normal_{suffix}",
            [row["factor"] for row in rows], [row[field] for row in rows],
            abscissa_name="load_factor", abscissa_unit="1", description=description,
        )


def _add_affine_path_work(step, result) -> tuple[object, ...]:
    history = tuple(step.constraint_dual_history.records)
    complete = bool(
        len(history) >= 2
        and abs(float(history[0]["load_factor"])) <= 1.0e-12
        and abs(float(history[-1]["load_factor"]) - step.accepted_load_factor)
        <= 1.0e-12
    )
    contract = {
        "status": "complete" if complete else "unavailable",
        "sample_count": len(history),
        "integration": "accepted_path_trapezoidal",
        "reason": (
            None
            if complete
            else "Accepted generalized-force history does not start at zero."
        ),
    }
    result.metadata["affine_constraint_path_work"] = contract
    if not complete:
        return ()
    factors = step.constraint_dual_history.factors
    forces = step.constraint_dual_history.forces
    path_work = step.constraint_dual_history.work()
    result.add_history(
        "affine_path_generalized_reaction",
        factors,
        forces,
        abscissa_name="load_factor",
        abscissa_unit="1",
        description=(
            "Full-residual generalized reaction conjugate to the accepted "
            "affine path coordinate."
        ),
    )
    result.add_history(
        "affine_path_outgoing_generalized_reaction",
        factors,
        step.constraint_dual_history.outgoing_forces,
        abscissa_name="load_factor",
        abscissa_unit="1",
        description=(
            "Right-sided generalized reaction at affine path knots; equal to "
            "the incoming value on a smooth path."
        ),
    )
    result.add_quantity(
        "affine_constraint_path_work",
        path_work,
        kind="diagnostic",
        description=(
            "Trapezoidal work of the affine generalized reaction over all "
            "accepted load-path increments."
        ),
    )
    contract["value"] = path_work
    return (
        constraint_api.constraint_work(
            step.constraint,
            value=path_work,
            integration="accepted_path_trapezoidal",
            sample_count=len(history),
            role="mpc_constraint",
            source=str(history[-1]["source"]),
            diagnostics={
                "accepted_factor": float(step.accepted_load_factor),
                "segment_count": len(history) - 1,
            },
        ),
    )


def _add_affine_operator_path_work(step, result) -> tuple[object, ...]:
    """Publish only accepted work of load-dependent full-space Operators."""

    history = step.operator_dual_history
    if not history.complete(accepted_factor=step.accepted_load_factor):
        result.metadata["affine_operator_path_work"] = {
            "status": "unavailable",
            "reason": "Moving-Operator dual history lacks the accepted zero-to-end path.",
            "sample_count": len(history.records),
        }
        return ()
    assets = {operator.name: operator for operator in step.full_space_operators}
    work_evidence = []
    values = {}
    for name in history.constraint_names:
        channel = history.channel(name)
        if channel["coordinate"] is None:
            raise RuntimeError(
                f"Moving Operator {name!r} did not publish a work coordinate."
            )
        work = history.work(name)
        prefix = name.lower().replace(" ", "_")
        result.add_history(
            f"{prefix}_generalized_force", history.factors, channel["force"],
            abscissa_name="load_factor",
            abscissa_unit="1",
            description="Accepted work-conjugate rigid-tool force and moment.",
        )
        result.add_history(
            f"{prefix}_generalized_coordinate", history.factors,
            channel["coordinate"], abscissa_name="load_factor",
            abscissa_unit="1",
            description="Accepted rigid-tool translation and rotation coordinate.",
        )
        result.add_quantity(
            f"{prefix}_path_work", work, kind="diagnostic",
            description="Trapezoidal generalized tool work along accepted increments.",
        )
        work_evidence.append(constraint_api.constraint_work(
            assets[name], value=work,
            integration="accepted_force_coordinate_trapezoidal",
            sample_count=len(history.records), role=channel["role"],
            source=channel["source"],
        ))
        values[name] = work
    result.metadata["affine_operator_path_work"] = {
        "status": "complete", "sample_count": len(history.records),
        "integration": "accepted_force_coordinate_trapezoidal",
        "channels": values,
    }
    return tuple(work_evidence)


def _state_summary(transaction):
    if transaction is None:
        return None
    if hasattr(transaction, "summary"):
        return transaction.summary()
    return {"kind": type(transaction).__name__}


__all__ = ()
