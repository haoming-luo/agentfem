# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private result assembly for the common linear analysis Step."""

from __future__ import annotations

from .._model_support import describe_record as _describe_asset
from .. import constraints as constraint_api
from .. import fields as field_api
from ._field_metadata import field_location, projected_field_processing, primary_subfield_processing
from ._problem import _solution_result
from .lifecycle import complete_result
from .quantities import static_force_balance, static_work_balance


def from_analysis_step(
    step,
    solution,
    *,
    output=None,
    fields=(),
    field_variables=None,
    strict_output: bool = False,
    metadata=None,
    moment_reference=None,
):
    """Build and complete a result from an already solved analysis Step.

    The procedure layer supplies the converged field.  This private result
    boundary owns field records, constraint-dual evidence, static balance
    diagnostics, and output completion without mutating solver state.
    """

    if fields and field_variables is not None:
        raise ValueError("Choose explicit live fields or field_variables, not both.")
    from ._thin_structure import primary_fields, section_fields, field_unit
    physical_fields = primary_fields(step, solution)
    primary = solution if physical_fields is None else physical_fields[0]
    # A general three-channel field on a planar line could store any
    # combination of generalized unknowns. Do not infer Cartesian units.
    undeclared = (
        physical_fields is None and getattr(solution, "ufl_shape", ()) == (3,)
        and solution.function_space.mesh.topology.dim == 1
        and solution.function_space.mesh.geometry.dim == 2
        and getattr(step.study, "is_solid_mechanics", False)
        and getattr(step.system.stiffness, "kind", None) not in {"projection", "elastic_joint"}
    )
    if undeclared:
        # Keep the solver-owned field intact. Use the same opt-out as named
        # mixed components so the writer never advertises a false displacement.
        primary = solution.copy()
        primary.name = solution.name
        primary._agentfem_processing = {
            **getattr(solution, "_agentfem_processing", {}), "warp_compatible": False,
        }
    if field_variables is not None and physical_fields is None and (
        undeclared or step.result_field_factory is None
    ):
        raise ValueError(
            "This analysis step does not provide declarative derived fields."
        )
    generated = ()
    if not fields and physical_fields is not None:
        generated = section_fields(step, solution, field_variables)
    elif not fields and not undeclared and step.result_field_factory is not None:
        generated = tuple(step.result_field_factory(field_variables))
    generated_ids = {id(item) for item in generated}
    selected_fields = tuple(fields) if fields else (primary, *generated)
    if physical_fields is not None:
        selected_fields = (*physical_fields[1:], *selected_fields)
    if not selected_fields:
        selected_fields = (solution,)
    named_heat = (getattr(step.study, "is_heat_transfer", False)
                  and getattr(step.problem.unknown, "kind", None) == "mixed_scalar")
    result = _solution_result(
        step.problem if named_heat else None,
        primary,
        name=step.name,
        unit=None if undeclared else step.result_units.get("primary"),
        metadata={
            "step": step.summary(),
            "study": (_describe_asset(step.study) if step.study is not None else None),
        },
    )
    for item in selected_fields:
        function = field_api.unwrap(item)
        if function is primary or (undeclared and function is solution):
            continue
        is_subfield = physical_fields is not None and function is physical_fields[1]
        result.add_field(
            getattr(function, "name", type(function).__name__),
            function,
            unit=(field_unit(step, function.name) if physical_fields is not None
                  and (is_subfield or id(item) in generated_ids)
                  else step.result_units.get(getattr(function, "name", ""))),
            location=field_location(function),
            description=(
                "Constitutive result projected to a discontinuous finite-"
                "element space; no nodal extrapolation or interelement "
                "smoothing is applied."
                if id(item) in generated_ids
                else ""
            ),
            processing=(
                {
                    **projected_field_processing(function),
                    **dict(getattr(function, "_agentfem_processing", {})),
                }
                if id(item) in generated_ids else
                primary_subfield_processing(function) if is_subfield else None
            ),
        )
    is_static_solid = bool(
        physical_fields is None
        and step.study is not None
        and getattr(step.study, "is_solid_mechanics", False)
        and len(tuple(getattr(solution, "ufl_shape", ()))) == 1
    )
    if undeclared:
        result.metadata["static_equilibrium"] = {
            "status": "unavailable",
            "reason": "Declare stiffness kind='planar_frame' for planar line DOFs (Ux, Uy, Rz).",
        }
    elif is_static_solid and getattr(step.system.stiffness, "kind", None) == "projection":
        result.metadata["static_equilibrium"] = {
            "status": "not_applicable", "reason": "Projection, not force equilibrium."}
    elif is_static_solid:
        _add_static_balance_evidence(step, result)
    elif physical_fields is not None:
        # Work pairs all generalized DOFs with their conjugate loads; do not
        # label a six-channel force/moment sum as a Cartesian force vector.
        work = static_work_balance(step.problem)
        result.add_quantities({
            "strain_energy": work.strain_energy,
            "external_work": work.external_work,
            "energy_balance_error": work.balance_error,
        }, kind="diagnostic", units=step.result_units)
        result.metadata["static_work"] = work.as_dict()
        result.metadata["thin_structure"] = {
            "operator": step.system.stiffness.kind,
            "translation": "U",
            "section_kinematics": physical_fields[1].name,
            "kinematics": "small_rotation",
            "generalized_state_unchanged": True,
        }
        from ._thin_structure import add_beam_balance
        add_beam_balance(step, solution, result, moment_reference=moment_reference)
    return complete_result(
        step,
        result,
        output=output,
        strict_output=strict_output,
        metadata=metadata,
    )


def _add_static_balance_evidence(step, result) -> None:
    callback_duals = ()
    if step.constraint_dual_provider is not None:
        callback_duals = tuple(step.constraint_dual_provider(step.problem) or ())
    provider_duals = constraint_api.collect_provider_duals(
        step.constraint_assets,
        step.problem,
        extra=callback_duals,
    )
    balance_contract = constraint_api.constraint_balance_contract(
        step.constraint_assets,
        provider_duals=provider_duals,
    )
    result.metadata["constraint_balance_contract"] = balance_contract
    result.metadata["constraint_duals"] = tuple(
        item.summary() for item in provider_duals
    )
    for item in provider_duals:
        distribution = item.distribution
        if distribution is None:
            continue
        result.add_field(
            getattr(distribution, "name", f"{item.constraint_name}_reaction"),
            distribution,
            location="nodes",
            description=(
                "Provider-owned nodal reaction distribution reconstructed from "
                "the converged constraint dual."
            ),
            processing={
                "source": item.source,
                "constraint": item.constraint_name,
                "role": item.role,
                "method": "provider_dual_reaction_distribution",
            },
        )
    try:
        equilibrium = static_force_balance(
            step.problem,
            axisymmetric=getattr(step.study, "assumption", None) == "axisymmetric",
            cartesian_moment=(getattr(step.study, "analysis", None) == "linear_static" and
                              getattr(step.study, "assumption", None) in (None, "plane_strain", "plane_stress")),
            constraints=step.constraint_assets,
            provider_duals=provider_duals,
        )
    except NotImplementedError as exc:
        equilibrium = None
        result.metadata["static_equilibrium"] = {
            "status": "unavailable",
            "reason": str(exc),
            "reaction_scope": balance_contract["reaction_scope"],
        }
    try:
        work = static_work_balance(
            step.problem,
            constraints=step.constraint_assets,
            provider_duals=provider_duals,
        )
    except NotImplementedError as exc:
        work = None
        result.metadata["static_work"] = {
            "status": "unavailable",
            "reason": str(exc),
        }
    if equilibrium is not None:
        result.add_quantities(
            {
                "external_force_resultant": equilibrium.external,
                "reaction_force_resultant": equilibrium.reaction,
                **({"elastic_support_force_resultant": equilibrium.elastic_support,
                    "strong_reaction_force_resultant": (equilibrium.reaction
                        - equilibrium.elastic_support - equilibrium.provider_reaction)}
                   if equilibrium.elastic_support is not None else {}),
                "provider_reaction_force_resultant": equilibrium.provider_reaction,
                "force_balance_residual": equilibrium.residual,
                "relative_force_balance_error": equilibrium.relative_error,
            },
            kind="diagnostic",
            units=step.result_units,
            descriptions={
                "external_force_resultant": (
                    "Resultant of the assembled linear-system right-hand side."
                ),
                "reaction_force_resultant": (
                    "Resultant of all declared constraint reactions included "
                    "by the balance contract."
                ),
                "provider_reaction_force_resultant": (
                    "Physical-space resultant supplied by MPC, weak, or "
                    "contact providers."
                ),
                "force_balance_residual": (
                    "Axial reaction plus external axial force; radial variation is not rigid."
                    if equilibrium.axial_only else "Reaction plus external-force resultant."),
                "relative_force_balance_error": (
                    "Norm of the global force-balance residual divided by the "
                    "largest assembled load/reaction magnitude before cancellation. "
                    "This global check does not replace local solver convergence."
                ),
            },
        )
        # Keep the published default observable list stable for datasets and
        # existing consumers. The balance record owns origin-specific evidence.
        evidence = equilibrium.as_dict()
        if equilibrium.moment is not None:
            evidence["moment_about_origin"] = {
                **equilibrium.moment, "unit": step.result_units.get("strain_energy"),
            }
        result.metadata["static_equilibrium"] = evidence
    if work is not None:
        if step.result_work_basis == "equivalent_eigenstrain":
            # The linear-system identity is useful but u.K.u/2 is not the
            # physical stored energy when the stress-free strain is nonzero.
            result.add_quantities(
                {
                    "quadratic_system_energy": work.strain_energy,
                    "equivalent_load_work": work.natural_load_work,
                    "prescribed_motion_work": work.prescribed_motion_work,
                    "provider_constraint_work": work.provider_constraint_work,
                    "algebraic_work_balance_error": work.balance_error,
                }, kind="diagnostic", units=step.result_units,
            )
            result.metadata["static_work"] = {
                "definition": "linear system quadratic identity with eigenstrain equivalent load",
                "physical_energy_balance": False,
                "quadratic_system_energy": work.strain_energy,
                "equivalent_load_work": work.natural_load_work,
                "algebraic_work_balance_error": work.balance_error,
                "physical_stored_energy_field": "SENER",
            }
            return
        result.add_quantities(
            {
                "strain_energy": work.strain_energy,
                "natural_load_work": work.natural_load_work,
                "prescribed_motion_work": work.prescribed_motion_work,
                "provider_constraint_work": work.provider_constraint_work,
                "external_work": work.external_work,
                "energy_balance_error": work.balance_error,
            },
            kind="diagnostic",
            units=step.result_units,
        )
        result.metadata["static_work"] = work.as_dict()


__all__ = ()
