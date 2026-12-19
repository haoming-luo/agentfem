# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit Hex8 dispatch and option contracts. Import numerical kernels only on demand."""

from ._step_provider_support import is_vector_target, normalize, procedure_method
from .step_providers import StepProvider


def _accepts_hex(model, request, *, kinematics):
    from .elements import UniformStrainHex8

    policy = request.option("element_policy")
    method = procedure_method(model, request)
    return (
        isinstance(policy, UniformStrainHex8)
        and policy.kinematics == kinematics
        and is_vector_target(request.target)
        and (
            method is None
            or normalize(method) in {"central_difference", "explicit_dynamics"}
        )
    )


def _accept_uniform_hex(model, request):
    return _accepts_hex(model, request, kinematics="small_strain")


def _accept_finite_uniform_hex(model, request):
    return _accepts_hex(model, request, kinematics="finite_strain")


def _lower_uniform_hex(model, request):
    from ._step_uniform_hex import lower

    return lower(model, request)


def _lower_finite_uniform_hex(model, request):
    from ._step_finite_uniform_hex import lower

    return lower(model, request)


def _accept_response_uniform_hex(model, request):
    from .constitutive import ExplicitUserMaterial

    return _accept_finite_uniform_hex(model, request) and any(
        isinstance(record.item, ExplicitUserMaterial) for record in model.materials
    )


def _lower_response_uniform_hex(model, request):
    from ._step_response_hex import lower

    return lower(model, request)


def explicit_hex_providers(option_contract):
    """Keep option order stable and prefer the more specific user-material route."""

    analyses = ("explicit_dynamics", "second_order_dynamics")
    procedure = "explicit/central_difference"
    required = ("element_policy", "dt", "steps")
    output_controls = (
        "save_every",
        "print_every",
        "history_every",
        "progress",
        "status_file",
        "checkpoint",
    )
    return (
        StepProvider(
            name="uniform_strain_hex8_explicit",
            analyses=analyses,
            accepts=_accept_uniform_hex,
            lower=_lower_uniform_hex,
            priority=180,
            description="Experimental small-strain elastic Hex8 with owned-cell MPI assembly; nonmatching interfaces remain serial.",
            procedure=procedure,
            option_contract=option_contract(
                "element_policy",
                "cohesive_force",
                "dt",
                "steps",
                *output_controls,
                required=required,
            ),
        ),
        StepProvider(
            name="response_material_hex8_explicit",
            analyses=analyses,
            accepts=_accept_response_uniform_hex,
            lower=_lower_response_uniform_hex,
            priority=182,
            description="Experimental serial response-only Hex8: translating rigid tools, plane friction with full Gauss traces and fixed mass; caller supplies the increment ceiling.",
            procedure=procedure,
            option_contract=option_contract(
                "element_policy",
                "dt",
                "steps",
                "time_increment_ceiling",
                "stress_free_initial_state",
                "bulk_viscosity",
                "mass_scaling_factor",
                "mass_scaling",
                "execution_kernel",
                "cohesive_force",
                "bond_contact_policy",
                "contact_trace_policy",
                "substep_policy",
                "material_storage",
                "contact_execution",
                "operator_increment_ceilings",
                *output_controls,
                "history",
                required=(
                    *required,
                    "time_increment_ceiling",
                    "stress_free_initial_state",
                ),
            ),
        ),
        StepProvider(
            name="finite_uniform_strain_hex8_explicit",
            analyses=analyses,
            accepts=_accept_finite_uniform_hex,
            lower=_lower_finite_uniform_hex,
            priority=181,
            description="Experimental finite Hex8 with one history material, declared spectral ceiling and same-partition restart.",
            procedure=procedure,
            option_contract=option_contract(
                "element_policy",
                "cohesive_force",
                "dt",
                "steps",
                *output_controls,
                "omega_squared_bound",
                "maximum_negative_growth_per_increment",
                required=required,
            ),
        ),
    )


__all__ = ()
