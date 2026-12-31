# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Built-in Step provider predicates, lowerers, and declarations.

The public provider protocol and deterministic registry live in
`step_providers`; this catalog owns only AgentFEM's built-in physics routes.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ._j2_integration_options import integration_rejection_reason as _finite_j2_integration_rejection_reason
from ._step_hex_providers import explicit_hex_providers as _explicit_hex_providers
from ._step_provider_support import (
    COMMON_STEP_OPTIONS as _COMMON_STEP_OPTIONS,
    all_materials_support as _all_materials_support,
    has_complete_linear_system as _has_complete_linear_system,
    is_scalar_target as _is_scalar_target,
    is_vector_target as _is_vector_target,
    normalize as _normalize,
    procedure_method as _procedure_method,
    registered_materials as _registered_materials,
    selected_material as _selected_material,
    supports_axisymmetric_elasticity as _supports_axisymmetric_elasticity,
    supports_conduction as _supports_conduction,
    supports_dynamics as _supports_dynamics,
    supports_elasticity as _supports_elasticity,
    supports_heat_capacity as _supports_heat_capacity,
    target_shape as _target_shape,
)
from .step_providers import (
    StepOptionContract,
    StepProvider,
    StepRequest,
    _ModelMaterialProvider,
    register_step_provider,
)


def _accept_shell_load(model, request):
    if getattr(getattr(model, "study", None), "assumption", None) != "shell":
        return False
    from .operators._shell_path import ShellLoadPath
    return (isinstance(request.target, ShellLoadPath)
            and _procedure_method(model, request) == "newton" and not _shell_rule_rejection(model, request))


def _shell_rule_rejection(model, request):
    if getattr(getattr(model, "study", None), "assumption", None) == "shell":
        from .boundary_models.shell_surface import _quadrature_rejection
        return _quadrature_rejection(model.domain, model.boundary_models)
    return None


def _lower_shell_load(model, request):
    from .operators._dkt_shell import DKTAssembly
    if isinstance(request.target, DKTAssembly):
        from ._step_dkt_shell import DKTLoadStep
        return model.add_step(DKTLoadStep(model, request))
    from ._step_plastic_shell import ShellLoadStep
    return model.add_step(ShellLoadStep(model, request))


def _accept_elastic_interface(model, request: StepRequest) -> bool:
    from ._nonmatching_force import NonmatchingCohesiveForce
    return (getattr(getattr(model, "study", None), "physics", None) == "solid_mechanics"
            and isinstance(request.option("cohesive_force"), NonmatchingCohesiveForce)
            and _is_vector_target(request.target)
            and _all_materials_support(model, request, _supports_elasticity))


def _lower_elastic_interface(model, request):
    from ._step_nonmatching import lower
    return lower(model, request)


def _model_material_rejection(model, request: StepRequest) -> str | None:
    """Here material= confirms an assignment; it cannot replace a partition."""

    selected = request.material
    if selected is None:
        return None
    records = getattr(model, "materials", ())
    if not records:
        return (
            "This Step cannot assign material=. Register it with model.material(...) "
            "or omit material= when supplying a complete operator system."
        )
    if len(records) != 1:
        return (
            "This Step cannot select one material= from multiple assignments. "
            "Omit material= to use the complete registered partition."
        )
    record = records[0]
    if selected is record.item or selected is getattr(record, "definition", None):
        return None
    return (
        "This Step cannot override the registered material. Omit material= or "
        "pass the registered definition or the behavior returned by model.material(...)."
    )


def _model_material_provider(*, accepts, description, methods=(), diagnose=None, **declaration):
    """Check the same Model assignments used by assembly and result recovery."""

    def matches_method(model, request):
        if not methods:
            return True
        method = _procedure_method(model, request)
        return (None if method is None else _normalize(method)) in methods

    def accepts_assignment(model, request):
        return (
            matches_method(model, request)
            and _model_material_rejection(model, request) is None
            and accepts(model, _ModelMaterialProvider.assembly_request(request))
        )

    def rejection_reason(model, request):
        if matches_method(model, request):
            return _model_material_rejection(model, request) or (
                diagnose(model, request) if diagnose else None)
        return None

    return _ModelMaterialProvider(
        accepts=accepts_assignment,
        rejection_reason=rejection_reason,
        description=(
            f"{description} material= can confirm the sole registered definition "
            "or behavior, not override the Model's material assignments."
        ),
        **declaration,
    )


def _linear_static_rejection(model, request):
    if getattr(model.study, "physics", None) == "heat_transfer":
        from ._step_builders_thermal import steady_heat_rejection
        if getattr(request.target, "kind", None) == "mixed_scalar":
            from .operators.thermal import _shell_rejection
            return _shell_rejection(model, request.target, request.options.get("K"),
                                    request.options.get("F"))
        return steady_heat_rejection(model, K=request.options.get("K"), F=request.options.get("F"))
    K = request.options.get("K")
    if getattr(K, "kind", None) == "line_shell":
        if K.operation != "primitive" or "axisymmetric" not in K.metadata:
            return "Use one unscaled line shell operator; specify E and thickness directly."
        assumption = "axisymmetric" if K.metadata["axisymmetric"] else "plane_stress"
        target = request.target
        if (model.study.dimension != 2 or model.study.assumption != assumption
                or target.space.mesh is not model.domain
                or K.expression.arguments() != (target.test, target.trial)):
            return f"Use the line shell field of a 2D {assumption} study."
        force = request.options.get("F")
        if model.materials or model.loads or model.eigenstrains or model.boundary_models:
            return "Supply the section in K and the line and end forces in F."
        if force is not None:
            if (getattr(force, "role", None) != "vector"
                    or force.expression.arguments() != (target.test,)):
                return "Supply a force vector on the line shell test space."
            terms = [force.summary()]
            while terms:
                term = terms.pop()
                if (term["operation"] == "primitive" and term["kind"] == "line_shell_load"
                        and term["metadata"].get("axisymmetric") != K.metadata["axisymmetric"]):
                    return "Line load and stiffness must use the same axisymmetry convention."
                terms.extend(child["operator"] for child in term["parts"])
        return None
    if getattr(request.target, "kind", None) != "shell":
        from .loads import NodalForce
        if any(isinstance(load, NodalForce) for load in model.loads):
            if request.options.get("F") is not None:
                return "Use registered nodal forces or an explicit F, not both."
            if (getattr(model.study, "physics", None) != "solid_mechanics"
                    or model.study.assumption not in (None, "three_dimensional", "plane_stress", "plane_strain")):
                return "Linear static vertex loads require a Cartesian solid."
        return None
    from .loads import _shell_load_rejection

    study = model.study
    if (study is None or study.physics != "solid_mechanics"
            or study.assumption != "shell" or study.dimension != 3):
        return "Use studies.static_solid(dimension=3, assumption='shell') with fields.shell."
    stiffness = request.options.get("K")
    if getattr(stiffness, "kind", None) != "linear_shell":
        return "Pass K=operators.linear_shell_operator(shell.trial, shell.test, ...)."
    if request.target.space.mesh is not model.domain or any(
            arg.ufl_function_space() != request.target.space for arg in stiffness.expression.arguments()):
        return "Use this model's shell field for both the stiffness and the target."
    if model.materials or model.eigenstrains or model.boundary_models:
        return "Specify the homogeneous section in K without extra materials, eigenstrains or contact."
    force = request.options.get("F")
    if force is not None:
        if model.loads:
            return "Use either registered shell loads or F, not both."
        if (getattr(force, "role", None) != "vector"
                or force.expression.arguments() != (request.target.test,)):
            return "Use a load vector F built on this model's shell test field."
        return None
    if not model.loads:
        return "Apply a shell edge moment, edge traction or force per midsurface area."
    from .loads import NodalForce
    for load in model.loads:
        if isinstance(load, NodalForce):
            if len(load.value) != 3:
                return "Linear shell nodal forces require three global force components."
            continue
        reason = _shell_load_rejection(load, model.domain)
        if reason:
            return reason
    return None


def _accept_linear_static(model, request: StepRequest) -> bool:
    study = getattr(model, "study", None)
    if request.target is None:
        return False
    physics = getattr(study, "physics", None)
    if _linear_static_rejection(model, request):
        return False
    if getattr(request.target, "kind", None) == "shell":
        return True
    if physics == "solid_mechanics":
        material_predicate = (
            _supports_axisymmetric_elasticity
            if getattr(study, "assumption", None) == "axisymmetric"
            else _supports_elasticity
        )
        return _is_vector_target(request.target) and (
            _has_complete_linear_system(request)
            or _all_materials_support(model, request, material_predicate)
        )
    if physics == "heat_transfer":
        if getattr(request.target, "kind", None) == "mixed_scalar":
            return True  # explicit shell, field and composed operators checked above
        return _is_scalar_target(request.target) and (
            request.options.get("K") is not None
            or _all_materials_support(model, request, _supports_conduction)
        )
    return False


def _accept_rigid_obstacle_contact(model, request: StepRequest) -> bool:
    from .boundary_models import RigidObstaclePenaltyContact
    from .constitutive.elasticity import ElasticIsotropicProperties

    study = getattr(model, "study", None)
    contacts = tuple(
        item
        for item in getattr(model, "boundary_models", ())
        if isinstance(item, RigidObstaclePenaltyContact)
    )
    return (
        getattr(study, "analysis", None) == "nonlinear_static"
        and getattr(study, "physics", None) == "solid_mechanics"
        and _is_vector_target(request.target)
        and len(contacts) == 1
        and len(tuple(getattr(model, "boundary_models", ()))) == 1
        # This Step assembles a *linear small-strain* bulk form. A generic
        # young/poisson duck type also matches finite-strain J2 and must not
        # steal its stateful provider merely because contact was declared.
        and _all_materials_support(
            model,
            request,
            lambda item: type(item) is ElasticIsotropicProperties,
        )
    )


def _lower_rigid_obstacle_contact(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    for key in ("K", "F", "material", "method", "output", "history"):
        options.pop(key, None)
    name = options.pop("name", None) or "rigid_obstacle_contact"
    return _step_builders.rigid_obstacle_contact(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _lower_linear_static(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    options.pop("material", None)
    # Completion belongs to solve_result(), not the numerical constructor.
    # The registry binds the original request in StepExecutionContext.
    options.pop("output", None)
    name = options.pop("name", None) or "linear_static"
    return _step_builders.linear_static(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _accept_coupled_thermoelastic(model, request: StepRequest) -> bool:
    study = getattr(model, "study", None)
    return (
        getattr(study, "physics", None) == "multiphysics"
        and getattr(study, "assumption", None) == "small_strain_thermoelasticity"
        and getattr(study, "dimension", None) == 3
        and _is_vector_target(request.target)
        and _procedure_method(model, request) == "staggered_implicit_euler"
    )


def _lower_coupled_thermoelastic(model, request):
    from ._step_builders_coupled import thermoelastic
    return thermoelastic(model, request)


def _steady_nonlinear_heat_rejection(model, request):
    if getattr(model.study, "physics", None) == "heat_transfer":
        if request.options.get("K") is not None or request.options.get("F") is not None:
            return "Nonlinear steady heat uses registered conductivity and thermal loads, not explicit K/F."
    return None


def _accept_steady_nonlinear_heat(model, request):
    return (getattr(model.study, "physics", None) == "heat_transfer"
            and request.target is not None and _is_scalar_target(request.target)
            and not _steady_nonlinear_heat_rejection(model, request)
            and _all_materials_support(model, request, _supports_conduction))


def _lower_steady_nonlinear_heat(model, request):
    from ._step_builders_thermal import nonlinear_steady_heat

    return nonlinear_steady_heat(
        model, target=request.target, constraints=request.options.get("constraints"),
        name=request.options.get("name") or "steady_heat_transfer",
        solver_options=request.options.get("solver_options"),
    )


def _accept_transient_heat(model, request: StepRequest) -> bool:
    return (
        request.target is not None
        and _is_scalar_target(request.target)
        and getattr(getattr(model, "study", None), "physics", None) == "heat_transfer"
        and _all_materials_support(model, request, _supports_conduction)
        and _all_materials_support(model, request, _supports_heat_capacity)
        and _transient_heat_rejection(model, request) is None
    )


def _transient_heat_rejection(model, request: StepRequest) -> str | None:
    if getattr(getattr(model, "study", None), "physics", None) != "heat_transfer":
        return None
    if request.option("Q") is not None and request.option("F") is not None:
        return "Pass Q= or F= for the transient heat source, not both."
    from ._step_builders_thermal import _uses_enthalpy, heat_operator_rejection

    materials = _registered_materials(model, request)
    if (request.procedure is not None and request.procedure.algorithm == "implicit_euler"
            and request.procedure.nonlinear != _uses_enthalpy(materials)):
        return "Implicit Euler nonlinear flag conflicts with the selected thermal material."
    source = request.option("Q") if request.option("Q") is not None else request.option("F")
    return heat_operator_rejection(materials, C=request.option("C"), K=request.option("K"),
                                   Q=source, study=model.study)


def _lower_transient_heat(model, request: StepRequest):
    from . import _step_builders

    options = request.lowering_options("F", "output", "history")
    if request.option("F") is not None:
        options["Q"] = request.option("F")
    name = options.pop("name", None) or "transient_heat"
    return _step_builders.heat_transfer(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _accept_neo_hookean(model, request: StepRequest) -> bool:
    from .constitutive import hyperelasticity

    study = getattr(model, "study", None)
    material = _selected_material(model, request)
    supported_kinematics = hyperelasticity.supports_hyperelastic_study(
        material,
        dimension=getattr(study, "dimension", 0),
        assumption=getattr(study, "assumption", None),
    )
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and _is_vector_target(request.target)
        and supported_kinematics
        and hyperelasticity.is_finite_strain_hyperelastic(material)
    )


def _accept_geometric_elasticity(model, request: StepRequest) -> bool:
    from .constitutive.geometric_elasticity import SaintVenantKirchhoffProperties

    return isinstance(
        _selected_material(model, request), SaintVenantKirchhoffProperties
    ) and _accept_neo_hookean(model, request)


def _accept_fabric_membrane(model, request: StepRequest) -> bool:
    from .constitutive.fabric import DecoupledFabricSurface, FabricStack

    study = getattr(model, "study", None)
    return (
        getattr(study, "analysis", None) == "nonlinear_static"
        and getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "dimension", None) == 2
        and getattr(study, "assumption", None) == "membrane"
        and _target_shape(request.target) == (2,)
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, (DecoupledFabricSurface, FabricStack)),
        )
    )


def _accept_mixed_neo_hookean(model, request: StepRequest) -> bool:
    from .constitutive.hyperelasticity import MixedNeoHookeanProperties

    study = getattr(model, "study", None)
    supported_kinematics = getattr(study, "dimension", None) == 3 or (
        getattr(study, "dimension", None) == 2
        and getattr(study, "assumption", None) == "plane_strain"
    )
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(request.target, "kind", None) == "displacement_pressure"
        and supported_kinematics
        and isinstance(
            _selected_material(model, request),
            MixedNeoHookeanProperties,
        )
    )


def _j2_preconditions(model, request: StepRequest) -> bool:
    from .constitutive.plasticity import (
        ChabocheCombinedHardening,
        _J2IsotropicHardening,
    )

    study = getattr(model, "study", None)
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and _is_vector_target(request.target)
        and (
            getattr(study, "dimension", None) == 3
            or (
                getattr(study, "dimension", None) == 2
                and getattr(study, "assumption", None) in ("axisymmetric", "plane_strain", "plane_stress")
            )
        )
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(
                item,
                (_J2IsotropicHardening, ChabocheCombinedHardening),
            ),
        )
    )


def _accept_j2(model, request: StepRequest) -> bool:
    return _j2_preconditions(model, request) and not getattr(model, "boundary_models", ())


def _small_strain_material_preconditions(model, request: StepRequest) -> bool:
    from .constitutive.small_strain_user_material import (
        SmallStrainUserMaterial, _matches_small_strain_kinematics,
    )

    study = getattr(model, "study", None)
    material = _selected_material(model, request)
    return (
        getattr(study, "analysis", None) == "nonlinear_static"
        and getattr(study, "physics", None) == "solid_mechanics"
        and _matches_small_strain_kinematics(
            material, getattr(study, "dimension", None), getattr(study, "assumption", None)
        )
        and _is_vector_target(request.target)
        and isinstance(material, SmallStrainUserMaterial)
    )


def _accept_small_strain_material(model, request: StepRequest) -> bool:
    return (
        _small_strain_material_preconditions(model, request)
        and not getattr(model, "boundary_models", ())
    )


def _finite_strain_user_material_preconditions(model, request: StepRequest) -> bool:
    from .constitutive import FiniteStrainJ2Logarithmic
    from .constitutive.user_material import UserMaterial, MaterialTangentConvention

    study = getattr(model, "study", None)
    providers = _registered_materials(model, request)
    return (
        getattr(study, "analysis", None) == "nonlinear_static"
        and getattr(study, "physics", None) == "solid_mechanics"
        and _is_vector_target(request.target)
        and bool(providers)
        # Dedicated J2 and small-strain providers keep their own admission rules.
        and all(isinstance(m, UserMaterial) and not isinstance(m, FiniteStrainJ2Logarithmic)
                and isinstance(m.tangent_convention, MaterialTangentConvention)
                and m.tangent_convention.kinematic_measure != "small_strain"
                for m in providers)
    )


def _finite_strain_user_material_rejection(model, request: StepRequest):
    if not _finite_strain_user_material_preconditions(model, request):
        return None
    from . import constraints as constraint_api, loads as load_api
    from .constitutive.user_material import MaterialTangentConvention

    if any(m.tangent_convention != MaterialTangentConvention.first_piola_deformation_gradient()
           for m in _registered_materials(model, request)):
        return "AFM-USER-FINITE-TANGENT: the implicit route requires reference 9x9 dP/dF."
    domain = getattr(getattr(getattr(request.target, "value", None), "function_space", None), "mesh", None)
    if domain is None:
        return "AFM-USER-FINITE-TARGET: register a displacement Field before selecting a Step."
    from ._step_provider_support import is_standalone_h1_vector_field
    if not is_standalone_h1_vector_field(request.target) or request.target.value.ufl_shape != (domain.geometry.dim,):
        return "AFM-USER-FINITE-SPACE: use a standalone H1-conforming displacement with one component per spatial dimension."
    if domain.comm.size != 1:
        return "AFM-USER-FINITE-MPI: implicit user-material MPI is not verified."
    if domain.geometry.dim not in (2, 3) or domain.topology.dim != domain.geometry.dim:
        return "AFM-USER-FINITE-DIMENSION: use a 3D solid or 2D plane strain."
    thickness = request.option("reference_thickness")
    if thickness is not None:
        from .constitutive.user_material import _real_material_scalar
        try:
            if isinstance(thickness, (bool, np.bool_)) or _real_material_scalar(thickness, label="reference_thickness") <= 0 or domain.geometry.dim != 2:
                raise ValueError("invalid planar thickness")
        except (ValueError, TypeError):
            return "AFM-REFERENCE-THICKNESS: declare a positive uniform planar reference thickness."
    from .constitutive.plane_stress import PlaneStressReduction
    reduction = request.option("plane_stress")
    if domain.geometry.dim == 2 and getattr(model.study, "assumption", None) == "plane_stress":
        if not isinstance(reduction, PlaneStressReduction):
            return "AFM-USER-FINITE-REDUCTION: plane stress requires an explicit PlaneStressReduction declaration."
    elif reduction is not None:
        return "AFM-USER-FINITE-REDUCTION: PlaneStressReduction requires a 2D plane-stress Study."
    elif domain.geometry.dim == 2 and getattr(model.study, "assumption", None) != "plane_strain":
        return "AFM-USER-FINITE-REDUCTION: declare plane strain or an admitted plane-stress reduction."
    if model.boundary_models:
        return "AFM-USER-FINITE-BOUNDARY: generic history materials do not yet compose with weak/contact boundaries."
    if len(model.materials) > 1 or any(item.region is not None for item in model.materials):
        if request.material is not None or reduction is not None or np.size(request.option("properties", ())):
            return "AFM-USER-FINITE-REGIONS: use registered regions with provider-owned parameters in 3D or plane strain."
    constraints = request.option("constraints")
    if constraints is None:
        constraints = model.constraints
    if any(not isinstance(item, (constraint_api.DirichletConstraint, constraint_api.RemoteDisplacementConstraint))
           for item in constraint_api.constraint_assets(constraints)):
        return "AFM-USER-FINITE-BC: only strong displacement constraints are admitted."
    if any(not hasattr(getattr(item, "value", None), "value")
           for item in constraint_api.dirichlet_constraints(constraints)):
        return "AFM-USER-FINITE-BC: use constant end-displacement data and one normalized amplitude."
    if any(getattr(load, "configuration", "reference") != "reference"
           for load in load_api.load_assets(model.loads, unwrap_amplitudes=True)):
        return "AFM-USER-FINITE-FOLLOWER: only reference dead loads are admitted."
    return None


def _accept_finite_strain_user_material(model, request: StepRequest) -> bool:
    return (_finite_strain_user_material_preconditions(model, request)
            and _finite_strain_user_material_rejection(model, request) is None)


def _lower_finite_strain_user_material(model, request: StepRequest):
    from ._step_builders_inelastic import _single_shared_amplitude_loads
    from .mechanics.finite_strain_material import FiniteStrainMaterialStep

    rejection = _finite_strain_user_material_rejection(model, request)
    if rejection is not None:
        raise NotImplementedError(rejection)
    options = dict(request.options)
    for key in ("K", "F"):
        if options.pop(key, None) is not None:
            raise ValueError("Generic history-material equilibrium owns its operators; use registered reference loads.")
    options.pop("material", None)
    options.pop("output", None)
    selected_loads, options["amplitude"] = _single_shared_amplitude_loads(
        model.loads, options.pop("amplitude", None), label="finite-strain user material", physical_time=False,
    )
    constraints = options.pop("constraints", None)
    options["unit_system"] = model.unit_system
    if options.get("material_points"):
        options.setdefault("time_unit", getattr(model.unit_system, "time", None))
    material = _selected_material(model, request)
    if len(model.materials) > 1 or any(record.region is not None for record in model.materials):
        from .constitutive._regional_history import RegionalHistory
        material = RegionalHistory.build(request.target.value.function_space.mesh, model.materials)
    step = FiniteStrainMaterialStep(
        displacement=request.target, material=material,
        external_force=model.external_force(request.target, loads=selected_loads) if selected_loads else None,
        constraints=model.constraints if constraints is None else constraints,
        study=model.study, **options,
    )
    return model.add_step(step)


def _unsupported_small_strain_boundary(model) -> str | None:
    from ._step_builders_inelastic import small_strain_boundary_rejection

    return small_strain_boundary_rejection(model)


def _j2_boundary_rejection(model, request: StepRequest) -> str | None:
    return _unsupported_small_strain_boundary(model) if _j2_preconditions(model, request) else None


def _small_strain_boundary_rejection(model, request: StepRequest) -> str | None:
    return (
        _unsupported_small_strain_boundary(model)
        if _small_strain_material_preconditions(model, request) else None
    )


def _linear_reuse_rejection_reason(request: StepRequest, *, affine=False) -> str | None:
    policy = request.option("solver_options")
    linear = getattr(policy, "linear_solver", policy)
    if getattr(linear, "preconditioner_reuse", "none") == "none":
        return None
    domain = getattr(getattr(getattr(request.target, "value", None), "function_space", None), "mesh", None)
    if not affine or domain is None or domain.comm.size != 1:
        return (
            "AFM-LINEAR-REUSE: adaptive preconditioning requires the serial "
            "affine Newton correction owner; this path does not enforce its "
            "true-residual and rebuild contract."
        )
    return None


def _accept_finite_strain_j2_affine(model, request: StepRequest) -> bool:
    from . import loads as load_api
    from .boundary_models.implicit_admission import affine_rigid_contact_supported
    from .constitutive import FiniteStrainJ2Logarithmic
    from .constraints import AbaqusPeriodicConstraint, constraint_assets

    study = getattr(model, "study", None)
    selected_constraints = request.option("constraints")
    if selected_constraints is None:
        selected_constraints = tuple(getattr(model, "constraints", ()))
    selected_constraints = constraint_assets(selected_constraints)
    physical_loads = load_api.load_assets(
        getattr(model, "loads", ()),
        unwrap_amplitudes=True,
    )
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "dimension", None) == 3
        and getattr(request.target, "kind", None) != "displacement_pressure"
        and _is_vector_target(request.target)
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, FiniteStrainJ2Logarithmic),
        )
        and len(selected_constraints) == 1
        and isinstance(selected_constraints[0], AbaqusPeriodicConstraint)
        and not physical_loads
        and affine_rigid_contact_supported(model)
        and _linear_reuse_rejection_reason(request, affine=True) is None
        and _inelastic_prediction_rejection_reason(model, request) is None
        and _finite_j2_integration_rejection_reason(model, request) is None
    )


def _accept_finite_strain_j2_mixed_affine(
    model,
    request: StepRequest,
) -> bool:
    from . import loads as load_api
    from .constitutive import FiniteStrainJ2Logarithmic
    from .constraints import AbaqusPeriodicConstraint, constraint_assets

    study = getattr(model, "study", None)
    selected_constraints = request.option("constraints")
    if selected_constraints is None:
        selected_constraints = tuple(getattr(model, "constraints", ()))
    selected_constraints = constraint_assets(selected_constraints)
    physical_loads = load_api.load_assets(
        getattr(model, "loads", ()),
        unwrap_amplitudes=True,
    )
    dimension = getattr(study, "dimension", None)
    pressure_family = str(getattr(request.target, "pressure_family", "DG")).upper()
    domain = getattr(getattr(request.target, "space", None), "mesh", None)
    cell_name = None if domain is None else str(domain.topology.cell_name())
    interpolation_supported = (
        dimension == 3
        and cell_name == "tetrahedron"
        and int(getattr(request.target, "displacement_degree", -1)) == 2
        and pressure_family == "DG"
        and int(getattr(request.target, "pressure_degree", -1)) == 0
    ) or (
        dimension == 2
        and cell_name == "quadrilateral"
        and getattr(study, "assumption", None) == "plane_strain"
        and int(getattr(request.target, "displacement_degree", -1)) == 2
        and pressure_family == "DPC"
        and int(getattr(request.target, "pressure_degree", -1)) == 1
    )
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and interpolation_supported
        and domain is not None
        and _linear_reuse_rejection_reason(request, affine=True) is None
        and getattr(request.target, "kind", None) == "displacement_pressure"
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, FiniteStrainJ2Logarithmic),
        )
        and len(selected_constraints) == 1
        and isinstance(selected_constraints[0], AbaqusPeriodicConstraint)
        and not physical_loads
        and not getattr(model, "boundary_models", ())
    )


def _finite_strain_j2_affine_boundary_rejection(model, request: StepRequest) -> str | None:
    """Reject any unreviewed affine/contact Operator composition."""

    from .boundary_models.implicit_admission import affine_rigid_contact_supported
    from .constitutive import FiniteStrainJ2Logarithmic
    from .constraints import AbaqusPeriodicConstraint, constraint_assets

    selected_constraints = request.option("constraints")
    if selected_constraints is None:
        selected_constraints = tuple(getattr(model, "constraints", ()))
    selected_constraints = constraint_assets(selected_constraints)
    if (
        len(selected_constraints) != 1
        or not isinstance(selected_constraints[0], AbaqusPeriodicConstraint)
        or not _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, FiniteStrainJ2Logarithmic),
        )
    ):
        return None
    prediction_problem = _inelastic_prediction_rejection_reason(model, request)
    if prediction_problem is not None:
        return prediction_problem
    solver_problem = _linear_reuse_rejection_reason(request, affine=True)
    if solver_problem is not None:
        return solver_problem
    integration_problem = _finite_j2_integration_rejection_reason(model, request)
    if integration_problem is not None:
        return integration_problem
    if not getattr(model, "boundary_models", ()) or affine_rigid_contact_supported(model):
        return None
    return (
        "AFM-J2-CONTACT-MPC: affine finite-strain J2 admits serial, "
        "named rigid pairs with reviewed geometry and fixed or "
        "normalized prescribed motion; mixed, distributed, and other weak "
        "Operators remain unsupported."
    )


def _finite_strain_j2_strong_preconditions(model, request: StepRequest) -> bool:
    from .constitutive import FiniteStrainJ2Logarithmic
    from .constraints import (
        DirichletConstraint,
        RemoteDisplacementConstraint,
        constraint_assets,
    )

    study = getattr(model, "study", None)
    selected_constraints = request.option("constraints")
    if selected_constraints is None:
        selected_constraints = tuple(getattr(model, "constraints", ()))
    selected_constraints = constraint_assets(selected_constraints)
    ordinary_strong = bool(selected_constraints) and all(
        isinstance(item, (DirichletConstraint, RemoteDisplacementConstraint))
        for item in selected_constraints
    )
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "dimension", None) == 3
        and getattr(request.target, "kind", None) != "displacement_pressure"
        and _is_vector_target(request.target)
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, FiniteStrainJ2Logarithmic),
        )
        and ordinary_strong
    )


def _implicit_planar_friction_geometry_supported(pair) -> bool:
    """Admit reviewed planar-branch geometry; never infer a smoothed normal."""

    from .boundary_models import (
        ClosedTriangulatedRigidSolid, ConvexPolyhedralRigidSurface, RigidPlaneSurface,
        TriangulatedRigidSurface,
    )

    if not isinstance(
        pair.rigid_body.surface, (
            RigidPlaneSurface, ConvexPolyhedralRigidSurface,
            TriangulatedRigidSurface, ClosedTriangulatedRigidSolid,
        ),
    ):
        return False
    return True


def _accept_finite_strain_j2_strong(model, request: StepRequest) -> bool:
    from .boundary_models import (
        ClosedTriangulatedRigidSolid,
        ConvexPolyhedralRigidSurface,
        RigidContactPair,
        RigidObstaclePenaltyContact,
        SmoothRigidSurface,
        TriangulatedRigidSurface,
    )

    if _finite_j2_surface_rejection_reason(model, request) is not None:
        return False
    if not _finite_strain_j2_strong_preconditions(model, request):
        return False
    if _inelastic_prediction_rejection_reason(model, request) is not None:
        return False
    if _linear_reuse_rejection_reason(request) is not None:
        return False
    if _finite_j2_integration_rejection_reason(model, request) is not None:
        return False
    boundary_models = tuple(getattr(model, "boundary_models", ()))
    if not boundary_models:
        return True
    target_mesh = getattr(getattr(request.target, "space", None), "mesh", None)
    if getattr(getattr(target_mesh, "comm", None), "size", 1) != 1:
        from .boundary_models.implicit_admission import fixed_plane_mpi_supported
        if not fixed_plane_mpi_supported(boundary_models, request.target.space,
                integration=request.options.get("contact_integration", "gauss")):
            return False
    if len(boundary_models) == 1 and isinstance(
        boundary_models[0], RigidObstaclePenaltyContact
    ):
        return True
    if len({item.name for item in boundary_models}) != len(boundary_models):
        return False
    return all(
        isinstance(item, RigidContactPair)
        and isinstance(item.rigid_body.surface, (
            TriangulatedRigidSurface, SmoothRigidSurface,
            ConvexPolyhedralRigidSurface,
            ClosedTriangulatedRigidSolid,
        ))
        and (
            item.friction is None
            or _implicit_planar_friction_geometry_supported(item)
        )
        and item.law.invalid_policy == "reject"
        and (
            item.rigid_body.motion_schedule is None
            or (
                item.rigid_body.motion_schedule.start_time == 0.0
                and item.rigid_body.motion_schedule.end_time == 1.0
                and item.rigid_body.motion_schedule.amplitude is None
            )
        )
        for item in boundary_models
    )


def _inelastic_prediction_rejection_reason(model, request: StepRequest) -> str | None:
    """Bounded admission shared by capability inspection and lowering."""

    if getattr(request.option("incrementation"), "inelastic_prediction_safety", None) is None:
        return None
    from .constitutive import FiniteStrainJ2Logarithmic

    domain = getattr(getattr(request.target, "space", None), "mesh", None)
    materials = _registered_materials(model, request)
    # Match _quadrature_material: one regional assignment still lowers to
    # a material map, whereas an explicitly selected material is global.
    regional_dispatch = request.material is None and any(
        record.region is not None for record in model.materials
    )
    if (domain is None or domain.comm.size != 1
            or getattr(request.target, "kind", None) == "displacement_pressure"
            or regional_dispatch
            or len(materials) != 1 or not isinstance(materials[0], FiniteStrainJ2Logarithmic)):
        return (
            "AFM-INCREMENT-FEEDBACK: inelastic prediction currently requires a serial "
            "displacement-only Step with one global built-in finite-strain J2 material."
        )
    return None


def _finite_j2_surface_rejection_reason(model, request: StepRequest) -> str | None:
    """Distinguish readable surface meshes from an implemented plastic shell."""
    from .constitutive import FiniteStrainJ2Logarithmic

    domain = getattr(getattr(request.target, "space", None), "mesh", None)
    if (getattr(getattr(domain, "topology", None), "dim", None) == 2
        and getattr(getattr(domain, "geometry", None), "dim", None) == 3
        and _all_materials_support(model, request,
                                   lambda item: isinstance(item, FiniteStrainJ2Logarithmic))):
        return (
            "AFM-J2-SHELL-SCOPE: a surface mesh embedded in 3D cannot use the "
            "solid J2 formulation. Plastic shell equilibrium, through-thickness "
            "integration and shell contact offsets are not implemented. Use a "
            "volumetric mesh for the supported solid J2 route."
        )
    return None


def _finite_strain_j2_strong_rejection_reason(model, request: StepRequest) -> str | None:
    """Explain the bounded contact/MPI near-match without claiming support."""

    from .boundary_models import (
        RigidContactPair,
        RigidObstaclePenaltyContact,
    )

    surface_problem = _finite_j2_surface_rejection_reason(model, request)
    if surface_problem is not None:
        return surface_problem
    if not _finite_strain_j2_strong_preconditions(model, request):
        return None
    prediction_problem = _inelastic_prediction_rejection_reason(model, request)
    if prediction_problem is not None:
        return prediction_problem
    solver_problem = _linear_reuse_rejection_reason(request)
    if solver_problem is not None:
        return solver_problem
    integration_problem = _finite_j2_integration_rejection_reason(model, request)
    if integration_problem is not None:
        return integration_problem
    boundary_models = tuple(getattr(model, "boundary_models", ()))
    if (
        len(boundary_models) > 1
        and all(isinstance(item, RigidContactPair) for item in boundary_models)
    ):
        if len({item.name for item in boundary_models}) != len(boundary_models):
            return (
                "AFM-IMPLICIT-CONTACT-MULTI: rigid contact pair names must be "
                "unique for independent force, work and checkpoint identity."
            )
        if any(
            item.friction is not None
            and not _implicit_planar_friction_geometry_supported(item)
            for item in boundary_models
        ):
            return (
                "AFM-IMPLICIT-CONTACT-FRICTION: each frictional rigid pair "
                "must have a reviewed locally planar tangent; curved tools "
                "remain unsupported. Active noncoplanar facet edges and "
                "vertices are rejected during the Newton trial."
            )
        if any(
            item.law.invalid_policy != "reject" for item in boundary_models
        ):
            return (
                "AFM-IMPLICIT-CONTACT-MULTI: every rigid pair must reject "
                "invalid or ambiguous current-geometry projections."
            )
        if any(
            item.rigid_body.motion_schedule is not None
            and (
                item.rigid_body.motion_schedule.start_time != 0.0
                or item.rigid_body.motion_schedule.end_time != 1.0
                or item.rigid_body.motion_schedule.amplitude is not None
            )
            for item in boundary_models
        ):
            return (
                "AFM-IMPLICIT-CONTACT-MOTION: each rigid tool must use the "
                "Step-owned normalized 0-to-1 motion coordinate."
            )
    target_mesh = getattr(getattr(request.target, "space", None), "mesh", None)
    from .boundary_models.implicit_admission import fixed_plane_mpi_supported
    if (boundary_models
        and all(isinstance(item, (RigidObstaclePenaltyContact, RigidContactPair))
                for item in boundary_models)
        and getattr(getattr(target_mesh, "comm", None), "size", 1) > 1
        and not fixed_plane_mpi_supported(boundary_models, request.target.space,
                integration=request.options.get("contact_integration", "gauss"))):
        return (
            "AFM-J2-CONTACT-MPI: finite-strain J2 plus rigid contact "
            "supports MPI only for one fixed frictionless analytical plane, "
            "scalar penalty, CG1 tetrahedral solids and Gauss integration. "
            "Run other contact compositions with one MPI rank."
        )
    if len(boundary_models) != 1 or not isinstance(
        boundary_models[0], (RigidObstaclePenaltyContact, RigidContactPair)
    ):
        return None
    selected = boundary_models[0]
    if isinstance(selected, RigidContactPair):
        if selected.friction is not None and (
            not _implicit_planar_friction_geometry_supported(selected)
        ):
            return (
                "AFM-IMPLICIT-CONTACT-FRICTION: implicit Coulomb contact is "
                "limited to reviewed locally planar branches in a serial strong-BC "
                "finite-strain J2 Step; curved tools remain unsupported and "
                "active noncoplanar facet edges or vertices are rejected."
            )
        schedule = selected.rigid_body.motion_schedule
        if schedule is not None and (
            schedule.start_time != 0.0
            or schedule.end_time != 1.0
            or schedule.amplitude is not None
        ):
            return (
                "AFM-IMPLICIT-CONTACT-MOTION: static J2 contact requires a "
                "normalized 0-to-1 rigid-motion schedule without a separate "
                "physical-time amplitude; the Step owns the load amplitude."
            )
    return None


def _lower_finite_strain_j2(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    options.pop("material", None)
    for legacy_name in ("K", "F"):
        legacy_value = options.pop(legacy_name, None)
        if legacy_value is not None:
            raise ValueError(
                f"Finite-strain J2 does not consume legacy {legacy_name}=; "
                "declare material, constraints and solver options explicitly."
            )
    name = options.pop("name", None) or "finite_strain_j2"
    return _step_builders.finite_strain_j2(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_j2(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = request.material
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    options.pop("output", None)
    name = options.pop("name", None) or "j2_plasticity"
    return _step_builders.j2_plasticity(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_small_strain_material(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    options.pop("material", None)
    for legacy_name in ("K", "F", "output"):
        options.pop(legacy_name, None)
    name = options.pop("name", None) or "small_strain_material"
    return _step_builders.small_strain_material(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _implicit_creep_preconditions(model, request: StepRequest) -> bool:
    from .constitutive.creep import IsotropicCreepMaterial
    from .constitutive._creep_plasticity import CreepPlasticityMaterial

    study = getattr(model, "study", None)
    method = _procedure_method(model, request)
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "analysis", None) == "nonlinear_transient"
        and (
            getattr(study, "dimension", None) == 3
            or (
                getattr(study, "dimension", None) == 2
                and getattr(study, "assumption", None) in {"axisymmetric", "plane_strain"}
            )
        )
        and _is_vector_target(request.target)
        and _normalize(method or "implicit_creep")
        in {"implicit_creep", "backward_euler", "backward_euler_newton"}
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, (IsotropicCreepMaterial, CreepPlasticityMaterial)),
        )
    )


def _accept_implicit_creep(model, request: StepRequest) -> bool:
    return _implicit_creep_preconditions(model, request) and _implicit_creep_boundary_rejection(model, request) is None


def _implicit_creep_boundary_rejection(model, request: StepRequest) -> str | None:
    if not _implicit_creep_preconditions(model, request):
        return None
    boundary = _unsupported_small_strain_boundary(model)
    if boundary:
        return boundary
    from .constitutive._creep_plasticity import CreepPlasticityMaterial

    materials = _registered_materials(model, request)
    if request.options.get("heat_fraction") is not None:
        from .mechanics._creep_heat import heat_scope_rejection
        if len(materials) != 1 or (request.material is None and any(
            record.region is not None for record in model.materials
        )):
            return "Creep heat currently requires one homogeneous material."
        rejection = heat_scope_rejection(materials[0], request.target.space.mesh,
                                         model.unit_system, request.options.get("temperature"),
                                         request.options.get("coupling_options"))
        if rejection:
            return rejection
    if any(isinstance(item, CreepPlasticityMaterial) for item in materials):
        if getattr(model.study, "dimension", None) != 3:
            return "Coupled creep/plasticity currently admits three-dimensional small strain only."
        domain = request.target.value.function_space.mesh
        if domain.comm.size != 1:
            return "Coupled creep/plasticity currently admits serial execution only."
        if len(materials) != 1 or (request.material is None and any(
            record.region is not None for record in model.materials
        )):
            return "Regional coupled creep/plasticity is not admitted yet."
    return None


def _lower_implicit_creep(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = request.material
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    options.pop("method", None)
    options.pop("output", None)
    name = options.pop("name", None) or "implicit_creep"
    return _step_builders.creep(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _quasistatic_viscoelasticity_preconditions(model, request: StepRequest) -> bool:
    from .constitutive.viscoelasticity import IsotropicGeneralizedMaxwell

    study = getattr(model, "study", None)
    method = _procedure_method(model, request)
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "analysis", None) == "first_order_transient"
        and getattr(study, "dimension", None) == 3
        and _is_vector_target(request.target)
        and _normalize(method or "exact_generalized_maxwell_equilibrium")
        in {
            "quasistatic_viscoelasticity",
            "generalized_maxwell",
            "exact_generalized_maxwell_equilibrium",
        }
        and _all_materials_support(
            model,
            request,
            lambda item: isinstance(item, IsotropicGeneralizedMaxwell),
        )
    )


def _accept_quasistatic_viscoelasticity(model, request: StepRequest) -> bool:
    return (
        _quasistatic_viscoelasticity_preconditions(model, request)
        and not getattr(model, "boundary_models", ())
    )


def _quasistatic_viscoelasticity_boundary_rejection(model, request: StepRequest) -> str | None:
    return (
        _unsupported_small_strain_boundary(model)
        if _quasistatic_viscoelasticity_preconditions(model, request) else None
    )


def _harmonic_viscoelasticity_preconditions(model, request: StepRequest) -> bool:
    from .constitutive.viscoelasticity import IsotropicGeneralizedMaxwell

    study = getattr(model, "study", None)
    method = _procedure_method(model, request)
    materials = _registered_materials(model, request)
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "analysis", None) == "frequency_domain"
        and getattr(study, "dimension", None) == 3
        and _is_vector_target(request.target)
        and _normalize(method or "direct_harmonic")
        in {"direct_harmonic", "harmonic", "real_block_complex_harmonic"}
        # The current harmonic builder assembles one homogeneous constitutive
        # operator.  Do not advertise a regional multi-material model unless
        # the request explicitly selects the one material to lower.
        and len(materials) == 1
        and isinstance(materials[0], IsotropicGeneralizedMaxwell)
    )


def _accept_harmonic_viscoelasticity(model, request: StepRequest) -> bool:
    return (
        _harmonic_viscoelasticity_preconditions(model, request)
        and not getattr(model, "boundary_models", ())
    )


def _harmonic_viscoelasticity_boundary_rejection(model, request: StepRequest) -> str | None:
    return (
        _unsupported_small_strain_boundary(model)
        if _harmonic_viscoelasticity_preconditions(model, request) else None
    )


def _accept_direct_harmonic_system(model, request: StepRequest) -> bool:
    study = getattr(model, "study", None)
    method = _procedure_method(model, request)
    return (
        getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "analysis", None) == "frequency_domain"
        and _is_vector_target(request.target)
        and request.option("K") is not None
        and request.option("F") is not None
        and _normalize(method or "direct_harmonic")
        in {
            "direct_harmonic",
            "harmonic",
            "real_block_complex_harmonic",
            "direct_harmonic_sweep",
            "harmonic_sweep",
            "real_block_complex_harmonic_sweep",
        }
    )


def _lower_direct_harmonic_system(model, request: StepRequest):
    from . import _step_builders

    _validate_direct_harmonic_axis(request)
    options = request.lowering_options(
        "method",
        "output",
        "history",
        "progress",
        "checkpoint",
        "material",
    )
    name = options.pop("name", None) or "direct_harmonic"
    return _step_builders.direct_harmonic(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _validate_direct_harmonic_axis(request: StepRequest) -> None:
    """Keep the selected Procedure consistent with scalar or sweep input."""

    plural = any(
        request.option(name) is not None
        for name in ("frequencies", "angular_frequencies")
    )
    method = _normalize(_procedure_method(None, request) or "direct_harmonic")
    sweep = method in {
        "direct_harmonic_sweep",
        "harmonic_sweep",
        "real_block_complex_harmonic_sweep",
    }
    if plural != sweep:
        expected = "a sweep procedure" if plural else "a single-frequency procedure"
        raise ValueError(
            "Direct harmonic frequency coordinates and procedure disagree: "
            f"the request supplies {'a frequency axis' if plural else 'one frequency'} "
            f"and therefore requires {expected}."
        )
    if not plural and request.option("checkpoint") is not None:
        raise ValueError(
            "Direct harmonic checkpointing is defined for a frequency sweep; "
            "one independent frequency has no partial lifecycle to resume."
        )
    if not plural and request.option("status_file") is not None:
        raise ValueError(
            "Direct harmonic status_file is defined for a frequency sweep."
        )


def _lower_harmonic_viscoelasticity(model, request: StepRequest):
    from . import _step_builders

    options = request.lowering_options(
        "K",
        "F",
        "method",
        "output",
        "history",
        "progress",
        "checkpoint",
    )
    name = options.pop("name", None) or "harmonic_viscoelastic"
    return _step_builders.harmonic_viscoelastic(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _lower_quasistatic_viscoelasticity(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = request.material
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    options.pop("method", None)
    options.pop("output", None)
    name = options.pop("name", None) or "viscoelastic"
    return _step_builders.viscoelastic(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_neo_hookean(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    options.pop("material", None)
    name = options.pop("name", None) or "finite_strain_static"
    options.pop("K", None)
    options.pop("F", None)
    return _step_builders.hyperelastic(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_fabric_membrane(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    name = options.pop("name", None) or "fabric_membrane"
    return _step_builders.fabric_membrane(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_mixed_neo_hookean(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    name = options.pop("name", None) or "mixed_finite_strain_static"
    return _step_builders.mixed_hyperelastic(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _explicit_shell_support_issue(model, request):
    """A free blank is valid. An explicitly requested support must hit the mesh."""
    from .constraints import DirichletConstraint, constraint_assets

    # Both explicit shell formulations are serial. A rank-local empty
    # selection would not establish an empty support in a distributed solve.
    if model.domain.comm.size == 1:
        selected = request.option("constraints")
        for asset in constraint_assets(model.constraints if selected is None else selected):
            if isinstance(asset, DirichletConstraint) and not len(asset.bc.dof_indices()[0]):
                return f"Shell support {asset.name!r} selected no DOFs. Check the boundary and units."
    return None


def _explicit_shell_target(model, request):
    if getattr(getattr(model, "study", None), "assumption", None) != "shell":
        return False
    from .operators._plastic_shell import PlasticShellAssembly
    return (isinstance(request.target, PlasticShellAssembly)
            and _procedure_method(model, request) == "central_difference")


def _explicit_shell_rejection(model, request):
    if not _explicit_shell_target(model, request):
        return None
    from ._step_explicit_shell import unsupported
    reason = unsupported(model, request) or _explicit_shell_support_issue(model, request)
    return "AFM-SHELL-EXPLICIT-SCOPE: " + reason if reason else None


def _lower_explicit_shell(model, request):
    from ._step_explicit_shell import ExplicitShellStep
    return model.add_step(ExplicitShellStep(model, request))


def _accept_explicit_dynamics(model, request: StepRequest) -> bool:
    from .constitutive import hyperelasticity

    from .elements import CompositeTet10Policy
    from .elements._composite_tet_dolfinx import is_composite_space
    if (isinstance(request.option("element_policy"), CompositeTet10Policy)
            or is_composite_space(getattr(request.target, "function_space", None))):
        return False  # Unsupported composite options must not fall back to P2.

    materials = _registered_materials(model, request)
    explicit_residual = request.options.get("residual") is not None
    return (
        request.target is not None
        and _is_vector_target(request.target)
        and getattr(getattr(model, "study", None), "physics", None) == "solid_mechanics"
        and (
            (
                request.options.get("mass") is not None
                and request.options.get("residual") is not None
            )
            or _all_materials_support(model, request, _supports_dynamics)
        )
        and (
            explicit_residual
            or not any(
                hyperelasticity.is_finite_strain_hyperelastic(item)
                for item in materials
            )
        )
    )


def _accept_finite_strain_explicit_dynamics(model, request: StepRequest) -> bool:
    from .constitutive import hyperelasticity

    study = getattr(model, "study", None)
    method = _procedure_method(model, request)
    materials = _registered_materials(model, request)
    return (
        request.target is not None
        and _is_vector_target(request.target)
        and getattr(study, "physics", None) == "solid_mechanics"
        and getattr(study, "analysis", None) == "second_order_dynamics"
        and (request.material is None or len(getattr(model, "materials", ())) <= 1)
        and bool(materials)
        and all(
            hyperelasticity.is_finite_strain_hyperelastic(material)
            and hyperelasticity.supports_hyperelastic_study(
                material,
                dimension=getattr(study, "dimension", 0),
                assumption=getattr(study, "assumption", None),
            )
            and material.density is not None
            for material in materials
        )
        and _normalize(method or "central_difference")
        in {"explicit_dynamics", "central_difference"}
        and request.options.get("residual") is None
    )


def _lower_finite_strain_explicit_dynamics(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    material = _selected_material(model, request)
    for key in ("K", "F", "solver_options", "method", "residual"):
        options.pop(key, None)
    options.pop("material", None)
    options.pop("output", None)
    options.pop("history", None)
    name = options.pop("name", None) or "finite_strain_explicit_dynamics"
    return _step_builders.finite_strain_explicit_dynamics(
        model,
        target=request.target,
        material=material,
        name=name,
        **options,
    )


def _lower_explicit_dynamics(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    options.pop("material", None)
    options.pop("K", None)
    options.pop("F", None)
    options.pop("solver_options", None)
    options.pop("method", None)
    options.pop("output", None)
    options.pop("history", None)
    name = options.pop("name", None) or "explicit_dynamics"
    return _step_builders.explicit_dynamics(
        model,
        target=request.target,
        name=name,
        **options,
    )


def _accept_implicit_dynamics(model, request: StepRequest) -> bool:
    from .constitutive import hyperelasticity

    complete_system = all(
        request.options.get(item) is not None for item in ("M", "K")
    )
    selected_material = _selected_material(model, request)
    return (
        request.target is not None
        and _is_vector_target(request.target)
        and getattr(getattr(model, "study", None), "physics", None) == "solid_mechanics"
        and (
            complete_system
            or _all_materials_support(model, request, _supports_dynamics)
        )
        and (
            complete_system
            or not hyperelasticity.is_finite_strain_hyperelastic(selected_material)
        )
    )


def _lower_implicit_dynamics(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    options.pop("material", None)
    options.pop("method", None)
    options.pop("output", None)
    options.pop("history", None)
    method = _procedure_method(model, request)
    name = options.pop("name", None) or f"{method}_dynamics"
    return _step_builders.implicit_dynamics(
        model,
        target=request.target,
        method=method,
        name=name,
        **options,
    )


def _accept_modal(model, request: StepRequest) -> bool:
    complete_system = all(request.options.get(item) is not None for item in ("M", "K"))
    return (
        request.target is not None
        and (_is_vector_target(request.target)
             or (complete_system and getattr(request.target, "kind", None) in {"scalar_unknown", "shell"}))
        and getattr(getattr(model, "study", None), "physics", None) == "solid_mechanics"
        and getattr(getattr(model, "study", None), "analysis", None) == "modal"
        and (
            complete_system
            or _all_materials_support(model, request, _supports_dynamics)
        )
    )


def _lower_modal(model, request: StepRequest):
    from . import _step_builders

    options = dict(request.options)
    if getattr(request.target, "kind", None) in {"scalar_unknown", "shell"}:
        expected = (request.target.test, request.target.trial)
        for key in ("M", "K"):
            form = getattr(options[key], "expression", options[key])
            if not callable(getattr(form, "arguments", None)) or form.arguments() != expected:
                raise ValueError(f"AFM-MODAL-SPACE: {key} must be bilinear on the target space.")
    for key in (
        "material",
        "F",
        "solver_options",
        "output",
        "history",
        "progress",
        "checkpoint",
    ):
        options.pop(key, None)
    name = options.pop("name", None) or "modal_analysis"
    return _step_builders.modal(model, target=request.target, name=name, **options)


def _option_contract(
    *extra: str,
    required=(),
    exactly_one_of=(),
    inelastic_increment_feedback=False,
) -> StepOptionContract:
    """Build a deterministic built-in contract without repeated core names."""

    return StepOptionContract(
        accepted=tuple(dict.fromkeys((*_COMMON_STEP_OPTIONS, *extra))),
        required=tuple(required),
        exactly_one_of=tuple(tuple(group) for group in exactly_one_of),
        inelastic_increment_feedback=inelastic_increment_feedback,
    )


class _ExplicitDynamicsOptions(StepOptionContract):
    """Central difference uses a force residual, not a global K/F solve."""

    def __init__(self, *extra, required, exactly_one_of=(), exclude=()):
        common = tuple(
            key for key in _COMMON_STEP_OPTIONS if key not in {"K", "F", "solver_options", *exclude}
        )
        super().__init__(accepted=(*common, *extra), required=required, exactly_one_of=exactly_one_of)

    def issues(self, options, *, require_required=True):
        # Model.step forwards unset common arguments; keep those defaults
        # compatible without advertising ignored operators as supported.
        defaults = {"K", "F", "solver_options", "residual", "cohesive_force"}
        supplied = {
            key: value for key, value in options.items()
            if key not in defaults or value is not None
        }
        issues = super().issues(supplied, require_required=require_required)
        duration = supplied.get("duration")
        if "duration" in self.accepted and duration is not None and (
            supplied.get("dt") != "auto" or isinstance(duration, (bool, np.bool_))
            or not isinstance(duration, (int, float, np.integer, np.floating))
            or not np.isfinite(duration) or duration <= 0
        ):
            issues += ({
                "code": "AFM-STEP-EXPLICIT-DURATION",
                "option": "duration",
                "message": "A finite positive duration requires dt='auto'. For numeric dt supply steps.",
                "suggestions": (),
            },)
        if "residual" in self.accepted and supplied.get("dt") == "auto" and (
            supplied.get("residual") is not None or isinstance(supplied.get("mass"), np.ndarray)
        ):
            issues += ({
                "code": "AFM-STEP-EXPLICIT-DT",
                "option": "dt",
                "message": (
                    "An expert residual or bare inverse diagonal requires a positive "
                    "numeric dt; no automatic stability bound is available."
                ),
                "suggestions": (),
            },)
        return issues


def _director_target(model, request):
    from .operators._director import DirectorBlank
    return (isinstance(request.target, DirectorBlank)
            and _procedure_method(model, request) == "central_difference")


def _director_step(model, request):
    from ._step_director import DirectorShellStep
    return DirectorShellStep(model, request)


register_step_provider(StepProvider(
    name="explicit_director_shell",
    analyses=("explicit_dynamics", "second_order_dynamics"),
    procedure="explicit/central_difference", priority=182,
    accepts=lambda m, r: _director_target(m, r) and not _explicit_shell_support_issue(m, r),
    rejection_reason=lambda m, r: _explicit_shell_support_issue(m, r) if _director_target(m, r) else None,
    lower=lambda model, request: model.add_step(_director_step(model, request)),
    inspect_execution=lambda model, request: _director_step(model, request).summary(),
    description="Native serial one-point director Q4, isotropic plasticity and nodal contact. "
                "Optional mass_target_dt sets the element-local mass scaling target in time units; "
                "dt is the actual step size. Check added inertia and response sensitivity.",
    option_contract=_ExplicitDynamicsOptions(
        "density", "dt", "steps", "initial_velocity", "mass_target_dt", "method",
        required=("density", "dt", "steps"), exclude=("material",)),
))


register_step_provider(StepProvider(
    name="explicit_plastic_shell",
    analyses=("explicit_dynamics", "second_order_dynamics"),
    procedure="explicit/central_difference", priority=180,
    accepts=lambda m, r: _explicit_shell_target(m, r) and not _explicit_shell_rejection(m, r),
    rejection_reason=_explicit_shell_rejection, lower=_lower_explicit_shell,
    description="Experimental serial flat Q1 plastic shell with spatial inertia, prescribed "
                "translating tools and Coulomb friction on either face. Supports fixed or isochoric "
                "offsets and per-tool contact quadrature. Requires JIT.",
    option_contract=_ExplicitDynamicsOptions(
        "density", "dt", "steps", "duration", "amplitude", "initial_velocity", "mass_scaling", "method",
        required=("density", "dt"), exactly_one_of=(("steps", "duration"),)),
))

register_step_provider(StepProvider(
    name="plastic_shell_load",
    analyses=("nonlinear_static",), procedure="standard/newton",
    accepts=_accept_shell_load, rejection_reason=_shell_rule_rejection, lower=_lower_shell_load, priority=180,
    description="Plastic shell: serial small-rotation DKT with linearly hardening or ideal J2, proportional prescribed values and dead loads (no contact), or finite rotations with reference loads. For finite rotations, serial shell_surface pairs support translating 3D analytical or oriented triangle tools with scalar penalty and optional Coulomb friction. Use a separate stage for planar profiles. Optional profile-tangent friction is serial; one force-controlled translation supports serial fixed increments.",
    option_contract=StepOptionContract(
        accepted=("K", "F", "constraints", "solver_options", "name", "amplitude", "incrementation", "duration", "output"),
        required=("amplitude", "incrementation", "duration")),
))

register_step_provider(StepProvider(
    name="elastic_nonmatching_interface",
    analyses=("linear_static",),
    accepts=_accept_elastic_interface,
    lower=_lower_elastic_interface,
    priority=150,
    description="Experimental serial P1/Q1 elastic solid with a fixed nonmatching elastic interface.",
    procedure="standard/linear_static",
    option_contract=_option_contract("cohesive_force", required=("cohesive_force",)),
))

def _accept_resident(model, request):
    from .time import ResidentExecution
    return isinstance(request.option("execution_kernel"), ResidentExecution)


def _inspect_resident(model, request):
    from ._step_resident import inspect_execution
    return inspect_execution(model, request)


def _lower_resident(model, request):
    from ._step_resident import lower
    return lower(model, request)


register_step_provider(_model_material_provider(
    name="resident_solid_explicit",
    compute_backend="resident",
    methods=("central_difference", "explicit_dynamics"),
    analyses=("explicit_dynamics", "second_order_dynamics"),
    procedure="explicit/central_difference",
    accepts=_accept_resident, lower=_lower_resident, priority=185,
    inspect_execution=_inspect_resident,
    option_contract=_ExplicitDynamicsOptions(
        "execution_kernel", "method", "dt", "steps", "progress", "status_file",
        "history", "history_every", "print_every", "save_every", "checkpoint",
        "contact_pairs", "contact_motion_limit", "state",
        required=("execution_kernel", "dt", "steps")),
    description="Opt-in serial FP64 Tet4 or full-integration Hex8 central difference with a resident execution policy.",
))


for _hex_provider in _explicit_hex_providers(_option_contract):
    register_step_provider(_hex_provider)
del _hex_provider


def _accept_callable_neural_field(_model, request) -> bool:
    from .learning import NeuralFieldSpec

    executor = request.option("executor")
    return isinstance(request.target, NeuralFieldSpec) and (
        callable(executor) or callable(getattr(executor, "solve", None))
    )


def _lower_callable_neural_field(model, request):
    from .learning.execution import (
        CallableNeuralFieldStep,
        NeuralFieldExecutionRequest,
        executor_identity,
    )

    unsupported = {
        name: request.option(name)
        for name in ("K", "F", "constraints", "solver_options")
        if request.option(name) is not None
    }
    if unsupported:
        raise TypeError(
            "A neural-field executor consumes NeuralFieldSpec objectives and "
            f"conditions, not assembled FEM options: {tuple(unsupported)!r}."
        )
    executor = request.option("executor")
    executor_name, executor_version = executor_identity(
        executor,
        name=request.option("executor_name"),
        version=request.option("executor_version"),
    )
    executor_options = request.option("executor_options") or {}
    if not isinstance(executor_options, Mapping):
        raise TypeError("executor_options must be a mapping.")
    execution_request = NeuralFieldExecutionRequest(
        specification=request.target,
        model=model,
        analysis=request.analysis,
        name=request.option("name") or "neural_field",
        output_directory=request.option("output"),
        options=executor_options,
    )
    step = CallableNeuralFieldStep(
        execution_request,
        executor,
        executor_name=executor_name,
        executor_version=executor_version,
    )
    return model.add_step(step)


register_step_provider(
    StepProvider(
        name="rigid_obstacle_penalty_contact_static",
        analyses=("nonlinear_static",),
        accepts=_accept_rigid_obstacle_contact,
        lower=_lower_rigid_obstacle_contact,
        priority=140,
        description=(
            "Lower a small-strain elastic solid with one frictionless rigid-"
            "plane penalty contact boundary to incremental Newton equilibrium."
        ),
        procedure="standard/newton/rigid_obstacle_penalty_contact",
        option_contract=_option_contract(
            "incrementation",
            "checkpoint",
            "progress",
            "status_file",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="small_strain_user_material_static",
        analyses=("nonlinear_static",),
        accepts=_accept_small_strain_material,
        rejection_reason=_small_strain_boundary_rejection,
        lower=_lower_small_strain_material,
        priority=115,
        description=(
            "Lower a provider-neutral small-strain material to batched "
            "quadrature state and implicit Newton equilibrium."
        ),
        procedure="standard/newton/stateful",
        option_contract=_option_contract(
            "incrementation",
            "quadrature_degree",
            "progress",
            "status_file",
            "amplitude",
            "duration",
            "time_unit",
            "material_points",
            "temperature",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="finite_strain_user_material_static",
        analyses=("nonlinear_static",),
        accepts=_accept_finite_strain_user_material,
        lower=_lower_finite_strain_user_material,
        rejection_reason=_finite_strain_user_material_rejection,
        priority=1,
        description="Experimental serial history-material equilibrium with reference dP/dF and physical duration.",
        procedure="standard/newton/stateful",
        option_contract=_option_contract("duration", "incrementation", "quadrature_degree",
                                         "amplitude", "properties", "progress", "time_unit", "plane_stress", "checkpoint", "output_every", "temperature", "material_points", "reference_thickness", "field_variables", required=("duration",)),
    )
)
register_step_provider(
    StepProvider(
        name="callable_neural_field",
        analyses=(
            "linear_static",
            "nonlinear_static",
            "first_order_transient",
            "nonlinear_transient",
            "second_order_dynamics",
            "explicit_dynamics",
            "modal",
        ),
        accepts=_accept_callable_neural_field,
        lower=_lower_callable_neural_field,
        priority=450,
        description=(
            "Execute a NeuralFieldSpec through a user-owned callable while "
            "retaining the common Step and SimulationResult lifecycle."
        ),
        procedure="learning/neural_field/user_executor",
        option_contract=_option_contract(
            "executor",
            "executor_name",
            "executor_version",
            "executor_options",
            required=("executor",),
        ),
    )
)


register_step_provider(
    StepProvider(
        name="neo_hookean_finite_strain_explicit_dynamics",
        analyses=("explicit_dynamics", "second_order_dynamics"),
        accepts=_accept_finite_strain_explicit_dynamics,
        lower=_lower_finite_strain_explicit_dynamics,
        priority=120,
        description=(
            "Lower a complete finite-strain hyperelastic material partition to a "
            "current-state Total-Lagrangian residual and explicit central "
            "difference."
        ),
        procedure="explicit/central_difference/total_lagrangian",
        option_contract=_ExplicitDynamicsOptions(
            "dt",
            "steps",
            "method",
            "state",
            "mass",
            "cohesive_force",
            "contact_pairs",
            "contact_projection_options",
            "update_load",
            "save_every",
            "print_every",
            "history_every",
            "progress",
            "status_file",
            "checkpoint",
            "history",
            "stability_safety",
            "mass_damping",
            required=("steps",),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="implicit_power_law_creep",
        compute_backend="newton",
        analyses=("nonlinear_transient",),
        accepts=_accept_implicit_creep,
        rejection_reason=_implicit_creep_boundary_rejection,
        lower=_lower_implicit_creep,
        priority=120,
        description=(
            "Lower supported isotropic creep and bounded creep/plasticity to "
            "backward-Euler quadrature state, consistent-tangent Newton and cutback."
        ),
        procedure="standard/backward_euler/stateful",
        option_contract=_option_contract(
            "duration",
            "method",
            "incrementation",
            "quadrature_degree",
            "creep_strain_error_tolerance",
            "heat_fraction",
            "thermal_constraints",
            "coupling_options",
            "material_points",
            "progress",
            "status_file",
            "amplitude",
            "temperature",
            required=("duration",),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="direct_harmonic_system",
        analyses=("frequency_domain",),
        accepts=_accept_direct_harmonic_system,
        lower=_lower_direct_harmonic_system,
        priority=140,
        description=(
            "Lower explicit storage, loss, mass, viscous damping and force "
            "operators to a real-block direct harmonic finite-element system."
        ),
        procedure="standard/direct_harmonic/real_block_complex",
        option_contract=_option_contract(
            "M",
            "C",
            "K_loss",
            "frequency",
            "angular_frequency",
            "frequencies",
            "angular_frequencies",
            "method",
            "load_phase",
            "responses",
            "execution_order",
            "solver_options",
            "output",
            "progress",
            "checkpoint",
            "status_file",
            required=("K", "F"),
            exactly_one_of=(
                (
                    "frequency",
                    "angular_frequency",
                    "frequencies",
                    "angular_frequencies",
                ),
            ),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="harmonic_generalized_maxwell",
        analyses=("frequency_domain",),
        accepts=_accept_harmonic_viscoelasticity,
        rejection_reason=_harmonic_viscoelasticity_boundary_rejection,
        lower=_lower_harmonic_viscoelasticity,
        priority=120,
        description=(
            "Lower isotropic generalized-Maxwell storage/loss moduli to a "
            "real-block direct harmonic finite-element system."
        ),
        procedure="standard/direct_harmonic/real_block_complex",
        option_contract=_option_contract(
            "frequency",
            "angular_frequency",
            "method",
            "density",
            "load_phase",
            "temperature",
            "solver_options",
            "output",
            exactly_one_of=(("frequency", "angular_frequency"),),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="quasistatic_generalized_maxwell",
        analyses=("first_order_transient",),
        accepts=_accept_quasistatic_viscoelasticity,
        rejection_reason=_quasistatic_viscoelasticity_boundary_rejection,
        lower=_lower_quasistatic_viscoelasticity,
        priority=120,
        description=(
            "Lower an isotropic generalized-Maxwell solid to exact quadrature "
            "history and incremental global equilibrium."
        ),
        procedure="standard/exact_generalized_maxwell/stateful",
        option_contract=_option_contract(
            "duration",
            "steps",
            "time_points",
            "incrementation",
            "time_error_tolerance",
            "method",
            "quadrature_degree",
            "progress",
            "status_file",
            "checkpoint",
            "amplitude",
            "temperature",
            required=("duration",),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="staggered_thermoelastic",
        analyses=("first_order_transient",),
        accepts=_accept_coupled_thermoelastic,
        lower=_lower_coupled_thermoelastic,
        priority=100,
        description="Experimental shared-mesh 3D linear thermoelasticity; SI, strong boundaries, final snapshot.",
        procedure="standard/staggered_implicit_euler",
        option_contract=_option_contract(
            "progress", "print_every", "checkpoint",
            "dt", "steps", "temperature_departure", "heat_loads", "mechanical_loads",
            "relaxation", "rtol", "max_iterations", "displacement_atol", "temperature_atol",
            required=("dt", "steps", "temperature_departure"),
        ),
    )
)
register_step_provider(
    StepProvider(
        name="implicit_euler_heat_transfer",
        compute_backend="direct",
        analyses=("first_order_transient",),
        accepts=_accept_transient_heat,
        rejection_reason=_transient_heat_rejection,
        lower=_lower_transient_heat,
        priority=100,
        description=(
            "Implicit Euler heat transfer. Use Q or F for the source, not both. "
            "C and K overrides require temperature-independent thermal properties."
        ),
        procedure="standard/implicit_euler",
        option_contract=_option_contract(
            "dt",
            "steps",
            "C",
            "Q",
            "update_load",
            "save_every",
            "print_every",
            "progress",
            "status_file",
            "checkpoint",
            "history",
            "operator_policy",
            required=("dt", "steps"),
        ),
    )
)
register_step_provider(
    _model_material_provider(
        name="nonlinear_steady_heat",
        analyses=("nonlinear_static",),
        diagnose=_steady_nonlinear_heat_rejection,
        accepts=_accept_steady_nonlinear_heat,
        lower=_lower_steady_nonlinear_heat,
        priority=100,
        description="Newton equilibrium for steady conduction with k(T), sources, flux and convection.",
        procedure="standard/newton",
        option_contract=_option_contract(),
    )
)
register_step_provider(
    _model_material_provider(
        name="linear_static_operators",
        compute_backend="direct",
        diagnose=_linear_static_rejection,
        analyses=("linear_static",),
        accepts=_accept_linear_static,
        lower=_lower_linear_static,
        priority=100,
        description="Lower K/F engineering operators to a linear static solve.",
        procedure="standard/linear",
        option_contract=_option_contract(),
    )
)
register_step_provider(
    StepProvider(
        name="finite_strain_j2_mixed_affine_static",
        analyses=("nonlinear_static",),
        accepts=_accept_finite_strain_j2_mixed_affine,
        rejection_reason=_finite_strain_j2_affine_boundary_rejection,
        lower=_lower_finite_strain_j2,
        priority=135,
        description=(
            "Lower logarithmic finite-strain J2 to P2/DG0 3D or Q2/DPC1 "
            "plane-strain mixed equilibrium under exact affine kinematics."
        ),
        procedure=("standard/newton/stateful/mixed_mean_kirchhoff_stress/affine_mpc"),
        option_contract=_option_contract(
            "incrementation",
            "quadrature_degree",
            "output_every",
            "progress",
            "status_file",
            "checkpoint",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="finite_strain_j2_affine_static",
        analyses=("nonlinear_static",),
        accepts=_accept_finite_strain_j2_affine,
        rejection_reason=_finite_strain_j2_affine_boundary_rejection,
        lower=_lower_finite_strain_j2,
        priority=130,
        description=(
            "Lower logarithmic finite-strain J2 to provider-owned quadrature "
            "state and exact affine/MPC Newton equilibrium."
        ),
        procedure="standard/newton/stateful/affine_mpc",
        option_contract=_option_contract(
            "incrementation",
            "quadrature_degree",
            "contact_quadrature_degree",
            "contact_integration",
            "normal_augmentation",
            "output_every",
            "progress",
            "status_file",
            "checkpoint",
            inelastic_increment_feedback=True,
        ),
    )
)
register_step_provider(
    StepProvider(
        name="finite_strain_j2_strong_static",
        analyses=("nonlinear_static",),
        accepts=_accept_finite_strain_j2_strong,
        rejection_reason=_finite_strain_j2_strong_rejection_reason,
        lower=_lower_finite_strain_j2,
        priority=125,
        description=(
            "Lower logarithmic finite-strain J2 to provider-owned quadrature "
            "state and strong-boundary Newton equilibrium, optionally with "
            "fixed frictionless plane MPI on CG1 tetrahedra, or serial "
            "rigid-tool penalty contact: multiple frictionless pairs "
            "and prescribed-moving analytical-plane Coulomb pairs within "
            "their reviewed bounds."
        ),
        procedure="standard/newton/stateful",
        option_contract=_option_contract(
            "incrementation",
            "quadrature_degree",
            "contact_quadrature_degree",
            "contact_integration",
            "normal_augmentation",
            "amplitude",
            "output_every",
            "progress",
            "status_file",
            "checkpoint",
            inelastic_increment_feedback=True,
        ),
    )
)
register_step_provider(
    StepProvider(
        name="j2_small_strain_static",
        compute_backend="newton",
        analyses=("nonlinear_static",),
        accepts=_accept_j2,
        rejection_reason=_j2_boundary_rejection,
        lower=_lower_j2,
        priority=110,
        description=(
            "Small-strain J2 in 3D, axisymmetry or unit-thickness plane strain/stress "
            "(planar: PETSc). Newton equilibrium with consistent tangent and cutback."
        ),
        procedure="standard/newton/stateful",
        option_contract=_option_contract(
            "incrementation",
            "quadrature_degree",
            "progress",
            "status_file",
            "amplitude",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="mixed_neo_hookean_constant_pressure",
        analyses=("nonlinear_static",),
        accepts=_accept_mixed_neo_hookean,
        lower=_lower_mixed_neo_hookean,
        priority=115,
        description=(
            "Lower P2 displacement and DG0 pressure to mixed finite-strain "
            "hyperelastic equilibrium."
        ),
        procedure="standard/newton/mixed_constant_pressure",
        option_contract=_option_contract(
            "measure",
            "petsc_options_prefix",
            "incrementation",
            "increments",
            "load_factors",
            "output_every",
            "progress",
            "status_file",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="decoupled_fabric_membrane_static",
        analyses=("nonlinear_static",),
        accepts=_accept_fabric_membrane,
        lower=_lower_fabric_membrane,
        priority=130,
        description=(
            "Lower one or more named woven layers with independent yarn-tension "
            "and trellising-shear channels to finite-kinematics in-plane "
            "membrane equilibrium."
        ),
        procedure="standard/newton/fabric_membrane",
        option_contract=_option_contract(
            "measure",
            "petsc_options_prefix",
            "incrementation",
            "increments",
            "load_factors",
            "output_every",
            "progress",
            "status_file",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="saint_venant_kirchhoff_finite_strain_static",
        analyses=("nonlinear_static",),
        accepts=_accept_geometric_elasticity,
        lower=_lower_neo_hookean,
        priority=110,
        description="Total-Lagrangian elastic solids with exact plane-stress condensation, finite rotations and consistent Newton tangent.",
        procedure="standard/newton",
        option_contract=_option_contract(
            "measure",
            "petsc_options_prefix",
            "incrementation",
            "increments",
            "load_factors",
            "output_every",
            "progress",
            "status_file",
        ),
    )
)
register_step_provider(
    StepProvider(
        name="neo_hookean_finite_strain_static",
        analyses=("nonlinear_static",),
        accepts=_accept_neo_hookean,
        lower=_lower_neo_hookean,
        priority=100,
        description=(
            "Lower a supported displacement-based hyperelastic material to "
            "total-Lagrangian equilibrium."
        ),
        procedure="standard/newton",
        option_contract=_option_contract(
            "measure",
            "petsc_options_prefix",
            "incrementation",
            "increments",
            "load_factors",
            "output_every",
            "progress",
            "status_file",
        ),
    )
)
register_step_provider(
    _model_material_provider(
        name="linear_structural_modes",
        analyses=("modal",),
        accepts=_accept_modal,
        lower=_lower_modal,
        priority=110,
        description="Lower K/M operators to a constrained generalized Hermitian modal solve.",
        procedure="standard/generalized_hermitian_eigenproblem",
        option_contract=_option_contract(
            "M",
            "modes",
            "target_frequency",
            "tolerance",
            "maximum_iterations",
            "rigid_mode_tolerance",
            required=("modes",),
        ),
    )
)
register_step_provider(
    _model_material_provider(
        name="implicit_structural_dynamics",
        compute_backend="direct",
        methods=("newmark", "generalized_alpha"),
        analyses=("second_order_dynamics",),
        accepts=_accept_implicit_dynamics,
        lower=_lower_implicit_dynamics,
        priority=110,
        description="Lower second-order operators to Newmark/generalized-alpha.",
        procedure="standard/newmark_or_generalized_alpha",
        option_contract=_option_contract(
            "dt",
            "steps",
            "method",
            "spectral_radius",
            "M",
            "C",
            "state",
            "update_load",
            "progress",
            "status_file",
            "checkpoint",
            "history",
            "save_every",
            "print_every",
            "operator_policy",
            required=("dt", "steps"),
        ),
    )
)
register_step_provider(
    _model_material_provider(
        name="central_difference_explicit_dynamics",
        methods=(None, "explicit_dynamics", "central_difference"),
        analyses=("explicit_dynamics", "second_order_dynamics"),
        accepts=_accept_explicit_dynamics,
        lower=_lower_explicit_dynamics,
        priority=100,
        description=(
            "Central difference with registered elastic materials, or an expert "
            "residual and mass (lumped operator or inverse diagonal) with numeric dt. "
        ),
        procedure="explicit/central_difference",
        option_contract=_ExplicitDynamicsOptions(
            "dt",
            "steps",
            "duration",
            "method",
            "residual",
            "state",
            "mass",
            "prescribed",
            "update_load",
            "save_every",
            "print_every",
            "history_every",
            "progress",
            "status_file",
            "checkpoint",
            "history",
            required=("dt",),
            exactly_one_of=(("steps", "duration"),),
        ),
    )
)


def _accept_buckling(model, request):
    return (_is_vector_target(request.target)
            and request.option("reference_axial_force") is None
            and getattr(model.study, "physics", None) == "solid_mechanics"
            and _all_materials_support(model, request, _supports_elasticity))


def _lower_buckling(model, request):
    from .mechanics.buckling import lower_buckling
    return lower_buckling(model, request)


def _shell_buckling_rejection(model, request):
    if getattr(request.target, "kind", None) != "shell":
        return None
    if (getattr(model.study, "physics", None) != "solid_mechanics"
            or model.study.dimension != 3 or model.study.assumption != "shell"):
        return "Use buckling_solid(dimension=3, assumption='shell')."
    if (model.materials or model.loads or model.eigenstrains or model.boundary_models
            or request.option("F") is not None or request.option("solver_options") is not None):
        return "Specify section in K and load the separate preload model only."
    K = request.option("K")
    if K is None:
        return None  # Missing required inputs belong to StepOptionContract.
    from .operators.geometric import _shell_reference_error
    reference = request.option("reference_displacement")
    problem = _shell_reference_error(
        K, getattr(reference, "value", reference), request.option("follower_pressure"))
    if problem:
        return problem
    target = request.target
    if target.space.mesh is not model.domain or K.expression.arguments() != (target.test, target.trial):
        return "Use this model's shell space for both K and target."
    return None


def _accept_shell_buckling(model, request):
    return (getattr(request.target, "kind", None) == "shell"
            and _shell_buckling_rejection(model, request) is None)


register_step_provider(StepProvider(
    name="linear_shell_buckling", analyses=("linear_buckling",),
    accepts=_accept_shell_buckling, lower=_lower_buckling, priority=115,
    rejection_reason=_shell_buckling_rejection,
    description="Shell membrane prestress with optional symmetric pressure stiffness.",
    procedure="standard/generalized_nonhermitian_eigenproblem",
    option_contract=StepOptionContract(
        accepted=("K", "F", "solver_options", "reference_displacement", "reference_name",
                  "follower_pressure", "target_factor", "constraints", "modes",
                  "tolerance", "maximum_iterations", "name", "output"),
        required=("K", "reference_displacement", "reference_name")),
))


def _accept_beam_buckling(model, request):
    return (_is_vector_target(request.target)
            and getattr(model.study, "physics", None) == "solid_mechanics"
            and getattr(request.option("K"), "kind", None) in
            {"timoshenko_beam", "euler_bernoulli_beam", "line_shell"})


register_step_provider(StepProvider(
    name="linear_beam_buckling", analyses=("linear_buckling",),
    accepts=_accept_beam_buckling, lower=_lower_buckling, priority=115,
    description="Straight beam stability under a uniform signed axial force (negative compression).",
    procedure="standard/generalized_nonhermitian_eigenproblem",
    option_contract=StepOptionContract(
        # model.step forwards F=None and solver_options=None even when
        # omitted. lower_buckling rejects actual force or solver overrides.
        accepted=("K", "F", "solver_options", "reference_axial_force", "reference_name", "constraints", "modes",
                  "tolerance", "maximum_iterations", "name", "output"),
        required=("K", "reference_axial_force", "reference_name")),
))


register_step_provider(StepProvider(
    name="linear_solid_buckling", analyses=("linear_buckling",),
    accepts=_accept_buckling, lower=_lower_buckling, priority=110,
    description="Experimental conservative initial-stress solid buckling with an indefinite geometric pencil.",
    procedure="standard/generalized_nonhermitian_eigenproblem",
    option_contract=StepOptionContract(
        accepted=("K", "F", "solver_options", "reference_displacement", "reference_name", "base_displacement", "base_name",
                  "constraints", "modes", "tolerance", "maximum_iterations", "name", "output"),
        required=("reference_displacement", "reference_name")),
))


def _accept_arc_length(model, request):
    return getattr(request.procedure, "algorithm", None) == "spherical_arc_length"


def _lower_arc_length(model, request):
    from .mechanics.continuation import lower_arc_length

    return lower_arc_length(model, request)


register_step_provider(
    StepProvider(
        name="hyperelastic_spherical_arc_length",
        analyses=("nonlinear_static",),
        accepts=_accept_arc_length,
        lower=_lower_arc_length,
        priority=1000,
        description="Serial sparse continuation adapter for conservative hyperelastic solids.",
        procedure="standard/spherical_arc_length",
        option_contract=StepOptionContract(
            accepted=(
                "K",
                "F",
                "solver_options",
                "material",
                "constraints",
                "arc_options",
                "increments",
                "name",
                "output",
            ),
            required=("increments",),
        ),
    )
)


def _accept_composite_tet(model, request):
    from .elements import CompositeTet10Policy
    method = _procedure_method(model, request)
    policy = request.option("element_policy") or getattr(getattr(request.target, "function_space", None), "_agentfem_element_policy", None)
    return (isinstance(policy, CompositeTet10Policy)
            and _is_vector_target(request.target)
            and (method is None or _normalize(method) in {"central_difference", "explicit_dynamics"}))


def _lower_composite_tet(model, request):
    from ._step_composite_tet import lower
    return lower(model, request)


register_step_provider(StepProvider(
    name="composite_tet10_explicit",
    analyses=("explicit_dynamics", "second_order_dynamics"),
    accepts=_accept_composite_tet,
    lower=_lower_composite_tet,
    priority=181,
    description="Experimental affine composite Tet10 elastic dynamics with positive mass and piecewise-linear output; not Abaqus C3D10M.",
    procedure="explicit/central_difference",
    option_contract=_option_contract("element_policy", "dt", "steps", "save_every", "print_every",
        "history_every", "progress", "status_file", "checkpoint", required=("dt", "steps")),
))
