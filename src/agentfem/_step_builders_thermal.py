# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Linear and thermal scientific Step builders.\n\nThis private family module keeps steady and transient heat-transfer lowering\nindependent from nonlinear solid, inelastic, modal, and dynamics builders.\n"""

from __future__ import annotations

import numpy as np

from ._model_support import describe as _describe
from . import constraints as constraint_api
from . import loads as load_api
from ._thermal_facets import thermal_terms


def steady_heat_rejection(model, *, K, F):
    """Avoid silent double weighting and freezing a temperature law by mistake."""
    from .materials.properties import TemperaturePropertyTable

    if model.study.assumption == "axisymmetric" and (K is not None or F is not None):
        return ("Use registered conductivity and thermal loads for axisymmetric heat; "
                "explicit K/F have no declared radial weight.")
    if K is None and any(isinstance(getattr(r.item, "conductivity", None), TemperaturePropertyTable)
                         for r in model.materials):
        return "Temperature-dependent conductivity requires steady_heat_transfer(nonlinear=True)."
    return None


def _weighted_terms(model, target, *, include_loads):
    from dataclasses import replace
    from . import _axisymmetric
    from .boundary_models.thermal import ConvectionBoundary

    boundaries, loads = thermal_terms(model, include_loads=include_loads)
    if model.study.assumption == "axisymmetric":
        weight = _axisymmetric.integration_weight(target, model.study)
        if not all(isinstance(item, ConvectionBoundary) for item in boundaries):
            raise ValueError("Axisymmetric heat supports convection boundaries only.")
        boundaries = tuple(replace(item, coefficient=item.coefficient * weight) for item in boundaries)
    return boundaries, loads


def nonlinear_steady_heat(model, *, target, constraints, solver_options, name):
    """Use the existing nonlinear residual solver with a consistent d(k grad T)/dT."""
    import ufl
    from . import problems

    selected = model.constraints if constraints is None else constraints
    model.check(target=target, step_options={"constraints": selected})
    update = model._time_update_callback()
    if update is not None:
        update(1.)
    boundaries, loads = _weighted_terms(model, target, include_loads=True)
    temperature = target.value
    residual = ufl.action(model.conduction(target).expression, temperature)
    for item in boundaries:
        residual += item.residual(temperature, target.test)
    if loads:
        residual -= model.external_force(target, loads=loads).expression
    problem = problems.nonlinear(
        residual, temperature, jacobian=ufl.derivative(residual, temperature, target.trial),
        constraints=selected, solver_options=solver_options, name=name,
    )
    problem.solution_unit = _linear_static_result_units(model).get("primary")
    return model.add_step(problem)


def linear_static(
    model,
    *,
    target,
    K=None,
    F=None,
    constraints=None,
    solver_options=None,
    name: str = "linear_static",
):
    """Build and register a linear static or steady conduction Step."""

    from . import operators, problems

    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "K": K,
            "F": F,
            "constraints": selected_constraints,
        },
    )
    update_at_step_end = model._time_update_callback()
    if update_at_step_end is not None:
        update_at_step_end(1.0)

    if getattr(model.study, "is_heat_transfer", False):
        rejection = steady_heat_rejection(model, K=K, F=F)
        if rejection:
            raise ValueError(rejection)
        boundaries, loads = _weighted_terms(model, target, include_loads=F is None)
        boundary_stiffness, boundary_source = _thermal_boundary_terms(boundaries, target)
        if K is None:
            K = model.conduction(target)
        if boundary_stiffness:
            K = operators.combine(
                K,
                *boundary_stiffness,
                name="K_thermal",
                kind="conduction_and_exchange",
            )
        if F is None:
            sources = []
            if loads:
                sources.append(model.external_force(target, loads=loads))
            sources.extend(boundary_source)
            F = (
                operators.combine(*sources, name="Q", kind="thermal_source")
                if sources
                else operators.heat_source_vector(0.0, target)
            )
    else:
        eigenstrain_sources = tuple(model.eigenstrains)
        constitutive_temperature = _eigenstrain_temperature(eigenstrain_sources)
        K = (
            K
            if K is not None
            else model.stiffness(target, temperature=constitutive_temperature)
        )
        from .boundary_models import ElasticFoundation

        foundation_models = tuple(
            item
            for item in model.boundary_models
            if isinstance(item, ElasticFoundation)
        )
        unsupported_boundary_models = tuple(
            getattr(item, "name", type(item).__name__)
            for item in model.boundary_models
            if not isinstance(item, ElasticFoundation)
        )
        if unsupported_boundary_models:
            raise ValueError(
                "Linear static solids cannot consume these boundary models: "
                f"{unsupported_boundary_models}. Select a provider that owns "
                "their residual, tangent, reaction, work and energy semantics."
            )
        foundation_terms = tuple(item.operator(target) for item in foundation_models)
        if foundation_terms:
            K = operators.combine(
                K,
                *foundation_terms,
                name="K_with_foundation",
                kind="solid_and_foundation_stiffness",
            )
        if F is None:
            sources = []
            if model.loads:
                sources.append(model.external_force(target))
            if eigenstrain_sources:
                from .operators import _model_lowering

                sources.extend(
                    _model_lowering.lower_thermal_expansion(
                        target,
                        source,
                        assignments=tuple(model.materials),
                        study=model.study,
                        name=f"F_{source.name}",
                    )
                    for source in eigenstrain_sources
                )
            if sources:
                F = (
                    sources[0]
                    if len(sources) == 1
                    else operators.combine(
                        *sources,
                        name="F",
                        kind="external_and_eigenstrain_load",
                    )
                )
            else:
                value_shape = tuple(getattr(target.value, "ufl_shape", ()))
                zero = (
                    0.0
                    if not value_shape
                    else tuple(0.0 for _ in range(value_shape[0]))
                )
                F = model.external_force(
                    target,
                    load=load_api.body_force(
                        zero,
                        target=target,
                        name="zero_external_force",
                    ),
                )

    result_field_factory = None
    result_sources = tuple(model.eigenstrains)
    if (
        getattr(model.study, "is_solid_mechanics", False)
        and model.materials
        and (
            result_sources
            or all(
                _thermal_expansion_is_zero(record.item) for record in model.materials
            )
        )
    ):
        assignments = tuple(model.materials)

        def result_field_factory(requested=None):
            from . import results

            isotropic = all(
                hasattr(record.item, "young") and hasattr(record.item, "poisson")
                for record in assignments
            )
            defaults = results.preselected_fields(
                physics="solid_mechanics",
                finite_strain=False,
            )[1:]
            if result_sources:
                defaults = ("S", "E_TOTAL", "E_EIGEN", "E_MECH", "MISES")
            variables = tuple(defaults if requested is None else requested)
            if (
                not isotropic
                and requested is None
                and getattr(model.study, "assumption", None) == "plane_strain"
            ):
                variables = tuple(item for item in variables if item != "MISES")
            return results.small_strain_partition_fields(
                target,
                assignments,
                study=model.study,
                variables=variables,
                eigenstrains=result_sources,
            )

    step = problems.linear_static(
        K,
        F,
        study=model.study,
        unknown=target,
        constraints=selected_constraints,
        solver_options=solver_options,
        result_field_factory=result_field_factory,
        result_units=_linear_static_result_units(model),
        name=name,
    )
    if not getattr(model.study, "is_heat_transfer", False):
        if result_sources:
            step.result_work_basis = "equivalent_eigenstrain"
        step.constraint_assets = (
            *constraint_api.constraint_assets(selected_constraints),
            *foundation_models,
        )
    return model.add_step(step)


def _uses_enthalpy(materials):
    return any(getattr(item, "state_dependent_heat_transfer", False) for item in materials)


def heat_operator_rejection(materials, *, C, K, Q=None, study=None) -> str | None:
    """Shared admission rule for discovery and the compatibility builder."""

    if getattr(study, "assumption", None) == "axisymmetric":
        if any(term is not None for term in (C, K, Q)):
            return "Use registered materials and loads: explicit C/K/Q have no declared radial weight."
        if _uses_enthalpy(materials):
            return "Axisymmetric transient heat requires temperature-independent properties."
    if (C is not None or K is not None) and _uses_enthalpy(materials):
        return (
            "Temperature-dependent heat transfer builds one consistent "
            "enthalpy/conduction residual. Do not also pass C= or K=."
        )
    return None


def heat_transfer(
    model,
    *,
    target,
    dt: float,
    steps: int,
    material=None,
    C=None,
    K=None,
    Q=None,
    constraints=None,
    solver_options=None,
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    progress=True,
    status_file=None,
    checkpoint=None,
    operator_policy: str = "auto",
    name: str = "transient_heat",
):
    """Build and register one implicit-Euler heat-transfer Step."""

    import ufl
    from dolfinx import fem

    from . import operators, problems

    records = (
        (model._material_record(material),)
        if material is not None
        else tuple(model.materials)
    )
    materials = tuple(record.item for record in records)
    rejection = heat_operator_rejection(materials, C=C, K=K, Q=Q, study=model.study)
    if rejection is not None:
        raise ValueError(rejection)
    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "material": material,
            "C": C,
            "K": K,
            "Q": Q,
            "dt": dt,
            "steps": steps,
            "constraints": selected_constraints,
        },
    )
    if hasattr(model.study, "require"):
        model.study.require(
            analysis="first_order_transient",
            physics="heat_transfer",
        )
    if not records:
        raise ValueError("A transient heat Step requires at least one material.")
    previous = fem.Function(target.space, name="TemperaturePrevious")
    previous.x.array[:] = target.value.x.array
    previous.x.scatter_forward()
    if _uses_enthalpy(materials):
        return model.add_step(
            _nonlinear_heat_transfer(
                model,
                target=target,
                previous=previous,
                records=records,
                dt=dt,
                steps=steps,
                Q=Q,
                constraints=constraints,
                solver_options=solver_options,
                update_load=update_load,
                save_every=save_every,
                print_every=print_every,
                progress=progress,
                status_file=status_file,
                checkpoint=checkpoint,
                operator_policy=operator_policy,
                name=name,
            )
        )
    capacity = model.heat_capacity(target, material) if C is None else C
    stiffness = model.conduction(target, material) if K is None else K
    if isinstance(capacity, ufl.Form):
        capacity = operators.from_ufl(capacity, name="C", role="matrix")
    if isinstance(stiffness, ufl.Form):
        stiffness = operators.from_ufl(stiffness, name="K", role="matrix")
    operators.first_order_system(capacity, stiffness, Q).check()
    boundaries, loads = _weighted_terms(model, target, include_loads=Q is None)
    boundary_stiffness, boundary_source = _thermal_boundary_terms(boundaries, target)
    if boundary_stiffness:
        stiffness = operators.combine(
            stiffness,
            *boundary_stiffness,
            name="K_thermal",
            kind="conduction_and_exchange",
        )
    source = Q
    if source is None and loads:
        source = model.external_force(target, loads=loads)
    if boundary_source:
        source = operators.combine(
            *((() if source is None else (source,)) + tuple(boundary_source)),
            name="Q_thermal",
            kind="thermal_source",
        )
    # Use the same C on both sides of implicit Euler. Keep the action symbolic:
    # the accepted temperature changes between solves even when C is reused.
    history = operators.from_ufl(
        ufl.action(capacity.expression, previous),
        name="Q_capacity_history",
        kind="heat_capacity_vector",
        family="heat_capacity",
        role="vector",
    )
    return model.add_step(
        problems.first_order_transient_run(
            capacity=capacity,
            stiffness=stiffness,
            history=history,
            source=source,
            current=target.value,
            previous=previous,
            dt=dt,
            steps=steps,
            study=model.study,
            constraints=selected_constraints,
            solver_options=solver_options,
            update_load=model._time_update_callback(update_load),
            save_every=save_every,
            print_every=print_every,
            progress=progress,
            status_file=status_file,
            checkpoint_policy=checkpoint,
            operator_policy=operator_policy,
            name=name,
        )
    )


def _nonlinear_heat_transfer(
    model,
    *,
    target,
    previous,
    records,
    dt,
    steps,
    Q,
    constraints,
    solver_options,
    update_load,
    save_every,
    print_every,
    progress,
    status_file,
    checkpoint,
    operator_policy,
    name,
):
    """Build conservative ``k(T), c_p(T)`` implicit heat transfer."""

    import ufl

    from . import operators, problems
    from .diagnostics import StateDependentThermalBalanceMonitor

    temperature = target.value
    test = ufl.TestFunction(target.space)
    direction = ufl.TrialFunction(target.space)
    residual = 0
    content_form = 0
    for record in records:
        if len(records) > 1 and record.region is None:
            raise ValueError(
                "Multiple-material nonlinear heat transfer requires a region "
                "for every material."
            )
        selected = record.item
        measure = record.region.measure if record.region is not None else ufl.dx
        if not hasattr(selected, "conductivity") or not hasattr(
            selected, "specific_heat"
        ):
            raise ValueError(
                f"Material {_describe(selected)!r} does not define conductivity "
                "and specific heat."
            )
        conductivity = (
            selected.conductivity_at(temperature)
            if hasattr(selected, "conductivity_at")
            else selected.conductivity
        )
        if hasattr(selected, "volumetric_enthalpy"):
            current_enthalpy = selected.volumetric_enthalpy(temperature)
            previous_enthalpy = selected.volumetric_enthalpy(previous)
        else:
            capacity = selected.density * selected.specific_heat
            current_enthalpy = capacity * temperature
            previous_enthalpy = capacity * previous
        residual += (
            (current_enthalpy - previous_enthalpy) / float(dt) * test
            + conductivity * ufl.dot(ufl.grad(temperature), ufl.grad(test))
        ) * measure
        content_form += current_enthalpy * measure

    outward_forms = []
    boundary_sources = []
    unsupported = []
    boundaries, loads = thermal_terms(model, include_loads=Q is None)
    for boundary in boundaries:
        if hasattr(boundary, "residual"):
            residual += boundary.residual(temperature, test)
            if hasattr(boundary, "outward_heat_rate_form"):
                outward_forms.append(boundary.outward_heat_rate_form(temperature))
            if hasattr(boundary, "source"):
                boundary_sources.append(boundary.source(target))
        else:
            unsupported.append(getattr(boundary, "name", type(boundary).__name__))
    if unsupported:
        raise ValueError(
            "Nonlinear heat transfer cannot consume these boundary models: "
            f"{unsupported}."
        )

    source = Q
    if source is None and loads:
        source = model.external_force(target, loads=loads)
    if source is not None:
        residual -= getattr(source, "expression", source)
    monitor_source = source
    if boundary_sources:
        monitor_source = operators.combine(
            *((() if source is None else (source,)) + tuple(boundary_sources)),
            name="Q_thermal_ledger",
            kind="thermal_source",
        )
    jacobian = ufl.derivative(residual, temperature, direction)
    return problems.nonlinear_first_order_transient_run(
        residual=residual,
        jacobian=jacobian,
        current=temperature,
        previous=previous,
        dt=dt,
        steps=steps,
        study=model.study,
        constraints=model.constraints if constraints is None else constraints,
        solver_options=solver_options,
        update_load=model._time_update_callback(update_load),
        save_every=save_every,
        print_every=print_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint,
        operator_policy=operator_policy,
        history_monitor=StateDependentThermalBalanceMonitor(
            content_form=content_form,
            source=monitor_source,
            dt=float(dt),
            outward_forms=tuple(outward_forms),
        ),
        name=name,
    )


def _thermal_boundary_terms(boundaries, target):
    stiffness = []
    source = []
    unsupported = []
    for item in boundaries:
        if hasattr(item, "operator") and hasattr(item, "source"):
            stiffness.append(item.operator(target))
            source.append(item.source(target))
        else:
            unsupported.append(getattr(item, "name", type(item).__name__))
    if unsupported:
        raise ValueError(
            f"Heat-transfer steps cannot consume these boundary models: {unsupported}."
        )
    return tuple(stiffness), tuple(source)


def _thermal_expansion_is_zero(material) -> bool:
    selected = getattr(material, "thermal_expansion", 0.0)
    if hasattr(selected, "values"):
        return bool(np.all(np.asarray(selected.values, dtype=float) == 0.0))
    return float(selected or 0.0) == 0.0


def _eigenstrain_temperature(sources):
    temperatures = tuple(
        value
        for value in (
            source.constitutive_temperature()
            for source in sources
            if callable(getattr(source, "constitutive_temperature", None))
        )
        if value is not None
    )
    if not temperatures:
        return None
    selected = temperatures[0]
    if any(value is not selected for value in temperatures[1:]):
        raise ValueError(
            "Automatic thermoelastic stiffness requires one shared temperature "
            "field. Build K explicitly when independent temperature sources are needed."
        )
    return selected


def _linear_static_result_units(model) -> dict[str, str | None]:
    """Lower a declared consistent unit system into result-field units."""

    unit_system = model.unit_system
    if unit_system is None:
        return {}
    if getattr(model.study, "is_heat_transfer", False):
        return {"primary": getattr(unit_system, "temperature", None)}
    if not getattr(model.study, "is_solid_mechanics", False):
        return {}
    stress = getattr(unit_system, "stress", None)
    return {
        "primary": getattr(unit_system, "length", None),
        **{name: getattr(unit_system, "force", None) for name in (
            "external_force_resultant", "reaction_force_resultant",
            "provider_reaction_force_resultant", "force_balance_residual",
        )},
        **{name: getattr(unit_system, "energy", None) for name in (
            "strain_energy", "natural_load_work", "prescribed_motion_work",
            "provider_constraint_work", "external_work", "energy_balance_error",
            "quadratic_system_energy", "equivalent_load_work",
            "algebraic_work_balance_error",
        )},
        "relative_force_balance_error": "1",
        "S": stress,
        "S_MATERIAL": stress,
        "MISES": stress,
        "SENER": stress,
        "E": "1",
        "E_TOTAL": "1",
        "E_EIGEN": "1",
        "E_MECH": "1",
        "E_MATERIAL": "1",
    }


__all__ = ()
