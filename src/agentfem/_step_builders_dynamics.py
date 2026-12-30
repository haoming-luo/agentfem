# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Time-domain dynamics and modal Step builders."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ._model_support import target_space as _space
from ._model_support import asset_tuple as _as_tuple
from ._model_support import domain as _domain
from . import constraints as constraint_api
from . import loads as load_api
from . import state as state_api


def _explicit_inertia(mass, state):
    """Keep the integrator's inverse diagonal distinct from physical mass."""

    if not isinstance(mass, np.ndarray):
        return mass
    from . import assembly, operators
    from .kernel import dofs

    space = state.u.function_space
    comm = space.mesh.comm
    owned = dofs.owned_size(state.u)
    if comm.allreduce(int(mass.ndim != 1 or mass.size < owned)):
        raise ValueError("Explicit inverse mass requires one entry per owned degree of freedom.")
    # A bare array is M^-1 by central_difference's public contract. Energy,
    # work and mass-proportional terms instead need M, on the same owned DOFs.
    inverse = mass[:owned].copy()
    return operators.LumpedMassOperator(
        mass=assembly.inverse_diagonal(inverse, comm=comm),
        inv_mass=inverse,
        function_space=space,
        scheme="inverse_diagonal",
    )


def _explicit_external_force(model, target):
    """Bind distributed and discrete forces once, preserving their work pairs."""
    from . import operators

    ordinary = [
        item for item in model.loads if not isinstance(item, load_api.NodalForce)
    ]
    discrete = [
        item.bind(target)
        for item in model.loads
        if isinstance(item, load_api.NodalForce)
    ]
    external_parts = (
        [operators.force_vector(target, ordinary, study=model.study)]
        if ordinary
        else []
    ) + discrete
    external = (
        operators.combine(*external_parts, name="F") if external_parts else None
    )
    return external


def explicit_dynamics(
    model,
    *,
    target,
    dt: float | str,
    steps: int | None = None,
    duration: float | None = None,
    residual=None,
    state=None,
    mass=None,
    cohesive_force=None,
    prescribed=(),
    constraints=None,
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    history_every: int = 1,
    progress=True,
    status_file=None,
    checkpoint=None,
    name: str = "explicit_dynamics",
):
    """Build small-strain or expert-residual central-difference dynamics."""

    from . import problems
    from . import time as time_api
    from .constitutive import hyperelasticity

    if duration is not None and (steps is not None or dt != "auto" or residual is not None):
        raise ValueError("Use duration only with automatic linear explicit dt, without steps.")
    finite_strain_materials = tuple(
        record.item
        for record in model.materials
        if hyperelasticity.is_finite_strain_hyperelastic(record.item)
    )
    if residual is None and finite_strain_materials:
        if duration is not None:
            raise ValueError("Use steps for finite-strain explicit dynamics.")
        if len(finite_strain_materials) != len(model.materials):
            raise TypeError(
                "Automatic Explicit cannot mix small-strain and finite-strain "
                "materials in one model. Use one compatible kinematic family or "
                "pass an expert residual and mass explicitly."
            )
        if prescribed:
            raise ValueError(
                "Use registered constraints for automatic finite-strain "
                "Explicit, or pass an expert residual explicitly."
            )
        return finite_strain_explicit_dynamics(
            model,
            target=target,
            dt=dt,
            steps=steps,
            state=state,
            mass=mass,
            cohesive_force=cohesive_force,
            constraints=constraints,
            update_load=update_load,
            save_every=save_every,
            print_every=print_every,
            history_every=history_every,
            progress=progress,
            status_file=status_file,
            checkpoint=checkpoint,
            name=name,
        )
    if cohesive_force is not None:
        raise ValueError(
            "A separate cohesive_force requires automatic finite-strain Explicit. "
            "For an expert residual, include the cohesive force in the residual."
        )
    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "mass": mass,
            "residual": residual,
            "method": "central_difference",
            "dt": dt,
            **({"steps": steps} if duration is None else {"duration": duration}),
            "constraints": selected_constraints,
        },
    )
    selected_state = (
        state if state is not None else state_api.second_order_state(target)
    )
    from .operators import IncrementalResidual
    if isinstance(residual, IncrementalResidual):
        residual.validate_binding(selected_state, model, checkpoint)
    selected_mass = (
        model.lumped_mass(target) if mass is None else _explicit_inertia(mass, selected_state)
    )
    integrator = time_api.explicit.central_difference(
        state=selected_state,
        mass=selected_mass,
    )
    energy_stiffness = None
    stability = None
    if residual is None:
        energy_stiffness = model.stiffness(target)
        from .time.stability import linear_solid_stability

        if not isinstance(mass, np.ndarray) and hasattr(selected_mass, "mass"):
            stability = linear_solid_stability(energy_stiffness, selected_mass)
        if dt == "auto":
            if stability is None:
                raise ValueError(
                    "Automatic dt requires an explicit mass operator, not a bare inverse diagonal."
                )
            dt = stability.selected
            if duration is not None:
                from .time.stability import _uniform_increments
                steps, dt = _uniform_increments(duration, dt)
        elif not np.isfinite(float(dt)) or float(dt) <= 0:
            raise ValueError("Explicit dt must be positive or 'auto'.")
        external = _explicit_external_force(model, target)
        residual = model.force_balance(
            internal=model.internal_force(selected_state.u),
            external=external,
        )
    else:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("An expert residual requires a finite positive dt.")
    selected_prescribed = tuple(_as_tuple(prescribed)) + tuple(
        constraint_api.dirichlet_constraints(selected_constraints)
    )
    step = problems.explicit_dynamics(
        state=selected_state,
        integrator=integrator,
        residual=residual,
        stiffness=energy_stiffness,
        stability=stability,
        study=model.study,
        prescribed=selected_prescribed,
        constraints=selected_constraints,
        update_load=model._time_update_callback(
            update_load,
            include_constraints=False,
        ),
        dt=dt,
        steps=steps,
        save_every=save_every,
        print_every=print_every,
        history_every=history_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint,
        name=name,
    )
    if energy_stiffness is not None and any(
        isinstance(item, load_api.NodalForce) for item in model.loads
    ):
        from . import operators
        from .diagnostics import LinearDynamicWorkMonitor

        # This bounded route excludes prescribed support motion: its work
        # would need a separate reaction channel.
        if any(hasattr(item, "update") for item in selected_prescribed):
            raise NotImplementedError(
                "AFM-NODAL-FORCE: moving supports require reaction-work integration."
            )
        support_values = np.zeros_like(selected_state.u.x.array)
        for condition in time_api.explicit._collect_bcs(selected_prescribed, None):
            condition.set(support_values)
        if selected_state.u.function_space.mesh.comm.allreduce(
            float(np.max(np.abs(support_values), initial=0.0))
        ) > 0:
            raise NotImplementedError(
                "AFM-NODAL-FORCE: this energy ledger requires homogeneous stationary supports."
            )
        step.history_monitor = LinearDynamicWorkMonitor(
            mass=selected_mass,
            stiffness=energy_stiffness,
            external=external,
            displacement=selected_state.u,
        )
        # At t=0 a nonzero nodal force must seed acceleration before prediction.
        if state is None:
            initial = operators.assemble_vector(residual)
            try:
                integrator.solve_acceleration(initial)
                integrator.state.a.x.array[:] = integrator.state.a_next.x.array
                integrator.state.a.x.scatter_forward()
                time_api.explicit.project_homogeneous_kinematics(
                    integrator.state.a,
                    prescribed=selected_prescribed,
                    constraints=selected_constraints,
                )
            finally:
                from .backends._dual import release
                release(initial)
    return model.add_step(step)


def finite_strain_explicit_dynamics(
    model,
    *,
    target,
    dt: float | str | None = "auto",
    steps: int,
    material=None,
    state=None,
    mass=None,
    cohesive_force=None,
    contact_pairs=None,
    contact_projection_options=None,
    constraints=None,
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    history_every: int = 1,
    progress=True,
    status_file=None,
    checkpoint=None,
    stability_safety: float = 0.8,
    mass_damping: float = 0.0,
    name: str = "finite_strain_explicit_dynamics",
):
    """Build current-state Total-Lagrangian central-difference dynamics."""

    import ufl

    from . import boundary_models, fracture, problems
    from . import time as time_api
    from .constitutive import hyperelasticity

    if any(
        isinstance(record.item, hyperelasticity.SaintVenantKirchhoffProperties)
        for record in model.materials
    ):
        raise NotImplementedError(
            "Saint-Venant--Kirchhoff currently supports static solid studies only."
        )

    records = _finite_strain_material_records(model, material)
    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "material": material,
            "method": "central_difference",
            "dt": dt,
            "steps": steps,
            "constraints": selected_constraints,
        },
    )
    if hasattr(model.study, "require"):
        model.study.require(analysis="second_order_dynamics", physics="solid_mechanics")
    for record in records:
        properties = record.item
        if not hyperelasticity.is_finite_strain_hyperelastic(properties):
            raise TypeError(
                "model.step with finite-strain Explicit requires every active "
                "material to use a supported hyperelastic law; "
                f"{getattr(properties, 'name', type(properties).__name__)!r} does not."
            )
        if not hyperelasticity.supports_hyperelastic_study(
            properties,
            dimension=getattr(model.study, "dimension", 0),
            assumption=getattr(model.study, "assumption", None),
        ):
            raise ValueError(
                "The Study dimension/assumption has no formulation for the "
                "hyperelastic material "
                f"{getattr(properties, 'name', type(properties).__name__)!r}."
            )
        if properties.density is None:
            raise ValueError(
                "Finite-strain Explicit requires density for every active material; "
                f"{getattr(properties, 'name', type(properties).__name__)!r} has none."
            )
    material_measures = tuple(
        (record.item, record.region.measure if record.region is not None else ufl.dx)
        for record in records
    )
    selected_state = (
        state if state is not None else state_api.second_order_state(target)
    )
    if cohesive_force is not None:
        cohesive_force = cohesive_force.for_displacement(selected_state.u)
    selected_mass = (
        model.lumped_mass(target, material=material)
        if mass is None else _explicit_inertia(mass, selected_state)
    )
    selected_contact_pairs = _finite_strain_explicit_contact_pairs(
        model,
        contact_pairs,
        boundary_models=boundary_models,
    )
    contact_options = _contact_projection_options(
        selected_contact_pairs,
        contact_projection_options,
    )
    contact_adapters = tuple(
        boundary_models.dolfinx_boundary_region_contact_trace(
            pair.slave_boundary,
            selected_state.u.value.function_space,
        )
        for pair in selected_contact_pairs
    )
    body_screening_speed = max(
        _finite_strain_reference_speed(record.item, fracture) for record in records
    )
    interface_stability = (
        {} if cohesive_force is None else cohesive_force.stability_inputs(selected_mass)
    )
    base_stability = fracture.estimate_stable_time_increment(
        characteristic_length=fracture.minimum_cell_nodal_spacing(_domain(model.mesh)),
        dilatational_speed=body_screening_speed,
        safety_factor=stability_safety,
        **interface_stability,
    )
    contact_stability = tuple(
        boundary_models.estimate_dolfinx_contact_stability(
            adapter=adapter,
            lumped_mass=selected_mass,
            normal_penalty=pair.law.penalty,
            tangential_penalty=(
                None if pair.friction is None else pair.friction.tangential_penalty
            ),
            friction_coefficient=(
                0.0 if pair.friction is None else pair.friction.coefficient
            ),
            safety_factor=stability_safety,
        )
        for pair, adapter in zip(
            selected_contact_pairs,
            contact_adapters,
            strict=True,
        )
    )
    stability = _compose_finite_strain_explicit_stability(
        base_stability,
        selected_contact_pairs,
        contact_stability,
        safety_factor=stability_safety,
        time_api=time_api,
    )
    if dt is None or str(dt).strip().lower() == "auto":
        selected_dt = stability.selected
    else:
        selected_dt = float(dt)
        if selected_dt <= 0.0:
            raise ValueError("Finite-strain Explicit requires dt > 0.")
        if selected_dt > stability.selected:
            raise ValueError(
                "The requested dt exceeds the current body/interface screening limit "
                f"({selected_dt:.6g} > {stability.selected:.6g}; "
                f"controller={stability.controller})."
            )
    internal_parts = tuple(
        fracture.finite_strain_internal_force(
            selected_state.u,
            target.test,
            properties,
            measure=measure,
            name=f"F_internal_finite_strain_{index}",
        )
        for index, (properties, measure) in enumerate(material_measures)
    )
    internal = internal_parts[0] if len(internal_parts) == 1 else internal_parts
    external = model.external_force(target) if model.loads else None
    residual = model.force_balance(internal=internal, external=external)
    if cohesive_force is not None:
        residual = fracture.FiniteStrainCohesiveResidual(residual, cohesive_force)
    for pair, adapter, options, contact_estimate in zip(
        selected_contact_pairs,
        contact_adapters,
        contact_options,
        contact_stability,
        strict=True,
    ):
        residual = boundary_models.dolfinx_explicit_contact_residual(
            residual,
            adapter=adapter,
            displacement=selected_state.u.value,
            contact_pair=pair,
            maximum_stable_time_increment=stability.selected,
            contact_stability_estimate=contact_estimate,
            projection_options=options,
            name=pair.name,
        )
    damping_residual = None
    if float(mass_damping) != 0.0:
        damping_residual = fracture.MassProportionalDampingResidual(
            residual,
            mass=selected_mass,
            velocity=selected_state.v_mid,
            coefficient=mass_damping,
            dt=selected_dt,
        )
        residual = damping_residual
    selected_prescribed = constraint_api.dirichlet_constraints(selected_constraints)
    bulk_energy = (
        fracture.FiniteStrainEnergyMonitor(
            mass=selected_mass,
            material=material_measures[0][0],
            measure=material_measures[0][1],
        )
        if len(material_measures) == 1
        else fracture.FiniteStrainRegionalEnergyMonitor(
            mass=selected_mass,
            material_measures=material_measures,
        )
    )
    base_energy = (
        bulk_energy
        if cohesive_force is None
        else fracture.FiniteStrainCohesiveEnergyMonitor(
            bulk=bulk_energy,
            cohesive=cohesive_force,
        )
    )
    if damping_residual is not None:
        base_energy = fracture.DampingEnergyMonitor(
            energy=base_energy,
            damping=damping_residual,
        )
    integrator = time_api.explicit.central_difference(
        state=selected_state,
        mass=selected_mass,
    )
    step = problems.explicit_dynamics(
        state=selected_state,
        integrator=integrator,
        residual=residual,
        stiffness=None,
        study=model.study,
        prescribed=selected_prescribed,
        constraints=selected_constraints,
        update_load=model._time_update_callback(
            update_load,
            include_constraints=False,
        ),
        dt=selected_dt,
        steps=steps,
        save_every=save_every,
        print_every=print_every,
        history_every=history_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint,
        history_monitor=fracture.DynamicEnergyLedger(
            energy=base_energy,
            state=selected_state,
            mass=selected_mass,
            residual=residual,
            natural_force=external,
            prescribed=selected_prescribed,
        ),
        stability=stability,
        name=name,
    )
    return model.add_step(step)


def _finite_strain_explicit_contact_pairs(model, contact_pairs, *, boundary_models):
    """Resolve Model-owned contact pairs without inventing Procedure assets."""

    pair_type = boundary_models.RigidContactPair
    if contact_pairs is None:
        selected = tuple(
            item for item in model.boundary_models if isinstance(item, pair_type)
        )
    elif isinstance(contact_pairs, pair_type):
        selected = (contact_pairs,)
    else:
        selected = tuple(contact_pairs)
    if any(not isinstance(item, pair_type) for item in selected):
        raise TypeError(
            "Finite-strain Explicit contact_pairs must contain RigidContactPair "
            "assets."
        )
    names = tuple(item.name for item in selected)
    if len(set(names)) != len(names):
        raise ValueError("Finite-strain Explicit contact-pair names must be unique.")
    identities = tuple(item.scientific_identity for item in selected)
    if len(set(identities)) != len(identities):
        raise ValueError(
            "Finite-strain Explicit contact_pairs contain a duplicate scientific "
            "pair."
        )
    return selected


def _contact_projection_options(contact_pairs, options):
    """Return one explicit search-option mapping per named contact pair."""

    if options is None:
        return tuple({} for _ in contact_pairs)
    if not isinstance(options, Mapping):
        raise TypeError("contact_projection_options must be a mapping by pair name.")
    unknown = set(options) - {pair.name for pair in contact_pairs}
    if unknown:
        raise ValueError(
            "contact_projection_options contains unknown pair names: "
            + ", ".join(sorted(unknown))
        )
    selected = []
    for pair in contact_pairs:
        pair_options = options.get(pair.name, {})
        if not isinstance(pair_options, Mapping):
            raise TypeError(
                f"Projection options for contact pair {pair.name!r} must be a mapping."
            )
        selected.append(dict(pair_options))
    return tuple(selected)


def _compose_finite_strain_explicit_stability(
    base,
    contact_pairs,
    contact_estimates,
    *,
    safety_factor,
    time_api,
):
    """Compose body, cohesive, and every contact bound before selecting ``dt``."""

    contributions = [
        time_api.ExplicitStabilityContribution.from_time_increment(
            "body",
            base.body_limit,
            method="characteristic_length_over_dilatational_speed",
        )
    ]
    if base.interface_limit is not None:
        contributions.append(
            time_api.ExplicitStabilityContribution.from_time_increment(
                "interface",
                base.interface_limit,
                method="two_sided_interface_oscillator",
            )
        )
    contributions.extend(
        time_api.ExplicitStabilityContribution.from_spectral_bound(
            f"contact:{pair.name}",
            estimate.spectral_radius_upper_bound,
            method=estimate.method,
        )
        for pair, estimate in zip(contact_pairs, contact_estimates, strict=True)
    )
    if not contact_pairs:
        return base
    return time_api.combine_explicit_stability(
        contributions,
        safety_factor=safety_factor,
    )


def modal(
    model,
    *,
    target,
    modes: int,
    M=None,
    K=None,
    constraints=None,
    target_frequency: float | None = None,
    tolerance: float = 1.0e-9,
    maximum_iterations: int = 1000,
    rigid_mode_tolerance: float = 1.0e-10,
    name: str = "modal_analysis",
):
    """Build a constrained linear structural modal analysis."""

    from . import problems

    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "M": M,
            "K": K,
            "modes": modes,
            "constraints": selected_constraints,
        },
    )
    step = problems.modal_analysis(
        target=target,
        mass=model.mass(target) if M is None else M,
        stiffness=model.stiffness(target) if K is None else K,
        modes=modes,
        study=model.study,
        constraints=selected_constraints,
        target_frequency=target_frequency,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        rigid_mode_tolerance=rigid_mode_tolerance,
        name=name,
    )
    return model.add_step(step)


def implicit_dynamics(
    model,
    *,
    target,
    dt: float,
    steps: int,
    method: str = "newmark",
    spectral_radius: float = 0.8,
    M=None,
    C=None,
    K=None,
    F=None,
    state=None,
    constraints=None,
    solver_options=None,
    update_load=None,
    progress=True,
    status_file=None,
    checkpoint=None,
    save_every: int | None = None,
    print_every: int | None = None,
    operator_policy: str = "auto",
    name: str = "implicit_dynamics",
):
    """Build Newmark or generalized-alpha structural dynamics."""

    from . import problems
    from . import time as time_api

    selected_constraints = model.constraints if constraints is None else constraints
    model.check(
        target=target,
        step_options={
            "M": M,
            "K": K,
            "F": F,
            "method": method,
            "dt": dt,
            "steps": steps,
            "constraints": selected_constraints,
        },
    )
    selected_state = (
        state if state is not None else state_api.second_order_state(target)
    )
    selected_method = method.lower().replace("-", "_")
    if selected_method == "newmark":
        parameters = time_api.newmark()
    elif selected_method == "generalized_alpha":
        parameters = time_api.generalized_alpha(spectral_radius=spectral_radius)
    else:
        raise ValueError(
            "Implicit dynamics method must be 'newmark' or 'generalized_alpha'."
        )
    from ._second_order import InitialBalance

    mass = model.mass(target) if M is None else M
    stiffness = model.stiffness(target) if K is None else K
    # Free vibration requires no artificial zero load form.
    force = model.external_force(target) if F is None and model.loads else F
    supports = problems._collect_bcs(constraints=selected_constraints)
    step = problems.implicit_dynamics(
        state=selected_state,
        mass=mass,
        damping=C,
        stiffness=stiffness,
        force=force,
        dt=dt,
        steps=steps,
        parameters=parameters,
        study=model.study,
        bcs=supports,
        solver_options=solver_options,
        update_load=model._time_update_callback(update_load),
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint,
        save_every=save_every,
        print_every=print_every,
        operator_policy=operator_policy,
        name=name,
    )
    step._initial_balance = InitialBalance(
        mass, stiffness, C, force, prescribed_motion=state is not None,
    )
    return model.add_step(step)


def _finite_strain_material_records(model, material) -> tuple:
    """Resolve one complete hyperelastic material partition for Explicit."""

    if material is None:
        records = tuple(model.materials)
        if not records:
            raise ValueError(
                "Finite-strain Explicit requires at least one registered material."
            )
        return records
    if len(model.materials) > 1:
        raise ValueError(
            "Selecting material=... from a multi-material model would leave the "
            "other material regions without mass and internal force. Omit material= "
            "to lower the complete registered partition."
        )
    return (model._material_record(material),)


def _finite_strain_reference_speed(properties, fracture) -> float:
    """Return a conservative undeformed screening speed for one material."""

    from .constitutive import hyperelasticity

    if hyperelasticity.is_plane_stress_hyperelastic(properties):
        reference_gradient = np.eye(2)
        membrane_modes = (
            fracture.incremental_wave_speeds(
                reference_gradient,
                direction,
                properties,
                direction_configuration="reference",
            )
            for direction in ((1.0, 0.0), (0.0, 1.0))
        )
        return max(float(mode.reference_speeds[-1]) for mode in membrane_modes)
    return float(fracture.isotropic_reference_wave_speeds(properties).pressure)


__all__ = ()
