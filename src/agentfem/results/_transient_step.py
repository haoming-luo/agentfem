# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private result assembly for transient procedures."""

from __future__ import annotations

from time import perf_counter

from .. import fields as field_api
from ._problem import _solution_result
from .execution import add_execution_trace
from .lifecycle import attach_checkpoint_contract, execution_context
from .performance import attach_performance
from ._field_metadata import field_location, _motion_units


def _declared_units(step):
    """Read physical labels from the existing model; never rescale values."""
    context = execution_context(step)
    model = None if context is None else context.model
    units = getattr(model, "unit_system", None)
    study = getattr(model, "study", None)
    primary = None
    if getattr(study, "is_heat_transfer", False):
        primary = getattr(units, "temperature", None)
    elif getattr(study, "is_solid_mechanics", False):
        primary = getattr(units, "length", None)
    return primary, getattr(units, "time", None)


def _field_unit(step, function):
    """Use field identity and provider metadata, never a user-chosen label."""
    context = execution_context(step)
    units = getattr(context.model, "unit_system", None) if context else None
    if units is None:
        return None
    quantity = getattr(function, "_agentfem_processing", {}).get("quantity")
    if quantity == "strain":
        return "1"
    if quantity in ("stress", "strain_energy_per_volume"):
        return units.stress
    if getattr(context.model.study, "is_solid_mechanics", False):
        motion = _motion_units(units.length, units.time)
        for variable, unit in motion.items():
            state_field = getattr(getattr(step, "state", None), variable.lower(), None)
            if getattr(state_field, "value", state_field) is function:
                return unit
    return None


def _output_unit(result, step, function):
    name = getattr(function, "name", type(function).__name__)
    registered = result.fields.get(name)
    declared = registered.unit if registered is not None else None
    supplied = _field_unit(step, function)
    if declared is not None and supplied is not None and declared != supplied:
        raise ValueError(f"Field {name!r}: registered unit {declared!r} conflicts "
                         f"with model/provider unit {supplied!r}.")
    return declared if declared is not None else supplied


def _time_unit(step):
    requests = getattr(step, "history_requests", ())
    declared = {request.time_unit for request in requests if getattr(request, "time_unit", None)}
    if len(declared) > 1:
        raise ValueError("Transient history requests declare inconsistent time units.")
    return next(iter(declared), _declared_units(step)[1] or "s")


def from_transient_step(
    step,
    solution,
    *,
    output_fields,
    live_field_sets=(),
    metadata=None,
):
    """Build a result after a transient procedure has advanced its state."""

    result_started = perf_counter()
    for group in live_field_sets:
        group.update()
    summary = step.summary()
    if "performance" in summary:
        # Step.summary() is an inexpensive rank-local diagnostic. Published
        # results own the collective timing record attached below; do not embed
        # a second, rank-dependent copy in otherwise canonical metadata.
        summary["performance"] = {
            "source": "SimulationResult.performance",
            "timing_aggregation": "min_mean_max_across_ranks",
        }
    result = _solution_result(
        getattr(step, "problem", None),
        solution,
        name=step.name,
        unit=_declared_units(step)[0],
        metadata={"step": summary},
    )
    if metadata:
        result.metadata.update(dict(metadata))
    context = execution_context(step)
    if context is not None:
        result.metadata.setdefault("execution_context", context.summary())
    attach_checkpoint_contract(step, result)
    add_execution_trace(result, step.execution_events, time_unit=_time_unit(step),
                        accepted_times=step.accepted_times)
    _attach_transient_output(result, step, tuple(output_fields))
    ledger_stages = dict(step.performance.summary()["stages"])
    result_seconds = perf_counter() - result_started
    ledger_stages["result_assembly"] = result_seconds
    ledger_stages["total"] = (
        float(step.performance.summary()["run_wall_seconds"]) + result_seconds
    )
    return attach_performance(
        result,
        stages=ledger_stages,
        solution=solution,
        source=step,
        scope="transient_run_and_result_call",
    )


def _attach_transient_output(result, step, output_fields) -> None:
    result.metadata["accepted_times"] = tuple(
        float(item) for item in step.accepted_times
    )
    output_start = step.last_output_start_time
    result.metadata["transient"] = {
        "completed_steps": int(step.completed_steps),
        "total_steps": int(step.steps),
        **({"stopped_by_event": True} if getattr(step, "stopped_by_event", False) else {}),
        "output_start_time": output_start,
        "output_scope": (
            None
            if step.last_output is None
            else "complete"
            if output_start == 0.0
            else "continuation_segment"
        ),
    }
    if step.history_requests:
        result.metadata["transient"]["history_requests"] = [
            request.summary() for request in step.history_requests
        ]
    sampling = {request.name: dict(request._sampling) for request in step.history_requests
                if getattr(request, "_sampling", None)}
    if sampling:
        result.metadata["transient"]["sampling_evidence"] = sampling
    _attach_histories(result, step)
    for checkpoint in step.checkpoints:
        result.add_checkpoint(checkpoint)
    if step.last_output is not None:
        _attach_field_output(result, step, output_fields)
    else:
        for function in output_fields:
            processing = getattr(function, "_agentfem_processing", None)
            if processing is not None:
                result.add_field(
                    function.name,
                    function,
                    unit=_output_unit(result, step, function),
                    location=field_location(function),
                    processing=processing,
                    description="Derived field evaluated from the final accepted state; see processing metadata.",
                )


def _attach_histories(result, step) -> None:
    if not step.history_records:
        return
    if (getattr(step, "numerical_inertia", None) is not None
            and "added_inertia_kinetic_energy" in step.history_records[0]):
        from ._inertia import scaled_energy_history
        result.metadata["transient"]["inertia_history"] = {
            **scaled_energy_history(step.history_records), "time_unit": _time_unit(step),
        }
    coordinates = [item["time"] for item in step.history_records]
    names = tuple(name for name in step.history_records[0] if name != "time")
    requests = {
        request.name: request for request in getattr(step, "history_requests", ())
    }
    context = execution_context(step)
    units = getattr(context.model, "unit_system", None) if context else None
    labels = getattr(getattr(step, "history_monitor", None), "_history_units", None)
    history_units = labels(units) if units is not None and labels is not None else {}
    history_units.update({key: getattr(req, "unit", None) for key, req in requests.items()})
    result.add_histories(
        coordinates,
        {name: [item[name] for item in step.history_records] for name in names},
        abscissa_name="time",
        abscissa_unit=_time_unit(step),
        units=history_units,
        descriptions={
            name: (
                getattr(requests.get(name), "description", "")
                or _HISTORY_DESCRIPTIONS.get(name, "")
            )
            for name in names
        },
    )


def _attach_field_output(result, step, output_fields) -> None:
    path = step.last_output
    output_start = step.last_output_start_time
    backend = getattr(step, "last_output_backend", None)
    primary = None if not output_fields else field_api.unwrap(output_fields[0])
    if output_fields and backend == "agentfem_unified_xdmf":
        from .output import _frame_fields
        primary, _, _ = _frame_fields(output_fields)
    primary_shape = () if primary is None else tuple(getattr(primary, "ufl_shape", ()))
    vector_primary = len(primary_shape) == 1
    can_warp = field_api._warp_vector(primary)
    domain = None if primary is None else primary.function_space.mesh
    storage_name = (
        None
        if not can_warp
        else (
            "U"
            if backend in {"agentfem_unified_xdmf", "agentfem_composite_xdmf"}
            else str(getattr(primary, "name", "Displacement"))
        )
    )
    semantic_name = "Displacement" if can_warp else None
    is_paraview = path.suffix.lower() == ".pvd"
    result.metadata["field_output"] = {
        "status": "completed",
        "frame_count": None if getattr(step, "last_output_frame_times", None) is None else len(step.last_output_frame_times),
        "frame_times": getattr(step, "last_output_frame_times", None),
        "backend": backend,
        "layout": getattr(step, "last_output_layout", None),
        "geometry": "reference",
        "scientific_artifact": None if is_paraview else str(path),
        "scientific_xdmf_layout": (
            "not_emitted" if is_paraview else "single_uniform_grid"
        ),
        "recommended_visualization_artifact": str(path),
        "visualization_geometry_datasets_per_time": 1,
        "visualization_requires_extract_block": False,
        "warp_field": storage_name,
        "warp_field_semantic": semantic_name,
        "physical_components": (int(primary_shape[0]) if vector_primary else None),
        "stored_components": (
            None
            if not vector_primary or domain is None
            else int(domain.geometry.x.shape[1])
        ),
        "geometry_dimension": (
            None if domain is None else int(domain.geometry.x.shape[1])
        ),
        "physical_model_dimension": (
            None if domain is None else int(domain.geometry.dim)
        ),
        "warp_compatible": bool(can_warp),
        "field_aliases": (
            {}
            if storage_name is None or semantic_name is None
            else {semantic_name: storage_name}
        ),
    }
    if is_paraview:
        result.add_artifact("fields_paraview", path)
    else:
        result.add_artifact("fields_xdmf", path)
        heavy_data = path.with_suffix(".h5")
        if heavy_data.is_file():
            result.add_artifact("fields_hdf5", heavy_data)
    for item in output_fields:
        function = getattr(item, "value", item)
        name = getattr(function, "name", type(function).__name__)
        result.add_field(
            name,
            function,
            unit=_output_unit(result, step, function),
            location=field_location(function),
            processing=dict(getattr(function, "_agentfem_processing", {})),
            artifact=path,
            description=(
                "Transient field in the shared single-geometry series; "
                f"this output segment starts at time {output_start:g}."
            ),
        )


_HISTORY_DESCRIPTIONS = {
    "physical_mass_kinetic_energy": "Physical mass evaluated at the computed velocity, not an unscaled solve.",
    "added_inertia_kinetic_energy": "Kinetic energy of the added numerical mass at the same velocity.",
    "kinetic_energy": "Discrete kinetic energy, one half v-transpose M v.",
    "strain_energy": "Recoverable linear strain energy, one half u-transpose K u.",
    "total_mechanical_energy": "Sum of discrete kinetic and recoverable strain energy.",
    "hourglass_energy": "Artificial recoverable energy from the declared hourglass stabilization; not material dissipation.",
    "total_discrete_energy": "Physical mechanical energy plus separately reported artificial stabilization energy.",
    "bulk_strain_energy": "Finite-strain constitutive energy integrated in the reference body.",
    "cohesive_stored_energy": "Recoverable energy currently stored by the cohesive interface.",
    "cohesive_fracture_dissipation": "Irreversible cohesive dissipation relative to the initial interface state.",
    "numerical_damping_dissipation": "Accepted nonnegative work dissipated by the declared viscous damping model.",
    "natural_load_work": "Accepted-path trapezoidal work of weak natural loads.",
    "prescribed_motion_work": "Accepted-path trapezoidal work of strong prescribed-motion reactions.",
    "contact_motion_work": "Accepted-path force--translation and moment--rotation work of prescribed rigid contact motion.",
    "contact_potential_energy": "Recoverable normal and tangential penalty-contact potential at the accepted state.",
    "contact_friction_dissipation": "Accepted cumulative irreversible Coulomb sliding dissipation.",
    "contact_separation_release": "Accepted cumulative tangential penalty energy released when contact opens.",
    "external_work": "Work of natural loads, prescribed motion and moving contact tools.",
    "energy_balance_error": "Initial energy plus external work and any numerical inertia input minus accounted energy.",
    "material_internal_work": "Accumulated material work, not necessarily recoverable energy.",
    "numerical_inertia_energy_input": "Kinetic energy introduced by changing numerical mass, not tool work.",
    "artificial_bulk_viscosity_work": "Work of the numerical bulk viscosity, not material damage.",
    "relative_energy_balance_error": "Absolute energy-balance error normalized by the largest energy scale.",
    "thermal_content": (
        "Discrete thermal content, one-transpose C T, relative to the model's "
        "temperature zero."
    ),
    "applied_heat_rate": "Applied volumetric, flux, and Robin-source heat rate, one-transpose Q.",
    "outward_heat_rate": "Net discrete conduction/Robin rate, one-transpose K T.",
    "heat_balance_residual": (
        "Implicit-Euler energy residual: delta thermal content plus dt times "
        "outward rate minus applied rate. Strong-temperature reactions appear "
        "in this residual until reported separately."
    ),
}


__all__ = ()
