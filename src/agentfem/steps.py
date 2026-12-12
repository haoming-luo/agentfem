# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Analysis-step controls expressed in finite-element language.

Incrementation belongs to an analysis step, not to a Newton or linear solver.
The controls in this module therefore describe how a normalized step interval
``0 <= load_factor <= 1`` is traversed.  Solver tolerances remain in
``agentfem.solvers`` and field-output frequency remains in
``agentfem.results``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from sys import float_info


@dataclass(frozen=True)
class NormalAugmentationOptions:
    """Experimental normal-contact outer iteration, distinct from Newton.

    Tolerances use the model's explicit units: length for penetration and
    pressure-times-length for complementarity. They are not force tolerances.
    Current admission is one fixed or translating frictionless plane on serial P1 tetrahedra
    with ordinary strong boundaries or disjoint reduced normal MPC rows;
    this is not general mortar/MPC contact.
    """

    penetration_tolerance: float
    complementarity_tolerance: float
    length_unit: str
    pressure_unit: str
    maximum_augmentations: int = 30
    acceleration: str = "none"

    def __post_init__(self):
        for name in ("penetration_tolerance", "complementarity_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
            object.__setattr__(self, name, float(value))
        if type(self.maximum_augmentations) is not int or self.maximum_augmentations < 1:
            raise ValueError("maximum_augmentations must be a positive integer.")
        for name in ("length_unit", "pressure_unit"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be an explicit nonempty unit.")
        if not isinstance(self.acceleration, str) or self.acceleration not in ("none", "aitken"):
            raise ValueError("normal augmentation acceleration must be 'none' or 'aitken'.")

    def summary(self):
        values = dict(vars(self))
        # Preserve the default numerical-policy identity of older checkpoints.
        if self.acceleration == "none":
            values.pop("acceleration")
        else:
            values["relaxation_bounds"] = [0.1, 10.0]
        return {"kind": "normal_augmentation", "maturity": "experimental", **values}


def normal_augmentation(
    *, penetration_tolerance: float, complementarity_tolerance: float,
    length_unit: str, pressure_unit: str, maximum_augmentations: int = 30,
    acceleration: str = "none",
) -> NormalAugmentationOptions:
    """Declare bounded plane AL controls; penalty and acceptance are unchanged.

    Optional ``acceleration="aitken"`` uses area-weighted, projected dynamic
    relaxation bounded to [0.1, 10], resetting at active-set changes and every
    increment/attempt. It changes only outer updates, not the inner Newton
    method, loading, accepted-state tolerances or physical work accounting.
    """

    return NormalAugmentationOptions(
        penetration_tolerance, complementarity_tolerance,
        length_unit, pressure_unit, maximum_augmentations, acceleration,
    )


def _finite_increment_control(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not a boolean or string.")
    try:
        selected = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real number.") from None
    if not isfinite(selected):
        raise ValueError(f"{name} must be a finite real number.")
    # Preserve Python integer-vs-float spelling in existing automatic-policy
    # summaries/checkpoint identities; normalize non-Python scalar wrappers.
    return value if type(value) in (int, float) else selected


def _integer_increment_control(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, not a boolean or a truncated real number.")
    return int(value)


@dataclass(frozen=True)
class AutomaticIncrementation:
    """Adaptive load/time incrementation for one analysis step.

    ``max_increments`` is an upper bound on accepted increments, not a requested
    number of increments.  Failed attempts are governed separately by
    ``max_cutbacks``.
    """

    initial: float = 0.1
    minimum: float = 1.0e-5
    maximum: float = 0.25
    max_increments: int = 100
    max_cutbacks: int = 5
    cutback_factor: float = 0.25
    growth_factor: float = 1.5
    fast_iterations: int = 4
    slow_iterations: int = 10
    maximum_inelastic_increment: float | None = None
    inelastic_prediction_safety: float | None = None

    def __post_init__(self) -> None:
        # Validate the policy once, before it owns a numerical path. In
        # particular, NaN counters must not disable stopping conditions and
        # fractional counts must not silently change a user's requested path.
        for name in ("initial", "minimum", "maximum", "cutback_factor", "growth_factor"):
            object.__setattr__(self, name, _finite_increment_control(getattr(self, name), name))
        for name in ("max_increments", "max_cutbacks", "fast_iterations", "slow_iterations"):
            object.__setattr__(self, name, _integer_increment_control(getattr(self, name), name))
        if self.maximum_inelastic_increment is not None:
            object.__setattr__(self, "maximum_inelastic_increment", _finite_increment_control(
                self.maximum_inelastic_increment, "maximum_inelastic_increment"))
        sizes = (self.initial, self.minimum, self.maximum)
        if any(not isfinite(value) or value <= 0.0 for value in sizes):
            raise ValueError("Automatic increment sizes must be finite and positive.")
        if self.minimum > self.initial or self.initial > self.maximum:
            raise ValueError(
                "Automatic increments require minimum <= initial <= maximum."
            )
        if self.maximum > 1.0:
            raise ValueError(
                "Automatic maximum cannot exceed the normalized step interval 1.0."
            )
        if self.max_increments <= 0:
            raise ValueError("max_increments must be positive.")
        if self.max_cutbacks < 0:
            raise ValueError("max_cutbacks cannot be negative.")
        if not 0.0 < self.cutback_factor < 1.0:
            raise ValueError("cutback_factor must lie between zero and one.")
        if self.growth_factor <= 1.0:
            raise ValueError("growth_factor must be greater than one.")
        if self.fast_iterations <= 0:
            raise ValueError("fast_iterations must be positive.")
        if self.slow_iterations <= self.fast_iterations:
            raise ValueError("slow_iterations must exceed fast_iterations.")
        if self.maximum_inelastic_increment is not None and (
            not isfinite(self.maximum_inelastic_increment)
            or self.maximum_inelastic_increment <= 0.0
        ):
            raise ValueError(
                "maximum_inelastic_increment must be finite and positive."
            )
        if self.inelastic_prediction_safety is not None:
            safety = _finite_increment_control(
                self.inelastic_prediction_safety, "inelastic_prediction_safety")
            if not 0.0 < safety < 1.0:
                raise ValueError("inelastic_prediction_safety must lie strictly between zero and one.")
            if self.maximum_inelastic_increment is None:
                raise ValueError("inelastic_prediction_safety requires maximum_inelastic_increment.")
            object.__setattr__(self, "inelastic_prediction_safety", safety)

    @property
    def automatic(self) -> bool:
        return True

    def after_convergence(
        self, size: float, iterations: int, *, inelastic_increment: float | None = None,
    ) -> float:
        """Propose the next size using Newton work and optional accepted evidence.

        The lagged material prediction only caps the ordinary proposal. It is
        not an error estimator and never relaxes the current-attempt acceptance
        bound. A zero accepted measure leaves the Newton proposal unchanged.
        """

        selected = float(size)
        if iterations <= self.fast_iterations:
            selected *= self.growth_factor
        elif iterations >= self.slow_iterations:
            selected *= 0.5
        selected = min(self.maximum, max(self.minimum, selected))
        if self.inelastic_prediction_safety is not None:
            measured = _finite_increment_control(inelastic_increment, "accepted inelastic_increment")
            limit = self.maximum_inelastic_increment
            if measured < 0.0 or measured > limit:
                raise ValueError("Accepted inelastic_increment must lie between zero and its declared limit.")
            if measured > 0.0:
                # This branch can only lower the ordinary proposal. Avoid a
                # division by a subnormal measured value when no cap is needed.
                fraction = measured / limit
                if fraction > float(size) * self.inelastic_prediction_safety / selected:
                    selected = max(self.minimum, float(size) * self.inelastic_prediction_safety / fraction)
        return selected

    def after_failure(self, size: float) -> float:
        """Return a cut-back size after a failed attempt."""

        return float(size) * self.cutback_factor

    def summary(self) -> dict[str, object]:
        summary = {
            "kind": "automatic_incrementation",
            "initial": self.initial,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "max_increments": self.max_increments,
            "max_cutbacks": self.max_cutbacks,
            "cutback_factor": self.cutback_factor,
            "growth_factor": self.growth_factor,
            "fast_iterations": self.fast_iterations,
            "slow_iterations": self.slow_iterations,
            "maximum_inelastic_increment": self.maximum_inelastic_increment,
        }
        if self.inelastic_prediction_safety is not None:
            summary["inelastic_prediction"] = {
                "algorithm": "accepted_increment_proportional_cap_v1",
                "safety": self.inelastic_prediction_safety,
            }
        return summary


@dataclass(frozen=True)
class FixedIncrementation:
    """A prescribed monotone load-factor path for one analysis step."""

    load_factors: tuple[float, ...]

    def __post_init__(self) -> None:
        factors = tuple(float(_finite_increment_control(value, "Fixed load factors"))
                        for value in self.load_factors)
        if not factors or any(not isfinite(value) or value <= 0.0 for value in factors):
            raise ValueError("Fixed load factors must be finite and positive.")
        if any(right <= left for left, right in zip(factors, factors[1:])):
            raise ValueError("Fixed load factors must be strictly increasing.")
        if abs(factors[-1] - 1.0) > 1.0e-12:
            raise ValueError("A fixed load path must end at load factor 1.0.")
        object.__setattr__(self, "load_factors", factors)

    @property
    def automatic(self) -> bool:
        return False

    @property
    def increments(self) -> int:
        return len(self.load_factors)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "fixed_incrementation",
            "increments": self.increments,
            "load_factors": self.load_factors,
        }


def automatic(
    *,
    initial: float = 0.1,
    minimum: float = 1.0e-5,
    maximum: float = 0.25,
    max_increments: int = 100,
    max_cutbacks: int = 5,
    cutback_factor: float = 0.25,
    growth_factor: float = 1.5,
    fast_iterations: int = 4,
    slow_iterations: int = 10,
    maximum_inelastic_increment: float | None = None,
    inelastic_prediction_safety: float | None = None,
) -> AutomaticIncrementation:
    """Create inspectable Abaqus-style automatic incrementation."""

    return AutomaticIncrementation(
        initial=initial,
        minimum=minimum,
        maximum=maximum,
        max_increments=max_increments,
        max_cutbacks=max_cutbacks,
        cutback_factor=cutback_factor,
        growth_factor=growth_factor,
        fast_iterations=fast_iterations,
        slow_iterations=slow_iterations,
        maximum_inelastic_increment=maximum_inelastic_increment,
        inelastic_prediction_safety=inelastic_prediction_safety,
    )


def fixed(increments: int) -> FixedIncrementation:
    """Divide the normalized step interval into exactly ``increments`` parts."""

    selected = _integer_increment_control(increments, "Fixed increments")
    if selected <= 0:
        raise ValueError("Fixed increments must be positive.")
    return FixedIncrementation(
        tuple(index / selected for index in range(1, selected + 1))
    )


def at(*load_factors: float) -> FixedIncrementation:
    """Create a prescribed, nonuniform load-factor path."""

    return FixedIncrementation(tuple(load_factors))


def normalize(
    value=None,
    *,
    increments: int | None = None,
    load_factors=None,
    inelastic_feedback: bool = False,
):
    """Normalize public and compatibility incrementation inputs."""

    supplied = sum(
        item is not None for item in (value, increments, load_factors)
    )
    if supplied > 1:
        raise ValueError(
            "Specify only one of incrementation, increments, or load_factors."
        )
    if value is None and increments is None and load_factors is None:
        return automatic()
    if increments is not None:
        return fixed(increments)
    if load_factors is not None:
        return at(*tuple(load_factors))
    if not isinstance(value, (AutomaticIncrementation, FixedIncrementation)):
        raise TypeError(
            "incrementation must be steps.automatic(...) or steps.fixed(...)."
        )
    if getattr(value, "inelastic_prediction_safety", None) is not None and not inelastic_feedback:
        raise NotImplementedError(
            "AFM-INCREMENT-FEEDBACK: this Procedure does not supply supported "
            "accepted inelastic-increment evidence; disable inelastic_prediction_safety."
        )
    return value


def _after_convergence(control, size, iterations, *, inelastic_increment=None):
    """Preserve existing two-argument policies when prediction is disabled."""

    if control.inelastic_prediction_safety is None:
        return control.after_convergence(size, iterations)
    return control.after_convergence(size, iterations, inelastic_increment=inelastic_increment)


@dataclass(frozen=True)
class MonotonicTargetAdvance:
    """Accepted internal path used to reach one requested physical target.

    ``accepted_values`` intentionally remains an in-memory procedure payload;
    the compact :meth:`summary` records only coordinates and control evidence.
    The caller continues to own constitutive commit/rollback and the scientific
    meaning of each accepted value.
    """

    requested_index: int
    start_coordinate: float
    target_coordinate: float
    accepted_coordinates: tuple[float, ...]
    accepted_values: tuple[object, ...]
    failed_attempts: int

    @property
    def final(self):
        return self.accepted_values[-1]

    @property
    def accepted_subincrements(self) -> int:
        return len(self.accepted_coordinates)

    @property
    def subdivisions(self) -> int:
        return max(self.accepted_subincrements - 1, 0)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "monotonic_target_advance",
            "requested_index": self.requested_index,
            "start_coordinate": self.start_coordinate,
            "target_coordinate": self.target_coordinate,
            "accepted_coordinates": self.accepted_coordinates,
            "accepted_subincrements": self.accepted_subincrements,
            "subdivisions": self.subdivisions,
            "failed_attempts": self.failed_attempts,
        }


def advance_monotonic_targets(
    targets: Iterable[float],
    *,
    try_accept: Callable[[float], object | None],
    initial_coordinate: float = 0.0,
    minimum_increment: float,
    maximum_cutbacks: int,
    coordinate_name: str = "load",
    failure_message: Callable[[], str] | None = None,
) -> tuple[MonotonicTargetAdvance, ...]:
    """Reach requested monotonic targets with transactional bisection.

    ``try_accept(target)`` must commit all state when it returns a value and
    restore the previously accepted state when it returns ``None``.  Failed
    intervals are bisected, but only the caller's requested coordinates appear
    as outer records.  This keeps nonlinear path control reusable without
    moving constitutive-state ownership into the step controller.
    """

    selected = tuple(float(value) for value in targets)
    initial = float(initial_coordinate)
    minimum = float(minimum_increment)
    cutback_limit = int(maximum_cutbacks)
    name = str(coordinate_name).strip() or "load"
    if not selected or not isfinite(initial) or any(
        not isfinite(value) for value in selected
    ):
        raise ValueError("Monotonic targets and initial coordinate must be finite.")
    tolerance = 64.0 * float_info.epsilon * max(
        1.0, abs(initial), *(abs(value) for value in selected)
    )
    if selected[0] < initial - tolerance or any(
        right <= left for left, right in zip(selected, selected[1:])
    ):
        raise ValueError(
            "Monotonic targets must not precede the initial coordinate and "
            "must then increase strictly."
        )
    if not isfinite(minimum) or minimum <= 0.0:
        raise ValueError("minimum_increment must be finite and positive.")
    if cutback_limit < 0:
        raise ValueError("maximum_cutbacks must be nonnegative.")
    if not callable(try_accept):
        raise TypeError("try_accept must be callable.")

    current = initial
    records = []
    for index, requested in enumerate(selected):
        start = current
        accepted_coordinates = []
        accepted_values = []
        failed_attempts = 0

        def advance(
            target: float,
            depth: int,
            _accepted_coordinates=accepted_coordinates,
            _accepted_values=accepted_values,
        ) -> None:
            nonlocal current, failed_attempts
            value = try_accept(float(target))
            if value is not None:
                current = float(target)
                _accepted_coordinates.append(current)
                _accepted_values.append(value)
                return
            failed_attempts += 1
            interval = float(target) - current
            if (
                interval <= tolerance
                or depth >= cutback_limit
                or 0.5 * interval < minimum
            ):
                detail = ""
                if failure_message is not None:
                    message = str(failure_message()).strip()
                    detail = f"; {message}" if message else ""
                raise RuntimeError(
                    f"Monotonic path could not reach {name} {float(target):.12g}; "
                    f"last accepted {name} {current:.12g}; cutback depth {depth}"
                    f"{detail}."
                )
            midpoint = current + 0.5 * interval
            advance(midpoint, depth + 1)
            advance(float(target), depth + 1)

        advance(requested, 0)
        records.append(
            MonotonicTargetAdvance(
                requested_index=index,
                start_coordinate=start,
                target_coordinate=requested,
                accepted_coordinates=tuple(accepted_coordinates),
                accepted_values=tuple(accepted_values),
                failed_attempts=failed_attempts,
            )
        )
    return tuple(records)


@dataclass
class EngineeringStep:
    """Named inherited activation state, separate from solver controls."""

    name: str
    previous: "EngineeringStep | None" = None
    inherit_model_loads: bool = False
    inherit_model_constraints: bool = True
    load_changes: dict[str, object | None] = field(default_factory=dict)
    constraint_changes: dict[str, object | None] = field(default_factory=dict)
    predefined_fields: dict[str, tuple[object, object]] = field(default_factory=dict)
    predefined_options: dict[str, dict] = field(default_factory=dict)
    transfer_evidence: tuple[dict, ...] = field(default=(), init=False)
    # Keep the previous all-boundaries-active behavior unless a stage explicitly
    # changes it. Append these fields to preserve the positional constructor.
    inherit_model_boundaries: bool = True
    boundary_changes: dict[str, object | None] = field(default_factory=dict)

    def activate_boundary(self, boundary, *, name=None):
        """Apply a weak boundary model (for example a tool or heat exchange)."""
        self.boundary_changes[_asset_name(boundary, name)] = boundary
        return boundary

    def deactivate_boundary(self, boundary_or_name) -> None:
        self.boundary_changes[_asset_name(boundary_or_name)] = None

    def activate_load(self, load, *, name=None):
        self.load_changes[_asset_name(load, name)] = load
        return load

    def deactivate_load(self, load_or_name) -> None:
        self.load_changes[_asset_name(load_or_name)] = None

    def activate_constraint(self, constraint, *, name=None):
        self.constraint_changes[_asset_name(constraint, name)] = constraint
        return constraint

    def deactivate_constraint(self, constraint_or_name) -> None:
        self.constraint_changes[_asset_name(constraint_or_name)] = None

    def predefine(self, target, value, *, name=None, method="copy",
                  source_time=None, target_time=None) -> None:
        """Declare a snapshot assignment; interpolation is never implicit.

        Optional physical times must both be supplied and equal. No temporal
        interpolation or unit conversion is inferred from a field name.
        """
        if method not in {"copy", "interpolate"}:
            raise ValueError("AFM-TRANSFER-003: method must be copy or interpolate.")
        if (source_time is None) != (target_time is None):
            raise ValueError("AFM-TRANSFER-004: declare both source_time and target_time.")
        if source_time is not None:
            source_time, target_time = float(source_time), float(target_time)
            if not isfinite(source_time) or not isfinite(target_time) or source_time != target_time:
                raise ValueError("AFM-TRANSFER-004: source and target physical times must match.")
        key = _asset_name(target, name)
        self.predefined_fields[key] = (target, value)
        self.predefined_options[key] = {
            "method": method, "source_time": source_time, "target_time": target_time,
        }

    @contextmanager
    def field_transaction(self, **protected_fields):
        """Protect nodal fields and accepted transfer evidence together.

        Declarations remain editable for an explicit retry. This does not
        restore constitutive history, solver caches, or output files.
        """
        from . import state
        targets = {f"predefined:{name}": pair[0]
                   for name, pair in self._resolved_predefined().items()}
        targets.update({f"protected:{name}": value for name, value in protected_fields.items()})
        evidence = deepcopy(self.transfer_evidence)
        try:
            with state.field_transaction(**targets):
                yield
        except BaseException:
            self.transfer_evidence = evidence
            raise

    def resolve_loads(self, base):
        return self._resolve(base, "load_changes")

    def resolve_constraints(self, base):
        return self._resolve(base, "constraint_changes")

    def resolve_boundaries(self, base):
        return self._resolve(base, "boundary_changes")

    def apply_predefined_fields(self) -> None:
        from . import fields
        from dolfinx import fem
        import numpy as np

        values = self._resolved_predefined()
        if not values:
            return
        options = self._resolved_predefined_options()
        records, staged = [], []
        with self.field_transaction():
            first = fields.unwrap(next(iter(values.values()))[0])
            declaration = tuple((name, options.get(name, {"method": "copy"}))
                                for name in sorted(values))
            if any(item != declaration for item in first.function_space.mesh.comm.allgather(declaration)):
                raise ValueError("AFM-TRANSFER-009: assignment declarations differ across ranks.")
            for name in sorted(values):
                target, value = values[name]
                function, source = fields.unwrap(target), fields.unwrap(value)
                domain = function.function_space.mesh
                selected = options.get(name, {"method": "copy"})
                failure = None
                try:
                    candidate = fem.Function(function.function_space)
                    if hasattr(source, "function_space"):
                        if source.function_space.mesh is not domain:
                            raise ValueError("AFM-TRANSFER-005: different meshes require an explicit transfer provider.")
                        if tuple(source.ufl_shape) != tuple(function.ufl_shape):
                            raise ValueError("AFM-TRANSFER-006: source and target component shapes differ.")
                        if not np.all(np.isfinite(source.x.array)):
                            raise ValueError("AFM-TRANSFER-007: source contains non-finite values.")
                        if selected["method"] == "copy":
                            fields.require_same_space(function, source)
                            candidate.x.array[:] = source.x.array
                        else:
                            candidate.interpolate(source)
                        kind = "function"
                    elif callable(value):
                        candidate.interpolate(value)
                        kind = "callable"
                    else:
                        candidate.x.array[:] = value
                        kind = "coefficient_assignment"
                    if not np.all(np.isfinite(candidate.x.array)):
                        raise ValueError("AFM-TRANSFER-007: assignment produced non-finite values.")
                except Exception as exc:
                    failure = exc
                errors = domain.comm.allgather(None if failure is None else str(failure))
                if any(error is not None for error in errors):
                    raise ValueError(f"AFM-TRANSFER-008: predefined field {name!r}: {errors}") from failure
                staged.append((function, candidate))
                records.append({"name": name, "source_kind": kind, **selected,
                                "source_field": getattr(source, "name", None) if kind == "function" else None,
                                "method": "interpolate" if kind == "callable" else selected["method"],
                                "target_element": str(function.ufl_element()),
                                "source_element": str(source.ufl_element()) if kind == "function" else None,
                                "mesh_relation": "same_runtime_mesh" if kind == "function" else "target_mesh",
                                "time_status": "declared_equal" if selected.get("source_time") is not None else "unspecified",
                                "scope": "snapshot_not_live_binding"})
            for function, candidate in staged:
                function.x.array[:] = candidate.x.array
                function.x.scatter_forward()
        self.transfer_evidence = tuple(records)

    def summary(self):
        return {
            "name": self.name, "kind": "engineering_step",
            "previous": None if self.previous is None else self.previous.name,
            "inherit_model_loads": self.inherit_model_loads,
            "inherit_model_constraints": self.inherit_model_constraints,
            "load_changes": tuple(self.load_changes),
            "constraint_changes": tuple(self.constraint_changes),
            "inherit_model_boundaries": self.inherit_model_boundaries,
            "boundary_changes": tuple(self.boundary_changes),
            "predefined_fields": tuple(self.predefined_fields),
            "field_transfers": self.transfer_evidence,
        }

    def _resolve(self, base, attribute):
        return tuple(item for _,item in self._resolved_entries(base, attribute))

    def _resolved_entries(self, base, attribute):
        if self.previous is not None:
            entries = self.previous._resolved_entries(base, attribute)
        else:
            inherit = {"load_changes":self.inherit_model_loads, "constraint_changes":self.inherit_model_constraints,
                       "boundary_changes":self.inherit_model_boundaries}[attribute]
            entries = [(item if isinstance(item, str) else getattr(item, "name", None), item)
                       for item in base] if inherit else []
        # Default asset names can repeat, e.g. traction on two different
        # edges. Inheriting a stage must not silently remove either load.
        for name, item in getattr(self, attribute).items():
            matches = [i for i,(key,_) in enumerate(entries) if key == name]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous inherited asset {name!r}; name the assets separately before changing one.")
            if matches:
                if item is None:
                    entries.pop(matches[0])
                else:
                    entries[matches[0]] = (name,item)
            elif item is not None:
                entries.append((name,item))
        return entries

    def _resolved_predefined(self):
        values = {} if self.previous is None else self.previous._resolved_predefined()
        values.update(self.predefined_fields)
        return values

    def _resolved_predefined_options(self):
        values = {} if self.previous is None else self.previous._resolved_predefined_options()
        values.update(self.predefined_options)
        return values


def engineering_step(
    name: str,
    *,
    previous: EngineeringStep | None = None,
    inherit_model_loads: bool = False,
    inherit_model_constraints: bool = True,
    inherit_model_boundaries: bool = True,
):
    return EngineeringStep(
        str(name),
        previous=previous,
        inherit_model_loads=bool(inherit_model_loads),
        inherit_model_constraints=bool(inherit_model_constraints),
        inherit_model_boundaries=bool(inherit_model_boundaries),
    )


def _asset_name(asset_or_name, explicit=None) -> str:
    name = explicit or (asset_or_name if isinstance(asset_or_name, str) else getattr(asset_or_name, "name", None))
    if not name:
        raise ValueError("Step-managed assets require a stable name.")
    return str(name)


__all__ = [
    "NormalAugmentationOptions",
    "normal_augmentation",
    "AutomaticIncrementation",
    "FixedIncrementation",
    "MonotonicTargetAdvance",
    "EngineeringStep",
    "advance_monotonic_targets",
    "at",
    "automatic",
    "fixed",
    "engineering_step",
    "normalize",
]
