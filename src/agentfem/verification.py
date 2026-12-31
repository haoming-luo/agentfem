# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Scientific verification claims and convergence evidence.

Numerical execution and scientific trust are deliberately separate.  A
successful solve establishes that a quantity was computed; a verification
claim records why that quantity may be accepted, rejected, or remains
inconclusive for a declared use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log
from typing import Iterable, Literal, Mapping

import numpy as np

from ._observations import _require_unmasked


ClaimStatus = Literal["passed", "failed", "inconclusive"]
ClaimKind = Literal["runtime", "verification", "validation"]
QualityPreset = Literal["exploratory", "engineering", "release"]
TrustLevel = Literal[
    "not_computed",
    "computed",
    "converged",
    "verified",
    "validated",
]

_TRUST_ORDER = {
    "not_computed": 0,
    "computed": 1,
    "converged": 2,
    "verified": 3,
    "validated": 4,
}


def trust_rank(level: str) -> int:
    """Return the ordered rank of one public trust level."""

    try:
        return _TRUST_ORDER[str(level)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown trust level {level!r}; expected {tuple(_TRUST_ORDER)}."
        ) from exc


def history_errors(actual, reference, *, reference_source: str, max_interval: float):
    """Compare explicitly aligned HistoryResults without resampling or fitting.

    Metrics are component-wise; no tensor invariant or automatic unit conversion
    is inferred. Weighted metrics integrate the piecewise-linear error over the
    declared abscissa, not over sample indices. ``max_interval`` rejects gaps
    larger than the caller's admitted sampling interval. Process each separated
    experimental segment independently. This is descriptive evidence, not an
    automatic validation claim or uncertainty interval.
    """
    from hashlib import sha256
    from numbers import Real
    from .results.core import HistoryResult

    if not isinstance(actual, HistoryResult) or not isinstance(reference, HistoryResult):
        raise TypeError("Provide two HistoryResult objects.")
    if not isinstance(reference_source, str) or not reference_source.strip():
        raise ValueError("reference_source must identify the comparison reference.")
    if (isinstance(max_interval, (bool, np.bool_)) or not isinstance(max_interval, Real)
            or not isfinite(max_interval) or max_interval <= 0):
        raise ValueError("max_interval must be finite and positive in the abscissa unit.")
    for key in ("unit", "abscissa_unit", "abscissa_name"):
        value = getattr(actual, key)
        if not isinstance(value, str) or not value.strip() or value != getattr(reference, key):
            raise ValueError(f"History {key} must be explicit and identical; convert explicitly.")
    # HistoryResult arrays can be reused by callers: revalidate and detach now.
    arrays = []
    for h in (actual, reference):
        x, y = np.asarray(h.abscissa), np.asarray(h.values)
        if (np.iscomplexobj(x) or np.iscomplexobj(y) or np.ma.isMaskedArray(h.values)
                or np.ma.isMaskedArray(h.abscissa)):
            raise ValueError("Histories must contain real, unmasked samples.")
        x, y = x.astype(float, copy=True), y.astype(float, copy=True)
        if (x.ndim != 1 or x.size < 2 or y.ndim < 1 or y.size == 0 or y.shape[0] != x.size
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or np.any(np.diff(x) <= 0)):
            raise ValueError("Require at least two finite, strictly ordered, aligned history samples.")
        if np.any(np.diff(x) > max_interval):
            raise ValueError("History contains an interval above max_interval; compare separate segments.")
        arrays.append((x, y))
    (x, av), (rx, rv) = arrays
    if av.shape != rv.shape or not np.array_equal(x, rx):
        raise ValueError("History coordinates and component shapes must match exactly; align explicitly.")
    with np.errstate(over="raise", invalid="raise"):
        try:
            error = av-rv
            scale = np.max(np.abs(error), axis=0)
            normalized = np.divide(error, scale, out=np.zeros_like(error), where=scale != 0)
            dt = np.diff(x)
            weights = (dt / dt.sum()).reshape((-1,) + (1,)*(error.ndim-1))
            left, right = normalized[:-1], normalized[1:]
            weighted_mean = scale*np.sum(weights*(left+right)/2, axis=0)
            weighted_rms = scale*np.sqrt(np.sum(weights*(left*left+left*right+right*right)/3, axis=0))
            sample_rms = scale*np.sqrt(np.mean(normalized**2, axis=0))
        except FloatingPointError as exc:
            raise ValueError("History error or coordinate span is not representable.") from exc

    def identity(h, pair):
        digest = sha256()
        for values in pair:
            digest.update(str(values.shape).encode("ascii"))
            digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
        return dict(h.as_dict(include_values=False), numeric_sha256=digest.hexdigest())

    return {
        "schema": "agentfem.history-errors.v1", "reference_source": reference_source.strip(),
        "actual": identity(actual, arrays[0]), "reference": identity(reference, arrays[1]),
        "unit": actual.unit, "abscissa_unit": actual.abscissa_unit,
        "interval": [float(x[0]), float(x[-1])], "max_interval": float(max_interval),
        "maximum_absolute_error": np.asarray(scale).tolist(),
        "sample_rms_error": np.asarray(sample_rms).tolist(),
        "coordinate_weighted_mean_error": np.asarray(weighted_mean).tolist(),
        "coordinate_weighted_rms_error": np.asarray(weighted_rms).tolist(),
        "alignment": "exact", "integration": "exact integral of piecewise-linear error and its square",
        "scope": "Component-wise descriptive errors; no uncertainty, independence or automatic scientific acceptance",
    }


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class VerificationClaim:
    """One explicit, machine-readable scientific acceptance claim."""

    name: str
    observable: str
    reference: str
    status: ClaimStatus
    criterion: str
    kind: ClaimKind = "verification"
    actual: object | None = None
    expected: object | None = None
    relative_tolerance: float | None = None
    absolute_tolerance: float | None = None
    validity_domain: str = ""
    evidence: Mapping[str, object] = field(default_factory=dict)
    message: str = ""

    def __post_init__(self) -> None:
        for attribute in ("name", "observable", "reference", "criterion"):
            if not str(getattr(self, attribute)).strip():
                raise ValueError(f"VerificationClaim.{attribute} must not be empty.")
        if self.status not in {"passed", "failed", "inconclusive"}:
            raise ValueError("Claim status must be passed, failed, or inconclusive.")
        if self.kind not in {"runtime", "verification", "validation"}:
            raise ValueError(
                "Claim kind must be runtime, verification, or validation."
            )
        for attribute in ("relative_tolerance", "absolute_tolerance"):
            value = getattr(self, attribute)
            if value is not None and (not isfinite(value) or value < 0.0):
                raise ValueError(f"{attribute} must be finite and nonnegative.")

    @classmethod
    def compare(
        cls,
        *,
        name: str,
        observable: str,
        actual,
        expected,
        reference: str,
        relative_tolerance: float = 0.0,
        absolute_tolerance: float = 0.0,
        strict: bool = False,
        validity_domain: str = "",
        applicable: bool = True,
        kind: ClaimKind = "verification",
        evidence: Mapping[str, object] | None = None,
    ) -> "VerificationClaim":
        """Compare real observations at the same sample layout.

        A scalar ``expected`` explicitly denotes a constant reference (for
        example zero stress at every point). Other shapes must match exactly;
        NumPy broadcasting cannot establish correspondence between samples.
        Empty observations are inconclusive, never a vacuous verification.
        Set ``strict=True`` for a published open bound: every absolute error
        must be *less than* atol + rtol * abs(expected), not equal to it.
        """

        _require_unmasked(actual, label="observations")
        _require_unmasked(expected, label="reference")
        if np.iscomplexobj(actual) or np.iscomplexobj(expected):
            raise TypeError("Verification comparison requires real observations.")
        actual_array = np.asarray(actual, dtype=float)
        expected_array = np.asarray(expected, dtype=float)
        for tolerance in (relative_tolerance, absolute_tolerance):
            if not isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("Comparison tolerances must be finite and nonnegative.")
        nonempty = actual_array.size > 0 and expected_array.size > 0
        same_layout = (actual_array.shape == expected_array.shape
                       or expected_array.ndim == 0)
        finite = bool(
            np.all(np.isfinite(actual_array))
            and np.all(np.isfinite(expected_array))
        )
        if not isinstance(strict, bool):
            raise TypeError("strict must be a boolean.")
        accepted = False
        if nonempty and same_layout and finite:
            bound = absolute_tolerance + relative_tolerance * np.abs(expected_array)
            compare = np.less if strict else np.less_equal
            accepted = bool(np.all(compare(np.abs(actual_array - expected_array), bound)))
        if not applicable:
            status: ClaimStatus = "inconclusive"
            message = "The declared reference is outside its validity domain."
        elif not nonempty:
            status = "inconclusive"
            message = "An empty observation or reference cannot establish verification."
        elif not same_layout:
            status = "failed"
            message = (
                f"Observation shape {actual_array.shape} differs from reference "
                f"shape {expected_array.shape}; explicit sample correspondence is required."
            )
        elif accepted:
            status = "passed"
            message = "The observable satisfies the declared numerical contract."
        else:
            status = "failed"
            message = "The observable is outside the declared numerical contract."
        return cls(
            name=name,
            observable=observable,
            reference=reference,
            status=status,
            criterion=(
                "abs(actual - expected) < atol + rtol * abs(expected)"
                if strict else f"allclose(rtol={float(relative_tolerance):g}, "
                f"atol={float(absolute_tolerance):g})"
            ),
            kind=kind,
            # Evidence describes the compared station, not the caller's next
            # writable state. Keep a detached immutable numeric receipt.
            actual=np.frombuffer(actual_array.tobytes(), dtype=float).reshape(actual_array.shape),
            expected=np.frombuffer(expected_array.tobytes(), dtype=float).reshape(expected_array.shape),
            relative_tolerance=float(relative_tolerance),
            absolute_tolerance=float(absolute_tolerance),
            validity_domain=validity_domain,
            evidence={} if evidence is None else dict(evidence),
            message=message,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "observable": self.observable,
            "reference": self.reference,
            "status": self.status,
            "criterion": self.criterion,
            "kind": self.kind,
            "actual": _json_value(self.actual),
            "expected": _json_value(self.expected),
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
            "validity_domain": self.validity_domain,
            "evidence": _json_value(self.evidence),
            "message": self.message,
        }


@dataclass(frozen=True, init=False)
class ReferenceScope:
    """Bind several independent comparisons to one frozen input configuration.

    Construct before solving. Declare domain choices and, optionally, named
    arrays in a stable physical order. Array digests use the existing scientific
    manifest; labels and sampling options are the caller's responsibility.
    This checks only declared inputs. It never derives a target from results.
    """

    source: str
    domain: str
    expected_fingerprint: str
    fingerprint: str
    _inputs: str = field(repr=False)
    _arrays: str = field(repr=False)
    _motion: str | None = field(default=None, repr=False)

    def __init__(self, *, source: str, domain: str, expected_fingerprint: str,
                 inputs: Mapping[str, object], arrays: Mapping[str, object] | None = None):
        import json
        import re
        from .provenance import _declared_input_identity, scientific_input_manifest

        if any(not isinstance(s, str) or not s.strip() for s in (source, domain)):
            raise ValueError("Name the independent reference and its validity domain.")
        if (not isinstance(expected_fingerprint, str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_fingerprint)):
            raise ValueError("Supply a frozen sha256 input fingerprint.")
        arrays = {} if arrays is None else arrays
        if not isinstance(inputs, Mapping) or not isinstance(arrays, Mapping):
            raise TypeError("Use named inputs and arrays.")
        if any(not isinstance(k, str) or not k.strip() for k in (*inputs, *arrays)):
            raise ValueError("Use nonempty string labels for inputs and arrays.")
        if "arrays" in inputs or not (inputs or arrays):
            raise ValueError("Declare nonempty inputs and reserve 'arrays' for array evidence.")
        values = dict(inputs)
        for name, array in arrays.items():
            if (not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array)
                    or array.dtype.kind not in "biufc" or not array.size
                    or not np.all(np.isfinite(array))):
                raise ValueError(f"{name}: expected a finite, nonempty numerical array.")
        record = scientific_input_manifest(arrays) if arrays else None
        if record:
            values["arrays"] = record["fingerprint"]
        settings = scientific_input_manifest(values, require_nonempty=True)
        fingerprint = _declared_input_identity(settings)
        if fingerprint is None:
            raise ValueError(f"Incomplete or opaque reference inputs: {settings['missing']}.")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "expected_fingerprint", expected_fingerprint)
        object.__setattr__(self, "fingerprint", fingerprint)
        # A frozen outer dataclass alone would leave nested dictionaries mutable.
        # Expose detached JSON records suitable for SimulationResult metadata.
        object.__setattr__(self, "_inputs", json.dumps(settings["record"], sort_keys=True))
        object.__setattr__(self, "_arrays", json.dumps(record["record"] if record else {}, sort_keys=True))

    @property
    def inputs(self):
        """Snapshot of the declared inputs, including the optional array-set digest."""
        import json
        return json.loads(self._inputs)

    @property
    def arrays(self):
        """Per-array dtype, shape and digest; no live arrays are retained."""
        import json
        return json.loads(self._arrays)

    @property
    def applicable(self):
        return self.fingerprint == self.expected_fingerprint

    @classmethod
    def for_prescribed_motion(cls, *, model, step, nodes, mass, support, source, domain,
                              expected_fingerprint, inputs, arrays):
        """Scope a fixed-step serial nodal model driven by one prescribed velocity.

        Supply geometry, connectivity and problem-specific choices explicitly.
        Register every other support by physical location, independent of order.
        Bind before the first step. Initial nodal fields and the prescribed
        half-step velocities participate in identity. External callbacks and
        additional moving supports without explicit velocities are unsupported.
        """
        import json
        from .constraints import dirichlet_constraints
        supports = tuple(dirichlet_constraints(model.constraints))
        if (step.integrator.mass is not mass or step.study is not model.study
                or sorted(map(id, supports)) != sorted(map(id, step.prescribed))
                or len(supports) != len(model.constraints)):
            raise ValueError("Require the step's actual mass, study and complete Dirichlet set.")
        if (sum(bc is support for bc in supports) != 1
                or getattr(support, "explicit_rates", None) != "velocity_control"
                or getattr(step, "update_load", None) is not None):
            raise ValueError("Select a registered velocity control without external load updates.")
        if step.completed_steps or getattr(step.residual, "external", None) is not None:
            raise ValueError("Snapshot requires a fresh step without an external force provider.")
        if any(getattr(bc, "amplitude", None) is not None and
               getattr(bc, "explicit_rates", None) != "velocity_control" for bc in supports):
            raise ValueError("Moving supports require explicit velocities for this snapshot.")
        initial = {f"initial_{key}": nodes.values(getattr(step.state, key))
                   for key in ("u", "v", "a")}
        if (set(inputs) & {"study", "residual", "dt", "limit", "rates", "additional_supports", "primary_motion"}
                or set(arrays) & ({"drive", "fixed", "mass"} | initial.keys())):
            raise ValueError("Do not override automatically recorded inputs.")
        clock = np.arange(step.steps + 1) * step.dt
        records = [nodes.support_record(bc, times=clock, fixed_dt=step.dt) for bc in supports]
        positions = [tuple(p) for record in records for p in record["positions"]]
        if len(set(positions)) != len(positions):
            raise ValueError("Overlapping support prescriptions.")
        others = sorted((r for bc, r in zip(supports, records) if bc is not support),
                        key=lambda r: r["positions"])
        main = next(r for bc, r in zip(supports, records) if bc is support)
        settings = dict(inputs, primary_motion=main, study=model.study.summary(), residual=step.residual.summary(),
                        dt=step.dt, limit=step.steps, rates=support.explicit_rates)
        if others:
            settings["additional_supports"] = others
        data = dict(arrays, **initial, mass=nodes.values(mass), fixed=nodes.constrained(*supports))
        scope = cls(source=source, domain=domain, expected_fingerprint=expected_fingerprint,
                    inputs=settings, arrays=data)
        object.__setattr__(scope, "_motion", json.dumps(dict(primary=main, others=others)))
        return scope

    def attach_to(self, result):
        """Register declared inputs and the reference applicability, without changing checks."""
        result.add_scientific_inputs(self.inputs)
        if self._motion is not None:
            import json
            result.metadata["prescribed_motion"] = json.loads(self._motion)
        result.metadata["experiment"] = dict(inputs=self.inputs, fingerprint=self.fingerprint,
                                             reference=self.applicable, arrays=self.arrays)

    def compare(self, *, name, observable, actual, expected, absolute_tolerance=0.,
                relative_tolerance=0., strict=False, protocol=None, required_protocol=None):
        """Check the input scope and, optionally, this observable's measurement protocol.

        Declare both actual and required settings as nonempty mappings.
        Identical readings from different measurement windows are not proof
        of equivalence. Other claims on the same model are unaffected.
        """
        evidence = {"inputs": self.fingerprint, "required_inputs": self.expected_fingerprint}
        compatible = True
        if protocol is not None or required_protocol is not None:
            from .provenance import _declared_input_identity, scientific_input_manifest

            for key, value in (("protocol", protocol), ("required_protocol", required_protocol)):
                if not isinstance(value, Mapping) or not value:
                    raise ValueError("Provide both measurement protocols as nonempty mappings.")
                manifest = scientific_input_manifest(value)
                if _declared_input_identity(manifest) is None:
                    raise ValueError("A measurement protocol must be complete.")
                evidence[key] = manifest["record"]
            compatible = evidence["protocol"] == evidence["required_protocol"]
            evidence.update(protocol_matches=compatible, observed=actual is not None)
        return VerificationClaim.compare(
            name=name, observable=observable, actual=[] if actual is None else actual,
            expected=expected, reference=self.source, validity_domain=self.domain,
            applicable=self.applicable and compatible, absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance, strict=strict, evidence=evidence,
        )


@dataclass(frozen=True)
class VerificationReport:
    """Trust decision derived from execution state and scientific claims."""

    claims: tuple[VerificationClaim, ...] = ()
    computed: bool = True
    converged: bool = False
    scope: str = "simulation"
    quality_policy: str | None = None
    minimum_trust_level: TrustLevel | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "claims", tuple(self.claims))
        if self.converged and not self.computed:
            raise ValueError("A converged report must also be computed.")
        if not str(self.scope).strip():
            raise ValueError("VerificationReport.scope must not be empty.")
        if self.minimum_trust_level is not None:
            trust_rank(self.minimum_trust_level)

    @property
    def trust_level(self) -> TrustLevel:
        if not self.computed:
            return "not_computed"
        if not self.converged:
            return "computed"
        if any(item.status != "passed" for item in self.claims):
            return "converged"
        scientific = tuple(
            item for item in self.claims if item.kind != "runtime"
        )
        if not scientific:
            return "converged"
        if any(item.kind == "validation" for item in scientific):
            return "validated"
        return "verified"

    @property
    def acceptable(self) -> bool:
        """Return true only when every declared claim passes."""

        claims_pass = bool(self.claims) and all(
            item.status == "passed" for item in self.claims
        )
        if self.minimum_trust_level is None:
            return claims_pass
        return claims_pass and trust_rank(self.trust_level) >= trust_rank(
            self.minimum_trust_level
        )

    def require(self, minimum: TrustLevel | None = None) -> None:
        selected = minimum or self.minimum_trust_level or "verified"
        if trust_rank(self.trust_level) < trust_rank(selected):
            failed = tuple(
                item.name for item in self.claims if item.status != "passed"
            )
            raise RuntimeError(
                f"Trust level {self.trust_level!r} is below required "
                f"{selected!r}; unresolved claims={failed}."
            )
        failed = tuple(item.name for item in self.claims if item.status != "passed")
        if failed:
            raise RuntimeError(
                f"Quality checks did not pass; unresolved claims={failed}."
            )

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": "agentfem.verification-report",
            "schema_version": "0.1.0",
            "scope": self.scope,
            "computed": self.computed,
            "converged": self.converged,
            "trust_level": self.trust_level,
            "acceptable": self.acceptable,
            "quality_policy": self.quality_policy,
            "minimum_trust_level": self.minimum_trust_level,
            "claims": [item.as_dict() for item in self.claims],
        }


@dataclass(frozen=True)
class QualityPolicy:
    """Low-ceremony acceptance policy for one result or dataset boundary."""

    name: QualityPreset
    minimum_trust_level: TrustLevel
    description: str

    def __post_init__(self) -> None:
        if self.name not in {"exploratory", "engineering", "release"}:
            raise ValueError(f"Unknown quality policy {self.name!r}.")
        trust_rank(self.minimum_trust_level)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "minimum_trust_level": self.minimum_trust_level,
            "description": self.description,
        }


_QUALITY_POLICIES = {
    "exploratory": QualityPolicy(
        "exploratory",
        "computed",
        "Finite, inspectable output from a completed exploratory run.",
    ),
    "engineering": QualityPolicy(
        "engineering",
        "converged",
        "Converged procedure with finite payload and declared runtime checks.",
    ),
    "release": QualityPolicy(
        "release",
        "verified",
        "Engineering checks plus passed scientific reference evidence.",
    ),
}


@dataclass(frozen=True)
class ConvergenceSample:
    """One observable evaluated at a declared discretization size."""

    characteristic_size: float
    value: object
    label: str = ""
    evidence: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        size = float(self.characteristic_size)
        values = np.asarray(self.value, dtype=float)
        if not isfinite(size) or size <= 0.0:
            raise ValueError("Convergence characteristic_size must be positive.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Convergence sample values must be finite.")
        object.__setattr__(self, "characteristic_size", size)
        object.__setattr__(self, "value", values.copy())


@dataclass(frozen=True)
class ConvergenceStudy:
    """A coarse-to-fine mesh or time-step convergence sequence."""

    name: str
    observable: str
    samples: tuple[ConvergenceSample, ...]
    discretization: str = "mesh"

    def __post_init__(self) -> None:
        samples = tuple(self.samples)
        if len(samples) < 2:
            raise ValueError("ConvergenceStudy requires at least two samples.")
        sizes = tuple(item.characteristic_size for item in samples)
        if any(fine >= coarse for coarse, fine in zip(sizes, sizes[1:])):
            raise ValueError(
                "Convergence samples must be ordered coarse-to-fine with "
                "strictly decreasing characteristic_size."
            )
        shapes = {np.asarray(item.value).shape for item in samples}
        if len(shapes) != 1:
            raise ValueError("Convergence sample values must share one shape.")
        object.__setattr__(self, "samples", samples)

    @property
    def finest_relative_change(self) -> float:
        coarse = np.asarray(self.samples[-2].value, dtype=float)
        fine = np.asarray(self.samples[-1].value, dtype=float)
        numerator = float(np.linalg.norm(fine - coarse))
        denominator = max(float(np.linalg.norm(fine)), np.finfo(float).tiny)
        return numerator / denominator

    @property
    def observed_order(self) -> float | None:
        """Return an observed order for the last three uniformly refined runs."""

        if len(self.samples) < 3:
            return None
        first, second, third = self.samples[-3:]
        ratio_1 = first.characteristic_size / second.characteristic_size
        ratio_2 = second.characteristic_size / third.characteristic_size
        if not np.isclose(ratio_1, ratio_2, rtol=1.0e-6, atol=1.0e-12):
            return None
        difference_1 = float(np.linalg.norm(first.value - second.value))
        difference_2 = float(np.linalg.norm(second.value - third.value))
        if difference_1 <= 0.0 or difference_2 <= 0.0:
            return None
        return log(difference_1 / difference_2) / log(ratio_1)

    def verify(
        self,
        *,
        maximum_relative_change: float,
        minimum_observed_order: float | None = None,
        reference: str = "successive discretization refinement",
    ) -> VerificationClaim:
        """Create a claim without treating solver convergence as mesh convergence."""

        limit = float(maximum_relative_change)
        if not isfinite(limit) or limit < 0.0:
            raise ValueError("maximum_relative_change must be nonnegative.")
        order = self.observed_order
        change_passes = self.finest_relative_change <= limit
        order_available = minimum_observed_order is None or order is not None
        order_passes = (
            minimum_observed_order is None
            or (order is not None and order >= float(minimum_observed_order))
        )
        status: ClaimStatus
        if not order_available:
            status = "inconclusive"
        else:
            status = "passed" if change_passes and order_passes else "failed"
        criterion = f"finest relative change <= {limit:g}"
        if minimum_observed_order is not None:
            criterion += f" and observed order >= {float(minimum_observed_order):g}"
        return VerificationClaim(
            name=self.name,
            observable=self.observable,
            reference=reference,
            status=status,
            criterion=criterion,
            actual=self.finest_relative_change,
            expected=limit,
            evidence=self.as_dict(),
            message=(
                "The discretization sequence satisfies the declared contract."
                if status == "passed"
                else "The discretization sequence does not establish the declared accuracy."
            ),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "convergence_study",
            "name": self.name,
            "observable": self.observable,
            "discretization": self.discretization,
            "sample_count": len(self.samples),
            "characteristic_sizes": [
                item.characteristic_size for item in self.samples
            ],
            "values": [_json_value(item.value) for item in self.samples],
            "finest_relative_change": self.finest_relative_change,
            "observed_order": self.observed_order,
            "samples": [
                {
                    "label": item.label,
                    "evidence": _json_value(item.evidence),
                }
                for item in self.samples
            ],
        }


def report(
    *claims: VerificationClaim,
    computed: bool = True,
    converged: bool = True,
    scope: str = "simulation",
) -> VerificationReport:
    """Concise public constructor for a verification report."""

    return VerificationReport(
        claims=tuple(claims),
        computed=computed,
        converged=converged,
        scope=scope,
    )


def quality_policy(value: str | QualityPolicy) -> QualityPolicy:
    """Return one named public quality policy."""

    if isinstance(value, QualityPolicy):
        return value
    selected = str(value).strip().lower().replace("-", "_")
    try:
        return _QUALITY_POLICIES[selected]
    except KeyError as exc:
        raise ValueError(
            f"Unknown quality policy {value!r}; expected "
            f"{tuple(_QUALITY_POLICIES)}."
        ) from exc


def assess(
    result,
    quality: str | QualityPolicy = "engineering",
    *,
    claims: Iterable[VerificationClaim] = (),
    converged: bool | None = None,
    required_quantities: Iterable[str] = (),
    required_histories: Iterable[str] = (),
    required_artifacts: Iterable[str] = (),
    attach: bool = True,
) -> VerificationReport:
    """Apply a quality preset and inexpensive deterministic result checks.

    This function does not manufacture scientific evidence. Runtime checks
    have ``kind='runtime'`` and can establish that a converged result is fit
    for an engineering workflow, but only an explicit verification/reference
    claim can promote it to ``verified`` for the release policy.
    """

    policy = quality_policy(quality)
    status = str(getattr(result, "status", "")).strip().lower()
    computed = status == "completed"
    existing = getattr(result, "verification", None)
    previous_claims = ()
    if isinstance(existing, VerificationReport):
        previous_claims = tuple(
            item for item in existing.claims if item.kind != "runtime"
        )
    scientific_claims = _unique_claims((*previous_claims, *tuple(claims)))
    runtime_claims = _runtime_checks(
        result,
        required_quantities=tuple(required_quantities),
        required_histories=tuple(required_histories),
        required_artifacts=tuple(required_artifacts),
        require_contact_feature_integrity=policy.name != "exploratory",
        require_contact_feature_certification=policy.name == "release",
    )
    selected_convergence = (
        _infer_converged(result)
        if converged is None
        else bool(converged)
    )
    selected_convergence = bool(computed and selected_convergence)
    selected_report = VerificationReport(
        claims=(*scientific_claims, *runtime_claims),
        computed=computed,
        converged=selected_convergence,
        scope=getattr(existing, "scope", "simulation"),
        quality_policy=policy.name,
        minimum_trust_level=policy.minimum_trust_level,
    )
    if attach:
        add = getattr(result, "add_verification", None)
        if not callable(add):
            raise TypeError(
                "verification.assess requires a SimulationResult-like object "
                "with add_verification()."
            )
        # A reassessment already includes previous scientific claims and
        # replaces the old runtime checks (notably after artifact creation).
        if isinstance(existing, VerificationReport):
            add(selected_report, replace=True)
        else:
            add(selected_report)
    return selected_report


def _runtime_checks(
    result,
    *,
    required_quantities: tuple[str, ...],
    required_histories: tuple[str, ...],
    required_artifacts: tuple[str, ...],
    require_contact_feature_integrity: bool,
    require_contact_feature_certification: bool,
) -> tuple[VerificationClaim, ...]:
    quantities = getattr(result, "quantities", {})
    fields = getattr(result, "fields", {})
    histories = getattr(result, "histories", {})
    artifacts = getattr(result, "artifacts", {})
    status_ok = str(getattr(result, "status", "")).lower() == "completed"
    claims = [
        _runtime_claim(
            "execution_completed",
            status_ok,
            observable="result.status",
            actual=getattr(result, "status", None),
            expected="completed",
            criterion="status == 'completed'",
        )
    ]
    payload_count = len(quantities) + len(fields) + len(histories) + len(artifacts)
    claims.append(
        _runtime_claim(
            "result_payload_present",
            payload_count > 0,
            observable="registered result payload",
            actual=payload_count,
            expected="> 0",
            criterion="at least one quantity, field, history, or artifact",
        )
    )

    finite, field_evidence = _finite_live_fields(fields)
    claims.append(
        _runtime_claim(
            "finite_live_fields",
            finite,
            observable="live field coefficients",
            actual=field_evidence,
            expected="all finite",
            criterion="all inspectable owned field coefficients are finite",
        )
    )

    required = {
        "quantities": (required_quantities, quantities),
        "histories": (required_histories, histories),
        "artifacts": (required_artifacts, artifacts),
    }
    missing = {
        kind: tuple(name for name in names if name not in records)
        for kind, (names, records) in required.items()
    }
    missing = {kind: names for kind, names in missing.items() if names}
    claims.append(
        _runtime_claim(
            "required_outputs_present",
            not missing,
            observable="declared result contract",
            actual=missing,
            expected="no missing records",
            criterion="all required quantities, histories, and artifacts exist",
        )
    )

    missing_files = tuple(
        name
        for name in required_artifacts
        if name in artifacts and not _artifact_exists(artifacts[name])
    )
    claims.append(
        _runtime_claim(
            "required_artifacts_materialized",
            not missing_files,
            observable="required artifact paths",
            actual=missing_files,
            expected="all materialized",
            criterion="every required artifact path exists",
        )
    )

    checkpoint_ok, checkpoint_evidence = _checkpoint_contract_evidence(result)
    if checkpoint_evidence["inspected"]:
        claims.append(
            _runtime_claim(
                "checkpoint_contract_consistent",
                checkpoint_ok,
                observable="checkpoint capability, policy, and result records",
                actual=checkpoint_evidence,
                expected="one preflighted contract consistent with every record",
                criterion=(
                    "checkpoint schemas and portability claims agree with the "
                    "preflighted procedure contract"
                ),
            )
        )

    constraint_ok, constraint_evidence = _constraint_balance_evidence(result)
    if constraint_evidence["inspected"]:
        claims.append(
            _runtime_claim(
                "constraint_evidence_consistent",
                constraint_ok,
                observable=(
                    "constraint capability, dual, accepted-path work, and "
                    "balance records"
                ),
                actual=constraint_evidence,
                expected="one complete provider-owned force/work contract",
                criterion=(
                    "declared force/work availability agrees with every "
                    "serialized provider evidence channel"
                ),
            )
        )

    feature_ok, feature_evidence = _contact_feature_evidence(result)
    if require_contact_feature_integrity and feature_evidence["inspected"]:
        claims.append(
            _runtime_claim(
                "no_observed_uncertified_contact_feature_transition",
                feature_ok,
                observable="accepted rigid-contact point diagnostics",
                actual=feature_evidence,
                expected=(
                    "no sampled mixed-feature face without certified integration "
                    "and no unsupported active edge/vertex contact"
                ),
                criterion=(
                    "sampled active feature switches require a supported "
                    "transition integral; active lower-dimensional contact "
                    "requires its own law; no observed switch is not a "
                    "whole-face or whole-path coverage certificate"
                ),
            )
        )
        if require_contact_feature_certification:
            records = feature_evidence["records"]
            accepted_path = feature_evidence.get("accepted_path")
            path_certified = (
                isinstance(accepted_path, Mapping)
                and accepted_path.get("complete") is True
                and isinstance(accepted_path.get("pairs"), (tuple, list))
                and all(
                    isinstance(item, Mapping)
                    and item.get("all_observed_integrals_certified") is True
                    for item in accepted_path["pairs"]
                )
            )
            certified = not feature_evidence["issues"] and all(
                item["feature_transition_integral_certified"]
                for item in records
            ) and path_certified
            claims.append(
                _runtime_claim(
                    "polyhedral_contact_integral_certified",
                    certified,
                    observable="accepted reviewed faceted contact integration diagnostics",
                    actual=feature_evidence,
                    expected="every reviewed faceted pair has certified feature integration",
                    criterion=(
                        "zero sampled-switch or active-point counts cannot certify "
                        "the integral or whole-face separation"
                    ),
                )
            )

    execution = getattr(result, "metadata", {}).get("execution")
    if isinstance(execution, Mapping):
        events = execution.get("events", ())
        kinds = tuple(
            item.get("kind") for item in events if isinstance(item, Mapping)
        )
        failed = "step_failed" in kinds
        started = any(kind in kinds for kind in ("step_started", "transient_started"))
        finished = any(
            kind in kinds
            for kind in ("step_completed", "step_paused", "transient_completed")
        )
        claims.append(
            _runtime_claim(
                "execution_trace_complete",
                not failed and (not started or finished),
                observable="structured solve-event trace",
                actual={
                    "event_count": len(kinds),
                    "failed": failed,
                    "started": started,
                    "finished": finished,
                },
                expected="no failure and every started procedure finished",
                criterion="structured event trace has no unfinished or failed step",
            )
        )
    return tuple(claims)


def _contact_feature_evidence(result) -> tuple[bool, dict[str, object]]:
    """Expose a known contact-integration gap without inventing validation."""

    metadata = getattr(result, "metadata", {})
    raw = (
        metadata.get("rigid_contact_point_diagnostics")
        if isinstance(metadata, Mapping)
        else None
    )
    if raw is None:
        path = (
            metadata.get("rigid_contact_feature_path")
            if isinstance(metadata, Mapping) else None
        )
        if path is None:
            return True, {"inspected": False}
        return False, {
            "inspected": True,
            "records": (),
            "accepted_path": path,
            "issues": ("accepted contact feature path has no current pair diagnostics",),
            "scope": "sampled_warning_not_complete_feature_coverage_proof",
        }
    records = (raw,) if isinstance(raw, Mapping) else raw
    if not isinstance(records, (tuple, list)):
        return False, {
            "inspected": True,
            "records": (),
            "issues": ("invalid contact diagnostic layout",),
        }
    observed = []
    issues = []
    inspected = False
    for index, item in enumerate(records):
        if not isinstance(item, Mapping):
            issues.append(f"contact diagnostic {index} is not a mapping")
            inspected = True
            continue
        if "sampled_mixed_feature_slave_faces" not in item:
            continue
        inspected = True
        count = item["sampled_mixed_feature_slave_faces"]
        active_count = item.get("active_point_count")
        certified = item.get("feature_transition_integral_certified")
        feature_counts = item.get("active_feature_counts")
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
            or not isinstance(certified, bool)
            or (
                active_count is not None
                and (
                    isinstance(active_count, bool)
                    or not isinstance(active_count, (int, np.integer))
                    or active_count < 0
                )
            )
        ):
            issues.append(f"contact diagnostic {index} has invalid feature evidence")
            continue
        if feature_counts is not None and (
            not isinstance(feature_counts, Mapping)
            or set(feature_counts) != {"face", "edge", "vertex"}
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 0
                for value in feature_counts.values()
            )
            or (
                active_count is not None
                and sum(feature_counts.values()) != active_count
            )
        ):
            issues.append(f"contact diagnostic {index} has invalid active feature counts")
            continue
        record = {
            "constraint": str(item.get("constraint", index)),
            "sampled_mixed_feature_slave_faces": int(count),
            "feature_transition_integral_certified": certified,
            "active_point_count": (
                None if active_count is None else int(active_count)
            ),
            "active_feature_counts": (
                None if feature_counts is None
                else {key: int(feature_counts[key]) for key in ("face", "edge", "vertex")}
            ),
        }
        observed.append(record)
        if count > 0 and not certified:
            issues.append(
                f"{record['constraint']} has {int(count)} sampled mixed-feature "
                "slave faces without a certified transition integral"
            )
        if feature_counts is not None and (
            feature_counts["edge"] or feature_counts["vertex"]
        ):
            issues.append(
                f"{record['constraint']} has sampled active physical "
                "edge/vertex contact without an admitted lower-dimensional law"
            )
    path = metadata.get("rigid_contact_feature_path")
    if path is not None:
        inspected = True
        expected_pairs = {
            item["constraint"] for item in observed
            if item["active_feature_counts"] is not None
            or "sampled_mixed_feature_slave_faces" in item
        }
        if not expected_pairs:
            issues.append("accepted contact feature path has no reviewed faceted pair")
        path_pairs = path.get("pairs") if isinstance(path, Mapping) else None
        if (
            not isinstance(path, Mapping)
            or path.get("schema") != "agentfem.contact-feature-path.v1"
            or type(path.get("complete")) is not bool
            or type(path.get("accepted_station_count")) is not int
            or path["accepted_station_count"] < 1
            or not isinstance(path_pairs, (tuple, list))
        ):
            issues.append("accepted contact feature path has invalid schema")
        else:
            seen = set()
            for item in path_pairs:
                if not isinstance(item, Mapping):
                    issues.append("accepted contact feature path has invalid pair")
                    continue
                name = item.get("constraint")
                counts = (
                    "accepted_station_count",
                    "maximum_sampled_mixed_feature_slave_faces",
                    "maximum_active_edge_points",
                    "maximum_active_vertex_points",
                )
                if (
                    not isinstance(name, str) or name in seen
                    or any(type(item.get(key)) is not int or item[key] < 0 for key in counts)
                    or type(item.get("all_observed_integrals_certified")) is not bool
                    or item["accepted_station_count"] > path["accepted_station_count"]
                ):
                    issues.append("accepted contact feature path has invalid pair counts")
                    continue
                seen.add(name)
                if item["accepted_station_count"] != path["accepted_station_count"]:
                    issues.append(f"{name} contact feature path omits accepted stations")
                if item["maximum_sampled_mixed_feature_slave_faces"] > 0 and not item[
                    "all_observed_integrals_certified"
                ]:
                    issues.append(
                        f"{name} had a sampled mixed-feature slave face at an "
                        "earlier accepted station without certified integration"
                    )
                if item["maximum_active_edge_points"] or item[
                    "maximum_active_vertex_points"
                ]:
                    issues.append(
                        f"{name} had active physical edge/vertex contact at an "
                        "earlier accepted station without an admitted law"
                    )
            if seen != expected_pairs:
                issues.append("accepted contact feature path pair coverage differs")
            if not path["complete"]:
                issues.append("accepted contact feature path is incomplete")
    return not issues, {
        "inspected": inspected,
        "records": tuple(observed),
        "accepted_path": path,
        "issues": tuple(issues),
        "scope": "sampled_warning_not_complete_feature_coverage_proof",
    }


def _checkpoint_contract_evidence(result) -> tuple[bool, dict[str, object]]:
    """Check durable-state evidence without claiming restart was exercised."""

    contract = getattr(result, "checkpoint_contract", {})
    records = getattr(result, "checkpoints", {})
    inspected = bool(contract or records)
    evidence: dict[str, object] = {
        "inspected": inspected,
        "contract_present": bool(contract),
        "record_count": len(records),
        "issues": (),
    }
    if not inspected:
        return True, evidence
    issues = []
    if not isinstance(contract, Mapping) or not contract:
        issues.append("checkpoint records exist without a preflighted contract")
        evidence["issues"] = tuple(issues)
        return False, evidence
    if contract.get("schema") != "agentfem.checkpoint-contract":
        issues.append("checkpoint contract schema is missing or unsupported")
    status = contract.get("status")
    policy = contract.get("policy")
    capabilities = contract.get("capabilities")
    if status == "accepted" and not isinstance(policy, Mapping):
        issues.append("accepted checkpoint contract has no typed policy")
    if status == "available_not_requested" and policy is not None:
        issues.append("unrequested checkpoint contract unexpectedly contains a policy")
    if not isinstance(capabilities, Mapping):
        issues.append("checkpoint capabilities are missing")
        capabilities = {}
    allowed_schemas = set(capabilities.get("schemas", ()))
    unknown_schemas = tuple(
        sorted(
            {
                str(getattr(record, "schema", ""))
                for record in records.values()
                if str(getattr(record, "schema", "")) not in allowed_schemas
            }
        )
    )
    if unknown_schemas:
        issues.append(f"checkpoint schemas are outside the contract: {unknown_schemas}")
    portable_records = tuple(
        sorted(
            str(name)
            for name, record in records.items()
            if bool(getattr(record, "portable", False))
        )
    )
    nonportable_records = tuple(
        sorted(
            str(name)
            for name, record in records.items()
            if not bool(getattr(record, "portable", False))
        )
    )
    rank_capability = capabilities.get("rank_count_portability")
    if rank_capability == "unsupported" and portable_records:
        issues.append("portable records contradict an unsupported portability contract")
    if isinstance(policy, Mapping) and bool(policy.get("portable")) and nonportable_records:
        issues.append("portable policy produced partition-bound checkpoint records")
    evidence.update(
        {
            "status": status,
            "payload_scope": capabilities.get("payload_scope"),
            "rank_count_portability": rank_capability,
            "allowed_schemas": tuple(sorted(allowed_schemas)),
            "record_schemas": tuple(
                sorted(
                    {
                        str(getattr(record, "schema", ""))
                        for record in records.values()
                    }
                )
            ),
            "portable_records": portable_records,
            "nonportable_records": nonportable_records,
            "issues": tuple(issues),
        }
    )
    return not issues, evidence


def _constraint_balance_evidence(result) -> tuple[bool, dict[str, object]]:
    """Validate serialized constraint evidence without inventing tolerances."""

    metadata = getattr(result, "metadata", {})
    contract = metadata.get("constraint_balance_contract")
    inspected = contract is not None
    evidence: dict[str, object] = {
        "inspected": inspected,
        "issues": (),
    }
    if not inspected:
        return True, evidence
    issues = []
    if not isinstance(contract, Mapping) or contract.get("kind") != (
        "constraint_balance_contract"
    ):
        issues.append("constraint balance contract is missing or malformed")
        evidence["issues"] = tuple(issues)
        return False, evidence

    constraints = tuple(contract.get("constraints", ()))
    names = tuple(
        str(item.get("name", ""))
        for item in constraints
        if isinstance(item, Mapping)
    )
    if len(names) != len(constraints) or any(not name for name in names):
        issues.append("constraint records are malformed")
    if len(set(names)) != len(names):
        issues.append("constraint record names are not unique")

    force_gaps = tuple(contract.get("force_balance_gaps", ()))
    work_gaps = tuple(contract.get("work_balance_gaps", ()))
    force_available = bool(contract.get("force_balance_available"))
    work_available = bool(contract.get("work_balance_available"))
    if force_available != (not force_gaps):
        issues.append("force availability contradicts force gaps")
    if work_available != (not work_gaps):
        issues.append("work availability contradicts work gaps")

    contract_duals = tuple(contract.get("provider_duals", ()))
    contract_work = tuple(contract.get("provider_work", ()))
    serialized_duals = tuple(metadata.get("constraint_duals", ()))
    serialized_work = tuple(metadata.get("constraint_work_evidence", ()))
    if serialized_duals and serialized_duals != contract_duals:
        issues.append("serialized provider duals differ from the balance contract")
    if serialized_work and serialized_work != contract_work:
        issues.append("serialized provider work differs from the balance contract")

    duals = {
        str(item.get("constraint_name", "")): item
        for item in contract_duals
        if isinstance(item, Mapping)
    }
    work = {
        str(item.get("constraint_name", "")): item
        for item in contract_work
        if isinstance(item, Mapping)
    }
    if len(duals) != len(contract_duals) or "" in duals:
        issues.append("provider dual records are malformed or duplicated")
    if len(work) != len(contract_work) or "" in work:
        issues.append("provider work records are malformed or duplicated")
    if set(duals).difference(names) or set(work).difference(names):
        issues.append("provider evidence names undeclared constraints")

    for item in constraints:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", ""))
        dual = duals.get(name)
        path_work = work.get(name)
        if (
            item.get("reaction_evidence") == "provider_dual_required"
            and name not in force_gaps
            and not (isinstance(dual, Mapping) and bool(dual.get("force_complete")))
        ):
            issues.append(f"constraint {name!r} lacks complete force evidence")
        if item.get("work_evidence") == "provider_dual_path_required" and (
            name not in work_gaps
        ):
            complete_path = bool(
                isinstance(path_work, Mapping) and path_work.get("complete")
            )
            complete_endpoint = bool(
                isinstance(dual, Mapping) and dual.get("work_complete")
            )
            if not (complete_path or complete_endpoint):
                issues.append(f"constraint {name!r} lacks complete work evidence")

    static_equilibrium = metadata.get("static_equilibrium")
    if (
        force_available
        and isinstance(static_equilibrium, Mapping)
        and static_equilibrium.get("status") == "unavailable"
    ):
        issues.append("force contract is complete but equilibrium is unavailable")
    static_work = metadata.get("static_work")
    if (
        work_available
        and isinstance(static_work, Mapping)
        and static_work.get("status") == "unavailable"
    ):
        issues.append("work contract is complete but work balance is unavailable")

    evidence.update(
        {
            "constraint_count": len(constraints),
            "provider_dual_count": len(contract_duals),
            "provider_work_count": len(contract_work),
            "force_balance_available": force_available,
            "work_balance_available": work_available,
            "force_balance_gaps": force_gaps,
            "work_balance_gaps": work_gaps,
            "issues": tuple(issues),
        }
    )
    return not issues, evidence


def _runtime_claim(
    name: str,
    passed: bool,
    *,
    observable: str,
    actual,
    expected,
    criterion: str,
) -> VerificationClaim:
    return VerificationClaim(
        name=name,
        observable=observable,
        reference="AgentFEM deterministic runtime integrity contract",
        status="passed" if passed else "failed",
        criterion=criterion,
        kind="runtime",
        actual=actual,
        expected=expected,
        message=(
            "The runtime integrity check passed."
            if passed
            else "The runtime integrity check failed."
        ),
    )


def _finite_live_fields(fields: Mapping[str, object]) -> tuple[bool, dict[str, object]]:
    inspected = []
    nonfinite = []
    for name, record in fields.items():
        selected = getattr(record, "field", None)
        if selected is None:
            continue
        selected = getattr(selected, "value", selected)
        vector = getattr(selected, "x", None)
        values = getattr(vector, "array", None)
        if values is None:
            continue
        array = np.asarray(values)
        space = getattr(selected, "function_space", None)
        dofmap = getattr(space, "dofmap", None)
        index_map = getattr(dofmap, "index_map", None)
        block_size = int(getattr(dofmap, "index_map_bs", 1))
        if index_map is not None:
            array = array[: int(index_map.size_local) * block_size]
        local_finite = bool(np.all(np.isfinite(array)))
        comm = getattr(getattr(space, "mesh", None), "comm", None)
        if comm is not None and getattr(comm, "size", 1) > 1:
            from mpi4py import MPI

            local_finite = bool(comm.allreduce(local_finite, op=MPI.LAND))
        inspected.append(str(name))
        if not local_finite:
            nonfinite.append(str(name))
    return not nonfinite, {
        "inspected": tuple(inspected),
        "nonfinite": tuple(nonfinite),
    }


def _artifact_exists(path) -> bool:
    from pathlib import Path

    return Path(path).exists()


def _infer_converged(result) -> bool:
    existing = getattr(result, "verification", None)
    if isinstance(existing, VerificationReport) and existing.converged:
        return True
    metadata = getattr(result, "metadata", {})
    decisions = []

    def visit(value):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key in {"converged", "completed_step"} and isinstance(
                    item, (bool, np.bool_)
                ):
                    decisions.append(bool(item))
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)

    visit(metadata)
    execution = metadata.get("execution") if isinstance(metadata, Mapping) else None
    if isinstance(execution, Mapping):
        kinds = tuple(
            item.get("kind")
            for item in execution.get("events", ())
            if isinstance(item, Mapping)
        )
        if "step_failed" in kinds:
            return False
        if any(kind in kinds for kind in ("step_completed", "transient_completed")):
            return True
    return bool(decisions) and all(decisions)


def _unique_claims(claims: Iterable[VerificationClaim]) -> tuple[VerificationClaim, ...]:
    selected = {}
    for claim in claims:
        if not isinstance(claim, VerificationClaim):
            raise TypeError("Scientific claims must be VerificationClaim objects.")
        if claim.name in selected and selected[claim.name].as_dict() != claim.as_dict():
            raise ValueError(f"Conflicting verification claims named {claim.name!r}; use distinct names.")
        selected[claim.name] = claim
    return tuple(selected.values())


def convergence_study(
    name: str,
    observable: str,
    samples: Iterable[ConvergenceSample],
    *,
    discretization: str = "mesh",
) -> ConvergenceStudy:
    return ConvergenceStudy(
        name=name,
        observable=observable,
        samples=tuple(samples),
        discretization=discretization,
    )


__all__ = [
    "ClaimKind",
    "ClaimStatus",
    "ConvergenceSample",
    "ConvergenceStudy",
    "QualityPolicy",
    "QualityPreset",
    "ReferenceScope",
    "TrustLevel",
    "VerificationClaim",
    "VerificationReport",
    "assess",
    "convergence_study",
    "history_errors",
    "report",
    "quality_policy",
    "trust_rank",
]
