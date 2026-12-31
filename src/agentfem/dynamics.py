# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable modal, frequency-response, and vibration-signal tools.

Modal and signal tools accept arrays and structured results. Weak-form
extensions accept model fields or a modal step, leaving geometry, material
properties, load history and validation targets with the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from operator import index as integer_index
from typing import Mapping, Sequence

import numpy as np

from ._component_modes import ModalComponent, solve_component_modes
from ._dynamics_flow import AxialFlowSpectrum, axial_flow_spectrum
from ._dynamics_generalized import GeneralizedHistory, UnilateralStop, generalized_response
from ._dynamics_acoustic import (
    CylindricalShell, FourierAnnulus, WetModes, condense_massless_structure, cylindrical_shell_modes,
    fourier_pressure_operators,
)
from ._modal_search import search_modes
from ._dynamics_reduction import (
    ProjectedBuckling, at_station, nodal_projection, projected_buckling, rigid_displacement,
)

from ._modal import (
    EigenvalueCluster,
    ModalBasisComparison,
    ModalClusterComparison,
    cluster_eigenvalues,
    cluster_summaries,
    compare_modal_bases,
    selected_clusters_are_complete,
)


@dataclass(frozen=True)
class ModalSolveInfo:
    """Convergence, operator and eigenspace evidence for one FEM solve."""

    converged_eigenpairs: int
    requested_modes: int
    accepted_modes: int
    constrained_dofs: int
    free_dofs: int
    residual_norms: tuple[float, ...]
    eigensolver: str
    target_frequency: float | None = None
    mass_orthogonality_error: float = float("nan")
    stiffness_diagonalization_error: float = float("nan")
    orthogonality_tolerance: float = 1.0e-7
    residual_tolerance: float = 1.0e-7
    orientation_anchor_dofs: tuple[int, ...] = ()
    operator_symmetry_relative_tolerance: float = float("nan")
    stiffness_symmetry_absolute_tolerance: float = float("nan")
    mass_symmetry_absolute_tolerance: float = float("nan")
    stiffness_symmetric: bool = False
    mass_symmetric: bool = False
    cluster_relative_tolerance: float = float("nan")
    eigenvalue_clusters: tuple[dict[str, object], ...] = ()
    selected_clusters_complete: bool = True

    @property
    def converged(self) -> bool:
        errors = (
            self.mass_orthogonality_error,
            self.stiffness_diagonalization_error,
        )
        residuals = np.asarray(self.residual_norms, dtype=float)
        return bool(
            self.accepted_modes >= self.requested_modes
            and residuals.size == self.accepted_modes
            and np.all(np.isfinite(residuals))
            and np.all(residuals <= self.residual_tolerance)
            and all(np.isfinite(value) for value in errors)
            and all(value <= self.orthogonality_tolerance for value in errors)
            and self.stiffness_symmetric
            and self.mass_symmetric
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "converged": self.converged,
            "converged_eigenpairs": self.converged_eigenpairs,
            "requested_modes": self.requested_modes,
            "accepted_modes": self.accepted_modes,
            "constrained_dofs": self.constrained_dofs,
            "free_dofs": self.free_dofs,
            "residual_norms": self.residual_norms,
            "eigensolver": self.eigensolver,
            "target_frequency": self.target_frequency,
            "mass_orthogonality_error": self.mass_orthogonality_error,
            "stiffness_diagonalization_error": self.stiffness_diagonalization_error,
            "orthogonality_tolerance": self.orthogonality_tolerance,
            "residual_tolerance": self.residual_tolerance,
            "orientation_convention": "largest_global_component_positive",
            "orientation_anchor_dofs": self.orientation_anchor_dofs,
            "operator_symmetry_relative_tolerance": (
                self.operator_symmetry_relative_tolerance
            ),
            "stiffness_symmetry_absolute_tolerance": (
                self.stiffness_symmetry_absolute_tolerance
            ),
            "mass_symmetry_absolute_tolerance": (
                self.mass_symmetry_absolute_tolerance
            ),
            "stiffness_symmetric": self.stiffness_symmetric,
            "mass_symmetric": self.mass_symmetric,
            "cluster_relative_tolerance": self.cluster_relative_tolerance,
            "eigenvalue_clusters": self.eigenvalue_clusters,
            "selected_clusters_complete": self.selected_clusters_complete,
            "repeated_modes_compare_as": "invariant_subspace",
        }


def _one_dimensional(values, *, name: str, minimum: int = 1) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < minimum:
        raise ValueError(
            f"{name} must be a one-dimensional array with at least {minimum} values."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _positive_integer(value, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        selected = integer_index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if selected <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(selected)


def _orient_dense_modes(vectors: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Apply the same largest-component-positive convention as the FEM Step."""

    selected = np.asarray(vectors, dtype=float).copy()
    anchors = []
    for column in range(selected.shape[1]):
        values = selected[:, column]
        maximum = float(np.max(np.abs(values)))
        if not np.isfinite(maximum) or maximum <= 0.0:
            raise ValueError("Dense modal eigenvector has no finite nonzero component.")
        tied = np.flatnonzero(
            np.abs(values) >= maximum * (1.0 - 64.0 * np.finfo(float).eps)
        )
        anchor = int(tied[0])
        if values[anchor] < 0.0:
            selected[:, column] *= -1.0
        anchors.append(anchor)
    return selected, tuple(anchors)


def _uniform_spacing(coordinate, *, name: str) -> tuple[np.ndarray, float]:
    values = _one_dimensional(coordinate, name=name, minimum=2)
    differences = np.diff(values)
    if np.any(differences <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    spacing = float(np.mean(differences))
    if not np.allclose(differences, spacing, rtol=1.0e-7, atol=1.0e-14):
        raise ValueError(f"{name} must be uniformly sampled for FFT processing.")
    return values, spacing


def _history_arrays(value, *, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the abscissa and scalar values of a HistoryResult-like object."""

    if not hasattr(value, "abscissa") or not hasattr(value, "values"):
        raise TypeError(f"{name} must provide abscissa and values.")
    coordinate = _one_dimensional(value.abscissa, name=f"{name}.abscissa", minimum=2)
    samples = _one_dimensional(value.values, name=f"{name}.values", minimum=2)
    if coordinate.size != samples.size:
        raise ValueError(f"{name}.abscissa and {name}.values must have equal length.")
    return coordinate, samples


def _window(name: str | None, size: int) -> np.ndarray:
    selected = "none" if name is None else str(name).strip().lower().replace("-", "_")
    if selected in {"none", "rectangular", "boxcar"}:
        return np.ones(size, dtype=float)
    if selected in {"hann", "hanning"}:
        return np.hanning(size)
    if selected == "hamming":
        return np.hamming(size)
    if selected == "blackman":
        return np.blackman(size)
    raise ValueError("window must be 'none', 'hann', 'hamming', or 'blackman'.")


@dataclass(frozen=True)
class SignalSpectrum:
    """One-sided spectrum of a uniformly sampled real signal."""

    frequency: np.ndarray
    values: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    window: str
    sample_spacing: float

    def __post_init__(self) -> None:
        frequency = _one_dimensional(self.frequency, name="frequency")
        values = np.asarray(self.values, dtype=complex)
        amplitude = _one_dimensional(self.amplitude, name="amplitude")
        phase = _one_dimensional(self.phase, name="phase")
        if values.ndim != 1 or not (
            frequency.size == values.size == amplitude.size == phase.size
        ):
            raise ValueError(
                "Spectrum arrays must have one common one-dimensional shape."
            )
        if not np.isfinite(self.sample_spacing) or self.sample_spacing <= 0.0:
            raise ValueError("sample_spacing must be finite and positive.")
        object.__setattr__(self, "frequency", frequency.copy())
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "amplitude", amplitude.copy())
        object.__setattr__(self, "phase", phase.copy())

    @property
    def dominant_frequency(self) -> float:
        """Return the strongest non-zero frequency bin."""

        if self.frequency.size < 2:
            return 0.0
        return float(self.frequency[1 + np.argmax(self.amplitude[1:])])

    def to_result(self, *, name: str = "signal_spectrum", unit: str | None = None):
        """Return a :class:`SimulationResult` retaining the frequency axis."""

        from .results import SimulationResult

        result = SimulationResult(name=name)
        result.add_histories(
            self.frequency,
            {
                "amplitude": self.amplitude,
                "phase": self.phase,
                "real": self.values.real,
                "imaginary": self.values.imag,
            },
            units={"amplitude": unit, "phase": "rad", "real": unit, "imaginary": unit},
            abscissa_name="frequency",
            abscissa_unit="Hz",
        )
        result.add_quantity("dominant_frequency", self.dominant_frequency, unit="Hz")
        result.metadata["signal_processing"] = {
            "method": "one_sided_rfft",
            "window": self.window,
            "sample_spacing": self.sample_spacing,
        }
        return result


@dataclass(frozen=True)
class FrequencyResponse:
    """Complex frequency-response function with inspectable coherence mask."""

    frequency: np.ndarray
    response: np.ndarray
    valid: np.ndarray
    estimator: str = "spectral_ratio"

    def __post_init__(self) -> None:
        frequency = _one_dimensional(self.frequency, name="frequency")
        response = np.asarray(self.response, dtype=complex)
        valid = np.asarray(self.valid, dtype=bool)
        if response.ndim != 1 or valid.ndim != 1:
            raise ValueError("response and valid must be one-dimensional.")
        if not (frequency.size == response.size == valid.size):
            raise ValueError("Frequency-response arrays must have a common shape.")
        if not np.all(np.isfinite(response[valid])):
            raise ValueError("Valid frequency-response bins must be finite.")
        object.__setattr__(self, "frequency", frequency.copy())
        object.__setattr__(self, "response", response.copy())
        object.__setattr__(self, "valid", valid.copy())

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.response)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.response)

    def to_result(self, *, name: str = "frequency_response", unit: str | None = None):
        from .results import SimulationResult

        result = SimulationResult(name=name)
        frequency = self.frequency[self.valid]
        response = self.response[self.valid]
        result.add_histories(
            frequency,
            {
                "amplitude": np.abs(response),
                "phase": np.angle(response),
                "real": response.real,
                "imaginary": response.imag,
            },
            units={"amplitude": unit, "phase": "rad", "real": unit, "imaginary": unit},
            abscissa_name="frequency",
            abscissa_unit="Hz",
        )
        result.metadata["frequency_response"] = {
            "estimator": self.estimator,
            "valid_bins": int(np.count_nonzero(self.valid)),
            "total_bins": int(self.valid.size),
        }
        return result


@dataclass(frozen=True)
class DampingEstimate:
    """Free-decay damping estimate from same-sign displacement peaks."""

    logarithmic_decrement: float
    damping_ratio: float
    quality_factor: float
    peak_indices: np.ndarray

    def as_dict(self) -> dict[str, object]:
        return {
            "logarithmic_decrement": self.logarithmic_decrement,
            "damping_ratio": self.damping_ratio,
            "quality_factor": self.quality_factor,
            "peak_indices": np.asarray(self.peak_indices, dtype=int).tolist(),
        }


@dataclass(frozen=True)
class ModalBasis:
    """Mass-normalized modes and their natural frequencies."""

    eigenvalues: np.ndarray
    modes: np.ndarray
    residual_norms: np.ndarray | None = None
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        eigenvalues = _one_dimensional(self.eigenvalues, name="eigenvalues")
        modes = np.asarray(self.modes, dtype=float)
        if modes.ndim != 2 or modes.shape[1] != eigenvalues.size:
            raise ValueError("modes must have shape (dofs, number_of_eigenvalues).")
        if not np.all(np.isfinite(modes)):
            raise ValueError("modes must contain only finite values.")
        if np.any(eigenvalues <= 0.0):
            raise ValueError(
                "Modal eigenvalues must be positive after rigid-mode filtering."
            )
        if np.any(np.diff(eigenvalues) < 0.0):
            raise ValueError("Modal eigenvalues must be sorted in nondecreasing order.")
        residuals = (
            np.full(eigenvalues.size, np.nan)
            if self.residual_norms is None
            else _one_dimensional(self.residual_norms, name="residual_norms")
        )
        if residuals.size != eigenvalues.size:
            raise ValueError("residual_norms must match eigenvalues.")
        object.__setattr__(self, "eigenvalues", eigenvalues.copy())
        object.__setattr__(self, "modes", modes.copy())
        object.__setattr__(self, "residual_norms", residuals.copy())
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def angular_frequencies(self) -> np.ndarray:
        return np.sqrt(self.eigenvalues)

    @property
    def frequencies(self) -> np.ndarray:
        return self.angular_frequencies / (2.0 * pi)

    @property
    def mode_count(self) -> int:
        return int(self.eigenvalues.size)

    def nodal_values(self, field):
        """Copy coordinates and mode shapes in (node, component, mode) order.

        Use the original serial field of a full-space search or a nodal
        subfield such as shell.displacement. A basis stores no mesh identity:
        the caller must supply the matching DOF layout. No normalization,
        sign alignment or sorting is applied.
        """
        from ._nodal_layout import nodal_arrays

        return nodal_arrays(field, modes=self.modes)

    def clusters(
        self,
        *,
        relative_tolerance: float = 1.0e-6,
    ) -> tuple[EigenvalueCluster, ...]:
        """Return singleton and repeated eigenspectrum clusters."""

        return cluster_eigenvalues(
            self.eigenvalues,
            relative_tolerance=relative_tolerance,
        )

    def compare(
        self,
        candidate: "ModalBasis",
        *,
        metric=None,
        cluster_tolerance: float = 1.0e-6,
        eigenvalue_tolerance: float = 1.0e-5,
        subspace_tolerance: float = 1.0e-4,
    ) -> ModalBasisComparison:
        """Compare another basis using invariant subspaces for repeated modes."""

        if not isinstance(candidate, ModalBasis):
            raise TypeError("candidate must be a ModalBasis.")
        return compare_modal_bases(
            self.eigenvalues,
            self.modes,
            candidate.eigenvalues,
            candidate.modes,
            metric=metric,
            cluster_tolerance=cluster_tolerance,
            eigenvalue_tolerance=eigenvalue_tolerance,
            subspace_tolerance=subspace_tolerance,
        )

    def to_result(self, *, name: str = "modal_analysis"):
        from .results import SimulationResult

        result = SimulationResult(name=name)
        quantities = {
            "eigenvalues": self.eigenvalues,
            "angular_frequencies": self.angular_frequencies,
            "frequencies": self.frequencies,
        }
        if np.all(np.isfinite(self.residual_norms)):
            quantities["residual_norms"] = self.residual_norms
        result.add_quantities(
            quantities,
            units={
                "eigenvalues": "rad^2/s^2",
                "angular_frequencies": "rad/s",
                "frequencies": "Hz",
            },
            kind="modal",
        )
        result.metadata["modal_basis"] = {
            "mode_count": self.mode_count,
            "residual_norms_available": bool(np.all(np.isfinite(self.residual_norms))),
            **dict(self.metadata or {}),
        }
        return result


def spectrum(
    time,
    signal=None,
    *,
    window: str | None = "hann",
    remove_mean: bool = True,
) -> SignalSpectrum:
    """Compute a correctly scaled one-sided FFT for a real signal.

    A scalar :class:`~agentfem.results.HistoryResult` may be supplied directly,
    or ``time`` and ``signal`` may be passed as separate arrays.
    """

    if signal is None:
        time, signal = _history_arrays(time, name="history")
    _, dt = _uniform_spacing(time, name="time")
    values = _one_dimensional(signal, name="signal", minimum=2)
    if values.size != np.asarray(time).size:
        raise ValueError("time and signal must have equal length.")
    processed = values - np.mean(values) if remove_mean else values.copy()
    weights = _window(window, processed.size)
    coherent_gain = float(np.mean(weights))
    if coherent_gain <= 0.0:
        raise ValueError("Selected FFT window has zero coherent gain.")
    transformed = np.fft.rfft(processed * weights) / (processed.size * coherent_gain)
    amplitude = np.abs(transformed)
    if processed.size > 1:
        upper = -1 if processed.size % 2 == 0 else None
        amplitude[1:upper] *= 2.0
    return SignalSpectrum(
        frequency=np.fft.rfftfreq(processed.size, dt),
        values=transformed,
        amplitude=amplitude,
        phase=np.angle(transformed),
        window="none" if window is None else str(window),
        sample_spacing=dt,
    )


def frequency_response(
    time,
    excitation,
    response=None,
    *,
    window: str | None = "hann",
    minimum_input_ratio: float = 1.0e-10,
) -> FrequencyResponse:
    """Estimate an FRF from synchronous input and output time histories.

    Bins with negligible input amplitude are explicitly marked invalid instead
    of silently producing very large ratios.
    """

    if not np.isfinite(minimum_input_ratio) or minimum_input_ratio < 0.0:
        raise ValueError("minimum_input_ratio must be finite and nonnegative.")

    if response is None:
        input_time, input_values = _history_arrays(time, name="excitation_history")
        output_time, output_values = _history_arrays(
            excitation,
            name="response_history",
        )
        if not np.array_equal(input_time, output_time):
            raise ValueError(
                "Excitation and response histories must share one time axis."
            )
        time, excitation, response = input_time, input_values, output_values
    input_spectrum = spectrum(time, excitation, window=window)
    output_spectrum = spectrum(time, response, window=window)
    scale = float(np.max(np.abs(input_spectrum.values)))
    threshold = max(np.finfo(float).eps, minimum_input_ratio * scale)
    valid = np.abs(input_spectrum.values) > threshold
    if not np.any(valid):
        raise ValueError(
            "Frequency response requires at least one observable excitation bin."
        )
    ratio = np.full(input_spectrum.values.shape, np.nan + 1j * np.nan)
    ratio[valid] = output_spectrum.values[valid] / input_spectrum.values[valid]
    return FrequencyResponse(input_spectrum.frequency, ratio, valid)


def damping_from_free_decay(
    signal, *, peak_indices: Sequence[int] | None = None
) -> DampingEstimate:
    """Estimate damping from positive peaks of an underdamped free decay."""

    if hasattr(signal, "abscissa") and hasattr(signal, "values"):
        _, signal = _history_arrays(signal, name="history")
    values = _one_dimensional(signal, name="signal", minimum=3)
    if peak_indices is None:
        candidates = (
            np.flatnonzero(
                (values[1:-1] > values[:-2])
                & (values[1:-1] >= values[2:])
                & (values[1:-1] > 0.0)
            )
            + 1
        )
    else:
        candidates = np.asarray(peak_indices, dtype=int)
    if candidates.ndim != 1 or candidates.size < 2:
        raise ValueError("At least two positive free-decay peaks are required.")
    if np.any(candidates < 0) or np.any(candidates >= values.size):
        raise ValueError("peak_indices must lie within the signal.")
    peaks = values[candidates]
    if np.any(peaks <= 0.0) or np.any(np.diff(candidates) <= 0):
        raise ValueError("peak_indices must identify ordered positive peaks.")
    decrements = np.log(peaks[:-1] / peaks[1:])
    decrement = float(np.mean(decrements))
    if decrement <= 0.0:
        raise ValueError("Peak amplitudes must decay monotonically on average.")
    ratio = decrement / np.sqrt((2.0 * pi) ** 2 + decrement**2)
    return DampingEstimate(
        logarithmic_decrement=decrement,
        damping_ratio=float(ratio),
        quality_factor=float(1.0 / (2.0 * ratio)),
        peak_indices=candidates,
    )


def transverse_bar_residual(displacement, *, axial_rigidity, initial_axial=None):
    """Transverse force of an axially restrained bar on a 1-D reference mesh.

    The axial preload is transferred as EA times the axial strain at each
    point, not as a change in reference geometry. A copy freezes that stage.
    """
    import ufl
    from . import fields, operators

    u = fields.unwrap(displacement)
    space = u.function_space
    if (space.mesh.geometry.dim != 1 or u.ufl_shape
            or not np.isfinite(axial_rigidity) or axial_rigidity <= 0):
        raise ValueError("Use a scalar field on a 1-D bar and positive axial rigidity.")
    prestrain = 0.
    if initial_axial is not None:
        initial = fields.unwrap(initial_axial)
        if initial.function_space.mesh is not space.mesh or initial.ufl_shape:
            raise ValueError("Initial axial displacement must be scalar on the same mesh.")
        prestrain = initial.copy().dx(0)
    slope = u.dx(0)
    stretch = ufl.sqrt(1.+slope**2)
    tension = axial_rigidity*(prestrain+stretch-1.)
    work = tension*slope/stretch*ufl.TestFunction(space).dx(0)*ufl.dx
    return operators.from_ufl(work, name="transverse_bar", role="residual")


def _dense_eigh(stiffness, mass):
    try:
        from scipy.linalg import eigh

        return eigh(stiffness, mass, check_finite=True)
    except ImportError:
        chol = np.linalg.cholesky(mass)
        transformed = np.linalg.solve(chol, stiffness)
        transformed = np.linalg.solve(chol, transformed.T).T
        eigenvalues, reduced = np.linalg.eigh(transformed)
        return eigenvalues, np.linalg.solve(chol.T, reduced)


def _positive_modes(stiffness, eigenvalues, vectors):
    """Reject rigid modes without imposing a global energy floor."""
    # Compare each modal energy with its own cancellation scale. A stiff,
    # unrelated degree of freedom must not erase a soft positive mode.
    positive = eigenvalues > 0
    small = positive & (eigenvalues <= np.max(np.abs(eigenvalues)) * 1.0e-12)
    if np.any(small):
        amplitudes = np.abs(vectors[:, small])
        scale = np.sum(amplitudes * (np.abs(stiffness) @ amplitudes), axis=0)
        positive[small] = eigenvalues[small] > scale * 1.0e-12
    return positive


def _recover_positive_pencil(stiffness, mass, selected):
    """Recover poorly resolved roots by swapping two positive definite forms."""
    # eigh requires a Cholesky factorization of the second argument. A
    # numerically positive null mode alone does not establish definiteness.
    try:
        inverse, basis = _dense_eigh(mass, stiffness)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cannot recover the residual with a singular or indefinite pencil.") from exc
    if not np.all(np.isfinite(inverse) & (inverse > 0)):
        raise ValueError("Expected finite positive reciprocal eigenvalues.")
    spectrum = 1. / inverse[::-1]
    vectors = basis[:, ::-1][:, selected] * np.sqrt(spectrum[selected])
    gram = vectors.T @ mass @ vectors
    if not np.allclose(gram, np.eye(len(gram)), rtol=0, atol=ModalSolveInfo.residual_tolerance):
        raise ValueError("Reciprocal modes are not mass orthonormal.")
    return spectrum, vectors


def solve_dense_modes(stiffness, mass, *, modes: int | None = None) -> ModalBasis:
    """Solve a small dense symmetric generalized eigenproblem.

    This deterministic reference is intended for reduced models and unit
    tests. Distributed finite-element modes use the SLEPc-backed modal Step.
    """

    from ._modal import _checked_residuals, _relative_residuals, _symmetric

    if np.iscomplexobj(stiffness) or np.iscomplexobj(mass):
        raise ValueError("Dense modal reference requires real stiffness and mass.")
    stiffness = np.asarray(stiffness, dtype=float)
    mass = np.asarray(mass, dtype=float)
    if stiffness.ndim != 2 or not stiffness.size or stiffness.shape[0] != stiffness.shape[1]:
        raise ValueError("stiffness must be a square matrix.")
    if mass.shape != stiffness.shape:
        raise ValueError("mass must match stiffness shape.")
    if not np.all(np.isfinite(stiffness)) or not np.all(np.isfinite(mass)):
        raise ValueError("stiffness and mass must contain only finite values.")
    if not _symmetric(stiffness) or not _symmetric(mass):
        raise ValueError("Dense modal reference requires symmetric stiffness and mass.")
    eigenvalues, vectors = _dense_eigh(stiffness, mass)
    positive = _positive_modes(stiffness, eigenvalues, vectors)
    eigenvalues = eigenvalues[positive]
    vectors = vectors[:, positive]
    cluster_tolerance = 1.0e-8
    selection_complete = True
    if modes is not None:
        selected_modes = _positive_integer(modes, name="modes")
        if selected_modes > eigenvalues.size:
            raise ValueError(
                f"Dense modal solve found {eigenvalues.size} positive modes but "
                f"requests {selected_modes}."
            )
        selection_complete = selected_clusters_are_complete(
            eigenvalues,
            range(selected_modes),
            relative_tolerance=cluster_tolerance,
        )
        eigenvalues = eigenvalues[:selected_modes]
        vectors = vectors[:, :selected_modes]
    limit = ModalSolveInfo.residual_tolerance
    raw = _relative_residuals(stiffness @ vectors, (mass @ vectors) * eigenvalues)
    reciprocal = bool(positive.all() and np.isfinite(raw).all() and np.any(raw > limit))
    if reciprocal:
        # An SPD pencil has the same eigenvectors in reverse order for M x = μ K x.
        # Its largest roots resolve low bending modes hidden by very stiff modes.
        # Never use the reciprocal problem to drop rigid or negative modes.
        spectrum, vectors = _recover_positive_pencil(stiffness, mass, slice(len(eigenvalues)))
        selection_complete = selected_clusters_are_complete(
            spectrum, range(len(eigenvalues)), relative_tolerance=cluster_tolerance
        )
        eigenvalues = spectrum[:len(eigenvalues)]
    vectors, anchors = _orient_dense_modes(vectors)
    residuals = _checked_residuals(stiffness @ vectors, (mass @ vectors) * eigenvalues, limit=limit)
    return ModalBasis(
        eigenvalues,
        vectors,
        residuals,
        {
            "solver": "dense_reference",
            "reciprocal_pencil": reciprocal,
            "initial_max_residual": float(raw.max(initial=0.)),
            "residual_definition": "relative_backward_error",
            "orientation_convention": "largest_component_positive",
            "orientation_anchor_dofs": anchors,
            "cluster_relative_tolerance": cluster_tolerance,
            "eigenvalue_clusters": cluster_summaries(
                eigenvalues,
                relative_tolerance=cluster_tolerance,
            ),
            "selected_clusters_complete": selection_complete,
            "repeated_modes_compare_as": "invariant_subspace",
        },
    )


@dataclass(frozen=True)
class ModalLoad:
    """A mass-orthonormal interval basis and the generalized forces Phi.T @ F."""

    basis: ModalBasis
    force: np.ndarray

    def __post_init__(self):
        if not isinstance(self.basis, ModalBasis) or np.iscomplexobj(self.force):
            raise ValueError("Require a real modal basis and force.")
        force = _one_dimensional(self.force, name="modal force")
        if force.size != self.basis.mode_count:
            raise ValueError("Require one generalized force per mode.")
        object.__setattr__(self, "force", force.copy())

    def response(self, *, amplitude, dt, steps, method):
        """Return physical displacements (time, DOF) for a scalar amplitude(t)."""
        if not callable(amplitude):
            raise ValueError("Supply an amplitude(t) callable.")

        def applied(t):
            scale = amplitude(t)
            if np.ndim(scale) or np.asarray(scale).dtype.kind not in "iuf" or not np.isfinite(scale):
                raise ValueError("amplitude(t) must give a finite scalar.")
            return scale * self.force

        history = generalized_response(
            mass=np.ones(self.basis.mode_count), stiffness=self.basis.eigenvalues,
            force=applied, dt=dt, steps=steps, method=method,
        )
        return history.displacement @ self.basis.modes.T


def project_modal_load(step, load, *, frequencies_hz, max_free_dofs=2048) -> ModalLoad:
    """Project a fixed spatial force on all supported modes in (low, high] Hz.

    Use a serial modal step with the expected count, and an integrated
    rank-one load operator on that step's space. The independent interval
    search rejects incomplete bands. The load is sampled once at projection.
    """
    from .backends import _dual

    args = load.expression.arguments()
    V = getattr(step.target, "value", step.target).function_space
    if load.role != "vector" or len(args) != 1 or args[0].ufl_function_space() != V:
        raise ValueError("Expected a vector load on the modal step's space.")
    basis = search_modes(step, method="interval", frequencies_hz=frequencies_hz,
                         max_free_dofs=max_free_dofs)
    vector = load.assemble_vector()
    try:
        force = basis.modes.T @ _dual.owned(vector)
    finally:
        _dual.release(vector)
    return ModalLoad(basis, force)


def modal_frequency_response(
    basis: ModalBasis,
    frequencies,
    modal_force,
    *,
    damping_ratio=0.0,
) -> np.ndarray:
    """Return modal coordinates for harmonic forcing by modal superposition."""

    frequency = _one_dimensional(frequencies, name="frequencies")
    force = _one_dimensional(modal_force, name="modal_force")
    if force.size != basis.mode_count:
        raise ValueError("modal_force must provide one value per mode.")
    damping = np.broadcast_to(np.asarray(damping_ratio, dtype=float), force.shape)
    if not np.all(np.isfinite(damping)) or np.any(damping < 0.0):
        raise ValueError("damping_ratio must be finite and nonnegative.")
    if np.any(frequency < 0.0):
        raise ValueError("frequencies must be nonnegative.")
    omega = 2.0 * pi * frequency[:, None]
    natural = basis.angular_frequencies[None, :]
    denominator = natural**2 - omega**2 + 2j * damping[None, :] * natural * omega
    scale = np.maximum(natural**2 + omega**2, np.finfo(float).tiny)
    if np.any(np.abs(denominator) <= np.finfo(float).eps * scale):
        raise ValueError(
            "Undamped modal response is singular at a requested natural frequency."
        )
    return force[None, :] / denominator


__all__ = [
    "ProjectedBuckling",
    "at_station",
    "nodal_projection",
    "projected_buckling",
    "rigid_displacement",
    "GeneralizedHistory",
    "UnilateralStop",
    "generalized_response",
    "ModalLoad",
    "project_modal_load",
    "AxialFlowSpectrum",
    "axial_flow_spectrum",
    "CylindricalShell",
    "FourierAnnulus",
    "WetModes",
    "condense_massless_structure",
    "cylindrical_shell_modes",
    "fourier_pressure_operators",
    "transverse_bar_residual",
    "DampingEstimate",
    "EigenvalueCluster",
    "FrequencyResponse",
    "ModalBasis",
    "ModalComponent",
    "solve_component_modes",
    "search_modes",
    "ModalBasisComparison",
    "ModalClusterComparison",
    "ModalSolveInfo",
    "SignalSpectrum",
    "damping_from_free_decay",
    "frequency_response",
    "modal_frequency_response",
    "compare_modal_bases",
    "solve_dense_modes",
    "spectrum",
]
