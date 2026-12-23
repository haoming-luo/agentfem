# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Scientific-learning contracts and compatibility entry points.

``learning`` is the public umbrella for simulation-to-learning workflows.
Exact concepts remain explicit: surrogates approximate declared mappings,
neural operators learn function-to-function maps, and neural-field solvers
optimize one physical field problem. The established ``surrogates`` module
remains available for existing workflows.
"""

from typing import TYPE_CHECKING

from ..surrogates import (
    AffineCoordinateMap,
    BoxApplicabilityDomain,
    FieldEncoding,
    GuardedSurrogate,
    NeuralOperatorSpec,
    ObservationGrid,
    OutOfDomainError,
    PINNSpec,
    PINNTrainingRecord,
    PODRidgeSurrogate,
    Prediction,
    PhysicsCondition,
    PhysicsResidual,
    QuantityMetrics,
    RidgeSurrogate,
    SurrogateValidationReport,
    SurrogateTrainingRun,
    TorchMLPSurrogate,
    TorchPINNAdapter,
    TrainedPODRidge,
    TrainedRidge,
    TrainedTorchMLP,
    regular_grid,
    train,
    validate_predictions,
)
from .prediction import predict_fields, scale_linear_response
from .fields import FieldBoundsError, FieldPredictor, FieldSignature
from .nodal import nodal_output
from .evaluation import evaluate_fields
from ._field_gate import field_review_summary
from .routing import FieldDecision, SolveBudget, route_fields
from .decision_audit import audit_field_decisions
from .field_run import field_run_summary
from .reviews import FieldReviews
from .releases import ModelReleases
from .calibration import calibrate_field_errors, calibrated_peak_interval, threshold_clear
from .selection import sampled_field_errors, select_field_model
from .core import (
    ConditionSpec,
    IntegrationEvidence,
    IntegrationPlan,
    IntegrationRule,
    NeuralFieldSpec,
    NeuralRepresentation,
    ObjectiveTerm,
    SamplingPlan,
    TrainableParameter,
    integration_consistency_check,
)
from .execution import NeuralFieldExecutionRequest

if TYPE_CHECKING:
    from .constitutive import (
        LearnedConstitutiveMaterial,
        LearnedConstitutiveProvider,
        LearnedConstitutiveProviderError,
        LearnedConstitutiveSpec,
        learned_constitutive,
        learned_constitutive_providers,
        material as learned_material,
        record_learned_constitutive_evidence,
        register_learned_constitutive_provider,
        resolve_learned_constitutive_provider,
    )


def __getattr__(name):
    """Do not initialize a material backend or MPI on an offline review client."""
    if name == "constitutive" or name in __all__ and name not in globals():
        from importlib import import_module

        module = import_module(".constitutive", __name__)
        if name == "constitutive":
            return module
        value = getattr(module, "material" if name == "learned_material" else name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"constitutive"})


__all__ = [
    "select_field_model",
    "AffineCoordinateMap",
    "BoxApplicabilityDomain",
    "ConditionSpec",
    "FieldEncoding",
    "FieldBoundsError",
    "FieldPredictor",
    "FieldDecision",
    "FieldReviews",
    "ModelReleases",
    "SolveBudget",
    "route_fields",
    "audit_field_decisions",
    "field_run_summary",
    "FieldSignature",
    "nodal_output",
    "evaluate_fields",
    "field_review_summary",
    "GuardedSurrogate",
    "IntegrationEvidence",
    "IntegrationPlan",
    "IntegrationRule",
    "LearnedConstitutiveMaterial",
    "LearnedConstitutiveProvider",
    "LearnedConstitutiveProviderError",
    "LearnedConstitutiveSpec",
    "NeuralFieldSpec",
    "NeuralFieldExecutionRequest",
    "NeuralRepresentation",
    "NeuralOperatorSpec",
    "ObjectiveTerm",
    "ObservationGrid",
    "OutOfDomainError",
    "PINNSpec",
    "PINNTrainingRecord",
    "PODRidgeSurrogate",
    "Prediction",
    "predict_fields",
    "sampled_field_errors",
    "calibrate_field_errors",
    "calibrated_peak_interval",
    "threshold_clear",
    "scale_linear_response",
    "PhysicsCondition",
    "PhysicsResidual",
    "QuantityMetrics",
    "RidgeSurrogate",
    "SamplingPlan",
    "SurrogateTrainingRun",
    "SurrogateValidationReport",
    "TorchMLPSurrogate",
    "TorchPINNAdapter",
    "TrainableParameter",
    "TrainedPODRidge",
    "TrainedRidge",
    "TrainedTorchMLP",
    "regular_grid",
    "train",
    "validate_predictions",
    "integration_consistency_check",
    "learned_constitutive",
    "learned_constitutive_providers",
    "learned_material",
    "record_learned_constitutive_evidence",
    "register_learned_constitutive_provider",
    "resolve_learned_constitutive_provider",
]
