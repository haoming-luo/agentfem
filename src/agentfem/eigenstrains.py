# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Inspectable sources of stress-free strain.

Eigenstrain is a scientific input, not a load guessed from a field name.  A
source owns the kinematic offset; materials and regions remain model assets,
and the operator layer lowers their combination into equivalent virtual work.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import ufl

from . import fields as field_api


@dataclass(frozen=True)
class ThermalEigenstrain:
    """Isotropic free strain driven by an explicit temperature field."""

    temperature: object
    name: str = "thermal_eigenstrain"
    kind: str = "thermal"
    thermal_expansion: float | None = None
    reference_temperature: float | None = None

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("ThermalEigenstrain.name must not be empty.")
        if (self.thermal_expansion is None) != (self.reference_temperature is None):
            raise ValueError("Supply thermal_expansion and reference_temperature together.")
        if self.thermal_expansion is not None:
            if not isfinite(float(self.thermal_expansion)):
                raise ValueError("Thermal expansion must be finite.")
            if not isfinite(float(self.reference_temperature)) or self.reference_temperature <= 0:
                raise ValueError("Reference temperature must be positive in kelvin.")

    def strain(self, properties, *, dimension: int, study=None):
        """Return the visible in-model eigenstrain tensor."""

        from .constitutive import elasticity

        properties = getattr(properties, "material", properties)
        if self.thermal_expansion is not None:
            if hasattr(properties, "thermal_expansion"):
                raise ValueError("Thermal expansion is defined on both source and material.")
            properties = self
        _require_thermal_properties(properties)
        selected_dimension = 3 if _axisymmetric(study) else int(dimension)
        return elasticity.thermal_strain(
            self.temperature,
            properties,
            dimension=selected_dimension,
        )

    def equivalent_stress(self, properties, *, dimension: int, study=None):
        """Return positive ``C:E_eigen`` for the equivalent load operator."""

        from .constitutive import elasticity

        properties = getattr(properties, "material", properties)
        if self.thermal_expansion is not None:
            raise ValueError("Source-defined expansion uses a strain-driven material Step, not an equivalent load.")
        _require_thermal_properties(properties)
        return elasticity.thermal_expansion_stress(
            self.temperature,
            properties,
            study=study,
            dimension=dimension,
        )

    def constitutive_temperature(self):
        """Return the temperature used by temperature-dependent stiffness."""

        return self.temperature

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "eigenstrain_source",
            "source": self.kind,
            **({} if self.thermal_expansion is None else {
                "thermal_expansion": float(self.thermal_expansion),
                "reference_temperature": float(self.reference_temperature),
            }),
            "temperature_field": getattr(
                field_api.unwrap(self.temperature),
                "name",
                type(self.temperature).__name__,
            ),
        }

    def to_ir(self) -> dict[str, object]:
        return self.summary()


@dataclass(frozen=True)
class PrescribedEigenstrain:
    """Explicit stress-free strain tensor supplied by an expert workflow.

    This is the low-level escape hatch for cure shrinkage, transformation
    strain and prestrain.  Its tensor dimension is checked during lowering;
    no physical meaning is inferred from the field name.
    """

    value: object
    name: str = "prescribed_eigenstrain"
    source: str = "prescribed"

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("PrescribedEigenstrain.name must not be empty.")
        if not str(self.source).strip():
            raise ValueError("PrescribedEigenstrain.source must not be empty.")

    def strain(self, properties, *, dimension: int, study=None):
        del properties
        # A meridian displacement has two components, but strain includes
        # the hoop direction. Require the full tensor as in ThermalEigenstrain.
        dimension = 3 if _axisymmetric(study) else int(dimension)
        selected = field_api.unwrap(self.value)
        expression = (
            selected if hasattr(selected, "ufl_shape") else ufl.as_tensor(selected)
        )
        if tuple(expression.ufl_shape) != (int(dimension), int(dimension)):
            raise ValueError(
                "Prescribed eigenstrain must be a square tensor matching the "
                f"model dimension; expected {(dimension, dimension)}, got "
                f"{tuple(expression.ufl_shape)}."
            )
        return expression

    def equivalent_stress(self, properties, *, dimension: int, study=None):
        from .constitutive import elasticity

        return elasticity.stress_from_strain(
            self.strain(properties, dimension=dimension, study=study),
            properties,
            study=study,
        )

    def constitutive_temperature(self):
        return None

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "eigenstrain_source",
            "source": self.source,
            "value_shape": tuple(
                getattr(field_api.unwrap(self.value), "ufl_shape", ())
            ),
        }

    def to_ir(self) -> dict[str, object]:
        return self.summary()


def thermal(temperature, *, name: str = "thermal_eigenstrain",
            thermal_expansion=None, reference_temperature=None) -> ThermalEigenstrain:
    """Create isotropic free strain. For J2, supply constant α and T_ref here.

    The J2 Step freezes the prescribed target temperature (K) and scales
    T−T_ref by the common Step amplitude. No heat equation is implied.
    """

    return ThermalEigenstrain(temperature=temperature, name=name,
                              thermal_expansion=thermal_expansion,
                              reference_temperature=reference_temperature)


def prescribed(
    value,
    *,
    name: str = "prescribed_eigenstrain",
    source: str = "prescribed",
) -> PrescribedEigenstrain:
    """Create a checked expert-defined eigenstrain source."""

    return PrescribedEigenstrain(value=value, name=name, source=source)


def _axisymmetric(study) -> bool:
    return getattr(study, "assumption", None) == "axisymmetric"


def _require_thermal_properties(properties) -> None:
    missing = tuple(
        name
        for name in ("thermal_expansion", "reference_temperature")
        if not hasattr(properties, name)
    )
    if missing:
        raise TypeError(
            "Thermal eigenstrain requires material thermal_expansion and "
            f"reference_temperature; missing={missing}."
        )


__all__ = (
    "PrescribedEigenstrain",
    "ThermalEigenstrain",
    "prescribed",
    "thermal",
)
