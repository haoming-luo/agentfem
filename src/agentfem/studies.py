# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Study contexts for finite-element analyses.

A study is the early modeling context: analysis type, physics, dimension, and
modeling assumptions. It is intentionally lightweight. Operators and problems
may consult it, but it does not assemble or solve anything by itself.
"""

from __future__ import annotations

from dataclasses import dataclass


ANALYSIS_TYPES = {
    "frequency_domain",
    "linear_static",
    "first_order_transient",
    "second_order_dynamics",
    "modal",
    "linear_buckling",
    "nonlinear_static",
    "nonlinear_transient",
}

PHYSICS_TYPES = {
    "solid_mechanics",
    "heat_transfer",
    "acoustics",
    "electromagnetics",
    "multiphysics",
}

SOLID_2D_ASSUMPTIONS = {
    "plane_stress",
    "plane_strain",
    "axisymmetric",
}
SURFACE_2D_ASSUMPTIONS = {"membrane"}


@dataclass(frozen=True)
class Study:
    """Early analysis context for a finite-element workflow."""

    analysis: str
    physics: str
    dimension: int
    assumption: str | None = None
    time_domain: str | None = None
    linearity: str | None = None
    preferred_procedure: str | None = None
    name: str = "study"

    def __post_init__(self) -> None:
        analysis = _normalize(self.analysis)
        physics = _normalize(self.physics)
        assumption = _normalize_optional(self.assumption)
        time_domain = self.time_domain or _default_time_domain(analysis)
        linearity = self.linearity or _default_linearity(analysis)

        object.__setattr__(self, "analysis", analysis)
        object.__setattr__(self, "physics", physics)
        object.__setattr__(self, "assumption", assumption)
        object.__setattr__(self, "time_domain", time_domain)
        object.__setattr__(self, "linearity", linearity)
        object.__setattr__(
            self,
            "preferred_procedure",
            _normalize_optional(self.preferred_procedure),
        )
        self.validate()

    @property
    def is_static(self) -> bool:
        """Return true for static analysis contexts."""

        return self.time_domain == "static"

    @property
    def is_transient(self) -> bool:
        """Return true for time-domain analysis contexts."""

        return self.time_domain == "transient"

    @property
    def is_frequency_domain(self) -> bool:
        """Return true for steady-state harmonic analyses."""

        return self.time_domain == "frequency"

    @property
    def is_solid_mechanics(self) -> bool:
        """Return true for solid-mechanics physics."""

        return self.physics == "solid_mechanics"

    @property
    def is_heat_transfer(self) -> bool:
        """Return true for heat-transfer physics."""

        return self.physics == "heat_transfer"

    def validate(self) -> None:
        """Validate the context before it influences forms or operators."""

        if self.analysis not in ANALYSIS_TYPES:
            raise ValueError(
                f"Unknown analysis type {self.analysis!r}. "
                f"Expected one of {sorted(ANALYSIS_TYPES)}."
            )
        if self.physics not in PHYSICS_TYPES:
            raise ValueError(
                f"Unknown physics type {self.physics!r}. "
                f"Expected one of {sorted(PHYSICS_TYPES)}."
            )
        if self.dimension not in (1, 2, 3):
            raise ValueError("Study dimension must be 1, 2, or 3.")
        if self.physics == "solid_mechanics" and self.dimension == 2:
            if self.assumption not in SOLID_2D_ASSUMPTIONS | SURFACE_2D_ASSUMPTIONS:
                raise ValueError(
                    "2D solid mechanics requires assumption='plane_stress', "
                    "'plane_strain', 'axisymmetric', or 'membrane'."
                )
        if self.dimension == 3 and self.assumption in SOLID_2D_ASSUMPTIONS:
            raise ValueError("plane_stress, plane_strain, and axisymmetric are 2D assumptions.")
        if self.physics == "heat_transfer" and self.assumption == "axisymmetric":
            if self.dimension != 2 or self.analysis not in ("linear_static", "nonlinear_static", "first_order_transient"):
                raise ValueError("Axisymmetric conduction requires a 2D steady or transient heat-transfer study.")

    def require(self, *, analysis: str | None = None, physics: str | None = None) -> None:
        """Raise a modeling error if this study does not match a requirement."""

        if analysis is not None and self.analysis != _normalize(analysis):
            raise ValueError(f"Expected analysis={analysis!r}, got {self.analysis!r}.")
        if physics is not None and self.physics != _normalize(physics):
            raise ValueError(f"Expected physics={physics!r}, got {self.physics!r}.")

    def summary(self) -> dict[str, object]:
        """Return an agent-readable study summary."""

        return {
            "name": self.name,
            "analysis": self.analysis,
            "physics": self.physics,
            "dimension": self.dimension,
            "assumption": self.assumption,
            "time_domain": self.time_domain,
            "linearity": self.linearity,
            "preferred_procedure": self.preferred_procedure,
        }


def define(
    *,
    analysis: str,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
    preferred_procedure: str | None = None,
) -> Study:
    """Define a general finite-element study context."""

    return Study(
        analysis=analysis,
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name or f"{_normalize(analysis)}_{_normalize(physics)}",
        preferred_procedure=preferred_procedure,
    )


def linear_static(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define a linear static study."""

    return define(
        analysis="linear_static",
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
    )


def nonlinear_static(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define a nonlinear static study."""

    return define(
        analysis="nonlinear_static",
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
    )


def static_solid(
    *,
    dimension: int,
    assumption: str | None = None,
    nonlinear: bool = False,
    name: str | None = None,
) -> Study:
    """Define a static solid-mechanics study with concise engineering syntax."""

    factory = nonlinear_static if nonlinear else linear_static
    return factory(
        physics="solid_mechanics",
        dimension=dimension,
        assumption=assumption,
        name=name,
    )


def static_membrane(*, name: str | None = None) -> Study:
    """Define a two-dimensional finite-kinematics membrane study.

    The first provider is an in-plane finite-kinematics woven membrane. It is
    deliberately distinct from plane stress and does not imply shell bending.
    """

    return nonlinear_static(
        physics="solid_mechanics",
        dimension=2,
        assumption="membrane",
        name=name or "static_membrane",
    )


def steady_heat_transfer(
    *, dimension: int, assumption: str | None = None, nonlinear: bool = False, name: str | None = None,
) -> Study:
    """Steady conduction, optionally on a full 2π (r,z) meridian or with k(T)."""

    if _normalize_optional(assumption) not in (None, "axisymmetric"):
        raise ValueError("Steady heat transfer supports assumption=None or 'axisymmetric'.")
    return (nonlinear_static if nonlinear else linear_static)(
        physics="heat_transfer",
        dimension=dimension,
        assumption=assumption,
        name=name or "steady_heat_transfer",
    )


def first_order_transient(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
    procedure: str | None = None,
) -> Study:
    """Define a first-order transient study."""

    return define(
        analysis="first_order_transient",
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
        preferred_procedure=procedure,
    )


def transient(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
    procedure: str | None = None,
) -> Study:
    """Compatibility alias for ``first_order_transient``."""

    return first_order_transient(
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
        procedure=procedure,
    )


def transient_heat_transfer(
    *, dimension: int, assumption: str | None = None, name: str | None = None,
) -> Study:
    """Implicit heat transfer; axisymmetric uses a full revolution and constant heat properties."""

    if _normalize_optional(assumption) not in (None, "axisymmetric"):
        raise ValueError("Transient heat transfer supports assumption=None or 'axisymmetric'.")

    return first_order_transient(
        physics="heat_transfer",
        dimension=dimension,
        assumption=assumption,
        name=name or "transient_heat_transfer",
    )


def coupled_thermoelastic(*, dimension: int = 3, name: str | None = None) -> Study:
    """Experimental shared-mesh, small-strain, quasi-static thermoelasticity.

    Temperature is a departure from the constant material reference. The
    first implementation is 3D and does not include inertia or plastic heat.
    """
    if dimension != 3:
        raise ValueError("Coupled thermoelasticity currently requires dimension=3.")
    return first_order_transient(
        physics="multiphysics", dimension=3,
        assumption="small_strain_thermoelasticity",
        procedure="staggered_implicit_euler",
        name=name or "coupled_thermoelastic",
    )


def viscoelastic_solid(
    *,
    dimension: int = 3,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define quasi-static small-strain generalized-Maxwell evolution."""

    return first_order_transient(
        physics="solid_mechanics",
        dimension=dimension,
        assumption=assumption,
        procedure="quasistatic_viscoelasticity",
        name=name or "viscoelastic_solid",
    )


def harmonic_solid(
    *,
    dimension: int = 3,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define a direct steady-state harmonic solid-mechanics study."""

    return define(
        analysis="frequency_domain",
        physics="solid_mechanics",
        dimension=dimension,
        assumption=assumption,
        preferred_procedure="direct_harmonic",
        name=name or "harmonic_solid",
    )


def nonlinear_transient(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
    procedure: str | None = None,
) -> Study:
    """Define a nonlinear time-domain study."""

    return define(
        analysis="nonlinear_transient",
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
        preferred_procedure=procedure,
    )


def creep_solid(
    *,
    dimension: int = 3,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define an implicit quasi-static creep study."""

    return nonlinear_transient(
        physics="solid_mechanics",
        dimension=dimension,
        assumption=assumption,
        procedure="implicit_creep",
        name=name or "implicit_creep_solid",
    )


def second_order_dynamics(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
    procedure: str | None = None,
) -> Study:
    """Define a second-order dynamics study."""

    return define(
        analysis="second_order_dynamics",
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        name=name,
        preferred_procedure=procedure,
    )


def implicit_dynamics(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    method: str = "newmark",
    name: str | None = None,
) -> Study:
    """Define second-order dynamics with a Standard/implicit preference."""

    normalized = _normalize(method)
    if normalized not in {"newmark", "generalized_alpha"}:
        raise ValueError("Implicit dynamics method must be 'newmark' or 'generalized_alpha'.")
    return second_order_dynamics(
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        procedure=normalized,
        name=name,
    )


def explicit_dynamics(
    *,
    physics: str,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define second-order dynamics with an Explicit preference."""

    return second_order_dynamics(
        physics=physics,
        dimension=dimension,
        assumption=assumption,
        procedure="central_difference",
        name=name,
    )


def dynamic_solid(
    *,
    dimension: int,
    assumption: str | None = None,
    method: str = "explicit",
    name: str | None = None,
) -> Study:
    """Define structural dynamics without repeating the physics name."""

    selected = _normalize(method)
    if selected in {"explicit", "central_difference"}:
        return explicit_dynamics(
            physics="solid_mechanics",
            dimension=dimension,
            assumption=assumption,
            name=name or "explicit_structural_dynamics",
        )
    if selected in {"implicit", "newmark", "generalized_alpha"}:
        implicit_method = "newmark" if selected == "implicit" else selected
        return implicit_dynamics(
            physics="solid_mechanics",
            dimension=dimension,
            assumption=assumption,
            method=implicit_method,
            name=name or f"{implicit_method}_structural_dynamics",
        )
    raise ValueError(
        "dynamic_solid method must be 'explicit', 'newmark', or "
        "'generalized_alpha'."
    )


structural_dynamics = dynamic_solid


def modal_solid(
    *,
    dimension: int,
    assumption: str | None = None,
    name: str | None = None,
) -> Study:
    """Define a linear structural modal analysis."""

    return define(
        analysis="modal",
        physics="solid_mechanics",
        dimension=dimension,
        assumption=assumption,
        preferred_procedure="generalized_hermitian_eigenproblem",
        name=name or "structural_modal_analysis",
    )



def buckling_solid(*, dimension: int, assumption: str | None = None, name: str | None = None) -> Study:
    """Linear initial-stress buckling of conservative elastic solid structures."""
    return define(analysis="linear_buckling", physics="solid_mechanics", dimension=dimension,
                  assumption=assumption, preferred_procedure="generalized_nonhermitian_eigenproblem",
                  name=name or "linear_buckling")


def _normalize(value: str) -> str:
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def _normalize_optional(value: str | None) -> str | None:
    return None if value is None else _normalize(value)


def _default_time_domain(analysis: str) -> str:
    if analysis == "frequency_domain":
        return "frequency"
    if analysis in {"linear_static", "nonlinear_static", "modal", "linear_buckling"}:
        return "static"
    return "transient"


def _default_linearity(analysis: str) -> str:
    if analysis.startswith("nonlinear"):
        return "nonlinear"
    if analysis == "second_order_dynamics":
        # Temporal order and an explicit/implicit preference do not identify
        # the material, geometry or contact response as linear.
        return "unspecified"
    return "linear"
