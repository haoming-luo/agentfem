# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Solution procedures: how an analysis is advanced and solved.

``Study`` describes the physical problem.  ``SolutionProcedure`` describes
the numerical route used to solve it.  Keeping the two separate prevents
terms such as ``dynamic`` or ``nonlinear`` from silently selecting one
particular algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .amplitudes import Amplitude
    from .solvers import NonlinearSolverOptions
    from .steps import EngineeringStep


_FAMILIES = {"standard", "explicit"}
_ORDERS = {"static", "first_order", "second_order"}
_CONTROL = {
    "single_solve",
    "load_increments",
    "arc_length_increments",
    "time_increments",
    "cycle_increments",
    "frequency_points",
}


@dataclass(frozen=True)
class SolutionProcedure:
    """Inspectable, backend-neutral description of a solution algorithm."""

    name: str
    family: str
    equation_order: str
    control: str
    algorithm: str
    nonlinear: bool = False
    requires_global_solve: bool = True
    stateful: bool = False
    numerical_dissipation: str = "none"

    def __post_init__(self) -> None:
        family = _normalize(self.family)
        equation_order = _normalize(self.equation_order)
        control = _normalize(self.control)
        algorithm = _normalize(self.algorithm)
        if family not in _FAMILIES:
            raise ValueError(f"Unknown solution-procedure family {family!r}.")
        if equation_order not in _ORDERS:
            raise ValueError(f"Unknown equation order {equation_order!r}.")
        if control not in _CONTROL:
            raise ValueError(f"Unknown procedure control {control!r}.")
        if family == "explicit" and self.requires_global_solve:
            raise ValueError("An explicit procedure cannot require a global solve.")
        if equation_order == "static" and control == "time_increments":
            raise ValueError("A static procedure cannot use time increments.")
        if control == "cycle_increments" and not self.stateful:
            raise ValueError("A cycle-increment procedure must own state.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "equation_order", equation_order)
        object.__setattr__(self, "control", control)
        object.__setattr__(self, "algorithm", algorithm)

    @property
    def implicit(self) -> bool:
        return self.family == "standard"

    @property
    def explicit(self) -> bool:
        return self.family == "explicit"

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "equation_order": self.equation_order,
            "control": self.control,
            "algorithm": self.algorithm,
            "nonlinear": self.nonlinear,
            "requires_global_solve": self.requires_global_solve,
            "stateful": self.stateful,
            "numerical_dissipation": self.numerical_dissipation,
        }


def linear_static() -> SolutionProcedure:
    return SolutionProcedure(
        name="linear static",
        family="standard",
        equation_order="static",
        control="single_solve",
        algorithm="direct_or_iterative_linear",
    )



def linear_buckling() -> SolutionProcedure:
    """Generalized pencil with potentially indefinite geometric stiffness."""
    return SolutionProcedure(name="linear buckling", family="standard", equation_order="static",
                             control="single_solve", algorithm="generalized_nonhermitian_eigenproblem")


def modal() -> SolutionProcedure:
    """Undamped linear modes from ``K phi = lambda M phi``."""

    return SolutionProcedure(
        name="linear modal analysis",
        family="standard",
        equation_order="static",
        control="single_solve",
        algorithm="generalized_hermitian_eigenproblem",
    )


def arc_length() -> SolutionProcedure:
    """Spherical continuation with load factor as an additional unknown."""
    return SolutionProcedure(
        name="spherical arc length",
        family="standard",
        equation_order="static",
        control="arc_length_increments",
        algorithm="spherical_arc_length",
        nonlinear=True,
    )


def nonlinear_static(*, stateful: bool = False) -> SolutionProcedure:
    return SolutionProcedure(
        name="nonlinear static",
        family="standard",
        equation_order="static",
        control="load_increments",
        algorithm="newton",
        nonlinear=True,
        stateful=stateful,
    )


def implicit_euler(*, nonlinear: bool = False, stateful: bool = True) -> SolutionProcedure:
    return SolutionProcedure(
        name="implicit Euler",
        family="standard",
        equation_order="first_order",
        control="time_increments",
        algorithm="implicit_euler",
        nonlinear=nonlinear,
        stateful=stateful,
    )


def staggered_implicit_euler() -> SolutionProcedure:
    """Backward Euler advanced through converged participant iterations."""
    return SolutionProcedure(
        name="staggered implicit Euler", family="standard",
        equation_order="first_order", control="time_increments",
        algorithm="staggered_implicit_euler", stateful=True,
    )


def quasistatic_viscoelasticity() -> SolutionProcedure:
    """Exact generalized-Maxwell update with incremental equilibrium."""

    return SolutionProcedure(
        name="quasi-static linear viscoelasticity",
        family="standard",
        equation_order="first_order",
        control="time_increments",
        algorithm="exact_generalized_maxwell_equilibrium",
        nonlinear=False,
        stateful=True,
    )


def direct_harmonic() -> SolutionProcedure:
    """Direct real-block solve of a complex steady-state harmonic system."""

    return SolutionProcedure(
        name="direct harmonic response",
        family="standard",
        equation_order="second_order",
        control="single_solve",
        algorithm="real_block_complex_harmonic",
        nonlinear=False,
        stateful=False,
    )


def direct_harmonic_sweep() -> SolutionProcedure:
    """Ordered independent solves over one canonical frequency axis."""

    return SolutionProcedure(
        name="direct harmonic frequency sweep",
        family="standard",
        equation_order="second_order",
        control="frequency_points",
        algorithm="real_block_complex_harmonic_sweep",
        nonlinear=False,
        stateful=False,
    )


def implicit_creep() -> SolutionProcedure:
    """Quasi-static backward-Euler creep with global Newton equilibrium."""

    return SolutionProcedure(
        name="implicit creep",
        family="standard",
        equation_order="first_order",
        control="time_increments",
        algorithm="backward_euler_newton",
        nonlinear=True,
        stateful=True,
    )


def viscoelastic_history() -> SolutionProcedure:
    """Exact increment-wise generalized-Maxwell material history."""

    return SolutionProcedure(
        name="generalized-Maxwell material history",
        family="standard",
        equation_order="first_order",
        control="time_increments",
        algorithm="exact_generalized_maxwell_update",
        requires_global_solve=False,
        stateful=True,
    )


def material_history() -> SolutionProcedure:
    """Increment-wise material-point response without a global FEM solve."""

    return SolutionProcedure(
        name="material-point constitutive history",
        family="standard",
        equation_order="first_order",
        control="time_increments",
        algorithm="incremental_constitutive_update",
        requires_global_solve=False,
        stateful=True,
    )


def newmark() -> SolutionProcedure:
    return SolutionProcedure(
        name="Newmark",
        family="standard",
        equation_order="second_order",
        control="time_increments",
        algorithm="newmark",
        stateful=True,
    )


def generalized_alpha() -> SolutionProcedure:
    return SolutionProcedure(
        name="generalized-alpha",
        family="standard",
        equation_order="second_order",
        control="time_increments",
        algorithm="generalized_alpha",
        stateful=True,
        numerical_dissipation="controllable high-frequency",
    )


def central_difference() -> SolutionProcedure:
    return SolutionProcedure(
        name="central difference",
        family="explicit",
        equation_order="second_order",
        control="time_increments",
        algorithm="central_difference",
        requires_global_solve=False,
        stateful=True,
    )


def cyclic_fatigue() -> SolutionProcedure:
    """Quasi-static peak/valley equilibrium with independent cycle blocks.

    ``fatigue_fracture.GlobalCyclicFatigueStep`` implements this lifecycle and
    delegates each nonlinear equilibrium to a replaceable FEM solver callback.
    """

    return SolutionProcedure(
        name="cyclic fatigue",
        family="standard",
        equation_order="static",
        control="cycle_increments",
        algorithm="peak_valley_equilibrium_with_adaptive_cycle_jump",
        nonlinear=True,
        stateful=True,
    )


def for_step(*, analysis: str, method: str | None = None, stateful: bool = False):
    """Resolve a procedure without coupling ``Study`` to one solver route."""

    selected_analysis = _normalize(analysis)
    selected_method = _normalize(method or "")
    if selected_analysis == "linear_static":
        return linear_static()
    if selected_analysis == "linear_buckling":
        return linear_buckling()
    if selected_analysis == "modal":
        return modal()
    if selected_analysis == "frequency_domain":
        if selected_method in {
            "direct_harmonic_sweep",
            "harmonic_sweep",
            "real_block_complex_harmonic_sweep",
        }:
            return direct_harmonic_sweep()
        return direct_harmonic()
    if selected_analysis == "nonlinear_static":
        if selected_method in ("arc_length", "spherical_arc_length"):
            return arc_length()
        return nonlinear_static(stateful=stateful)
    if selected_analysis == "first_order_transient":
        if selected_method == "staggered_implicit_euler":
            return staggered_implicit_euler()
        if selected_method in {
            "quasistatic_viscoelasticity",
            "generalized_maxwell",
            "exact_generalized_maxwell_equilibrium",
        }:
            return quasistatic_viscoelasticity()
        return implicit_euler(stateful=True)
    if selected_analysis == "nonlinear_transient":
        if selected_method in {
            "",
            "implicit_creep",
            "backward_euler",
            "backward_euler_newton",
        }:
            return implicit_creep()
    if selected_analysis == "second_order_dynamics":
        if selected_method in {"explicit", "central_difference"}:
            return central_difference()
        if selected_method in {"generalized_alpha", "generalized-alpha"}:
            return generalized_alpha()
        return newmark()
    raise NotImplementedError(
        f"No built-in solution procedure for analysis={analysis!r}, method={method!r}."
    )


def resolve(
    *,
    analysis: str,
    requested: SolutionProcedure | str | None = None,
    preferred: str | None = None,
    stateful: bool = False,
) -> SolutionProcedure:
    """Resolve and validate the numerical procedure for one analysis request.

    ``Study`` remains the declaration of the physical problem.  This function
    only resolves the numerical route, giving an explicitly supplied
    ``SolutionProcedure`` precedence over a study preference.  It is used by
    the same provider request that later constructs the executable Step, so a
    GUI or agent cannot inspect one route while the solver silently uses
    another.
    """

    selected_analysis = _normalize(analysis)
    if isinstance(requested, SolutionProcedure):
        procedure = requested
    else:
        method = requested if requested is not None else preferred
        _validate_method_name(selected_analysis, method)
        dispatch_analysis = (
            "second_order_dynamics"
            if selected_analysis == "explicit_dynamics"
            else selected_analysis
        )
        if selected_analysis == "explicit_dynamics" and method is None:
            method = "central_difference"
        procedure = for_step(
            analysis=dispatch_analysis,
            method=None if method is None else str(method),
            stateful=stateful,
        )
    _validate_for_analysis(procedure, selected_analysis)
    return procedure


def _validate_method_name(analysis: str, method: str | None) -> None:
    if method is None:
        return
    selected = _normalize(method)
    allowed = {
        "linear_static": {
            "linear",
            "linear_static",
            "direct_or_iterative_linear",
        },
        "nonlinear_static": {"newton", "nonlinear_static", "arc_length", "spherical_arc_length"},
        "first_order_transient": {
            "staggered_implicit_euler",
            "implicit_euler",
            "backward_euler",
            "quasistatic_viscoelasticity",
            "generalized_maxwell",
            "exact_generalized_maxwell_equilibrium",
        },
        "nonlinear_transient": {
            "implicit_creep",
            "backward_euler",
            "backward_euler_newton",
        },
        "second_order_dynamics": {
            "implicit",
            "newmark",
            "generalized_alpha",
            "explicit",
            "central_difference",
        },
        "explicit_dynamics": {"explicit", "central_difference"},
        "linear_buckling": {"linear_buckling", "generalized_nonhermitian_eigenproblem"},
        "modal": {
            "modal",
            "eigenvalue",
            "generalized_hermitian_eigenproblem",
        },
        "frequency_domain": {
            "direct_harmonic",
            "harmonic",
            "real_block_complex_harmonic",
            "direct_harmonic_sweep",
            "harmonic_sweep",
            "real_block_complex_harmonic_sweep",
        },
    }.get(analysis)
    if allowed is not None and selected not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unknown numerical method {method!r} for analysis={analysis!r}; "
            f"expected one of: {choices}."
        )


def _validate_for_analysis(
    procedure: SolutionProcedure,
    analysis: str,
) -> None:
    expected_order = {
        "linear_static": "static",
        "nonlinear_static": "static",
        "first_order_transient": "first_order",
        "nonlinear_transient": "first_order",
        "second_order_dynamics": "second_order",
        "explicit_dynamics": "second_order",
        "modal": "static",
        "linear_buckling": "static",
        "frequency_domain": "second_order",
    }.get(analysis)
    if expected_order is None:
        return
    if procedure.equation_order != expected_order:
        raise ValueError(
            f"Procedure {procedure.algorithm!r} has equation_order="
            f"{procedure.equation_order!r}, but analysis={analysis!r} requires "
            f"{expected_order!r}."
        )
    if analysis in {
        "linear_static",
        "nonlinear_static",
        "first_order_transient",
        "nonlinear_transient",
    } and not procedure.implicit:
        raise ValueError(
            f"Analysis {analysis!r} currently requires a Standard procedure; "
            "use a dynamics Study for an Explicit route."
        )
    if analysis == "linear_static" and procedure.nonlinear:
        raise ValueError("A linear-static Study cannot use a nonlinear procedure.")
    if analysis in {"modal", "linear_buckling"} and procedure.nonlinear:
        raise ValueError("A modal Study cannot use a nonlinear procedure.")
    if analysis == "frequency_domain" and procedure.nonlinear:
        raise ValueError("A frequency-domain Study cannot use a nonlinear procedure.")
    if analysis in {"nonlinear_static", "nonlinear_transient"} and not procedure.nonlinear:
        raise ValueError(
            f"Analysis {analysis!r} requires a nonlinear SolutionProcedure."
        )
    if analysis == "explicit_dynamics" and not procedure.explicit:
        raise ValueError(
            "An explicit-dynamics request requires an Explicit SolutionProcedure."
        )


def _normalize(value: str) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


__all__ = [
    "arc_length",
    "SolutionProcedure",
    "NonlinearStaticPlan",
    "central_difference",
    "cyclic_fatigue",
    "direct_harmonic",
    "direct_harmonic_sweep",
    "for_step",
    "generalized_alpha",
    "implicit_euler",
    "staggered_implicit_euler",
    "implicit_creep",
    "linear_static",
    "modal",
    "newmark",
    "nonlinear_static",
    "quasistatic_viscoelasticity",
    "resolve",
    "viscoelastic_history",
]


class _StepRegistry(Protocol):
    """Only the registration port is required. The plan never runs the solver."""

    def step(self, *, kind, target, configuration, name, duration, incrementation,
             solver_options, amplitude): ...


@dataclass(frozen=True)
class NonlinearStaticPlan:
    """Reuse a nonlinear static configuration across existing model stages.

    Each call registers an ordinary model step. The caller specifies the
    physical duration and load history and decides when to solve. Changing
    the iteration budget for one stage leaves the shared options intact.
    """

    model: _StepRegistry
    target: object
    solver_options: NonlinearSolverOptions
    amplitude: Amplitude

    def __post_init__(self):
        from .amplitudes import Amplitude
        from .solvers import NonlinearSolverOptions
        if not isinstance(self.solver_options, NonlinearSolverOptions):
            raise TypeError("Expected NonlinearSolverOptions.")
        if not isinstance(self.amplitude, Amplitude):
            raise TypeError("Supply an explicit default Amplitude for the stage loads.")

    def step(self, stage: EngineeringStep, incrementation, *, duration: float, amplitude=None, max_it=None):
        """Use fixed or adaptive incrementation without changing its time scale."""
        from dataclasses import replace
        options = self.solver_options
        if max_it is not None:
            options = replace(options, max_it=max_it)
        return self.model.step(
            kind="nonlinear_static", target=self.target, configuration=stage,
            name=stage.name, duration=duration, incrementation=incrementation,
            solver_options=options, amplitude=self.amplitude if amplitude is None else amplitude,
        )

    def advance_uniform(self, stage: EngineeringStep, path, *, until=None, accepted=None):
        """Advance from target.accepted_time on a UniformPath indexed in ticks.

        Only for fixed, unit-clock increments and absolute tool schedules.
        The step amplitude must be constant since it is local to each segment.
        An explicit stop must advance. At the terminal station bind the original
        stage for accepted reactions only, without solving or emitting a frame.
        """
        from . import amplitudes, steps

        if not isinstance(path, amplitudes.UniformPath):
            raise TypeError("Expected an increment-indexed UniformPath.")
        if self.amplitude.kind != "constant":
            raise ValueError("Uniform continuation requires a constant step amplitude.")
        count = path.remaining(self.target.accepted_time, until=until)
        if not count:
            total = path.index(path.extent)
            return self.step(stage, steps.fixed(total), duration=total)
        segment = self.step(stage, steps.fixed(count), duration=count)
        segment.solve(accepted=accepted)
        return segment
