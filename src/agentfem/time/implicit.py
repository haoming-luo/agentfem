# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Implicit integration parameters for second-order structural dynamics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeneralizedAlphaParameters:
    """Parameters for Newmark/generalized-alpha time integration."""

    alpha_m: float
    alpha_f: float
    beta: float
    gamma: float
    name: str = "generalized-alpha"

    def __post_init__(self) -> None:
        if self.beta <= 0.0:
            raise ValueError("beta must be positive.")
        if not 0.0 < self.gamma <= 1.5:
            raise ValueError("gamma must lie in (0, 1.5].")
        if not 0.0 <= self.alpha_f < 1.0:
            raise ValueError("alpha_f must lie in [0, 1).")
        if not -1.0 <= self.alpha_m < 1.0:
            raise ValueError("alpha_m must lie in [-1, 1).")

    @property
    def method(self) -> str:
        return "newmark" if self.alpha_m == self.alpha_f == 0.0 else "generalized_alpha"

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "method": self.method,
            "alpha_m": self.alpha_m,
            "alpha_f": self.alpha_f,
            "beta": self.beta,
            "gamma": self.gamma,
        }


def newmark(*, beta: float = 0.25, gamma: float = 0.5):
    """Average-acceleration Newmark by default."""

    return GeneralizedAlphaParameters(
        alpha_m=0.0,
        alpha_f=0.0,
        beta=beta,
        gamma=gamma,
        name="Newmark",
    )


def generalized_alpha(*, spectral_radius: float = 0.8):
    """Second-order generalized-alpha parameters from ``rho_infinity``."""

    rho = float(spectral_radius)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("spectral_radius must lie in [0, 1].")
    alpha_m = (2.0 * rho - 1.0) / (rho + 1.0)
    alpha_f = rho / (rho + 1.0)
    gamma = 0.5 + alpha_f - alpha_m
    beta = 0.25 * (1.0 + alpha_f - alpha_m) ** 2
    return GeneralizedAlphaParameters(
        alpha_m=alpha_m,
        alpha_f=alpha_f,
        beta=beta,
        gamma=gamma,
        name=f"generalized-alpha rho_inf={rho:g}",
    )


def nonlinear_newmark(
    current,
    *,
    mass,
    residual,
    dt,
    steps,
    constraints=(),
    initial_velocity=None,
    initial_acceleration=None,
    parameters=None,
    solver_options=None,
    progress=False,
):
    """Advance M u_tt + R(u) = 0 after release from the current displacement.

    Fixed supports; hold mass and any external history coefficients fixed
    throughout a Newton solve. For state-dependent coefficients, run to one
    accepted station at a time, then commit before advancing. Acceleration
    is carried between stations (no momentum correction for varying mass).
    Do not mutate coefficients during assembly or Newton iteration.
    Velocity defaults to zero. Acceleration defaults to equilibrium; a supplied
    same-space function or interpolator explicitly overrides that initial value.
    A paused history can retain serial PETSc solver bindings, not a fixed
    tangent. Call step.close() if stopping before the last station.
    """
    import numpy as np
    import ufl
    from dolfinx import fem, has_petsc
    from .. import fields, problems, procedures, solvers, state
    from .._second_order import _check_data
    from .._transient_problems import _NonlinearNewmark

    p = newmark() if parameters is None else parameters
    if (
        not isinstance(p, GeneralizedAlphaParameters)
        or p.method != "newmark"
        or not np.isfinite([p.beta, p.gamma, dt]).all()
        or dt <= 0
        or isinstance(steps, bool)
        or not isinstance(steps, (int, np.integer))
        or steps < 1
    ):
        raise ValueError("Require Newmark parameters, positive dt and a positive step count.")
    u = fields.unwrap(current)
    V = u.function_space
    if V.mesh.comm.size != 1:
        raise ValueError("The nonlinear Newmark corrector requires a serial mesh.")
    mass.check()
    residual.check()
    options = solver_options or solvers.NewtonSolverOptions()
    M, R = mass.expression, residual.expression
    if (
        mass.role != "matrix"
        or residual.role != "residual"
        or not any(x is u for x in R.coefficients())
        or any(x is u for x in M.coefficients())
        or any(a.ufl_function_space() != V for a in (*M.arguments(), *R.arguments()))
    ):
        raise ValueError("Require a fixed mass and residual of the current field on the same space.")
    supports = problems._collect_bcs(constraints=constraints)
    if any(not V._cpp_object.contains(bc.function_space) for bc in supports):
        raise ValueError("Supports must belong to the current field space.")
    fixed = problems._zero_kinematic_bcs(supports)
    motion = state.second_order_state(u, displacement_name=u.name)
    for target, source in ((motion.v, initial_velocity), (motion.a, initial_acceleration)):
        if source is not None:
            source = fields.unwrap(source)
            if getattr(source, "function_space", V) != V:
                raise ValueError("Initial motion must belong to the displacement space.")
            target.value.interpolate(source)
    _check_data(motion, supports)
    if initial_acceleration is None:
        initial = problems.nonlinear(
            R + ufl.action(M, motion.a.value), motion.a.value, bcs=fixed, solver_options=options
        )
        initial.solve()
        if not initial.last_solve_info.converged:
            raise RuntimeError("Initial acceleration equilibrium did not converge.")
    a = motion.a.value.x.array
    if not np.isfinite(a).all() or any(np.any(a[bc.dof_indices()[0]]) for bc in fixed):
        raise ValueError("Initial acceleration must be finite and vanish on fixed supports.")
    motion.rollback()
    predictor = fem.Function(V, name="PredictedDisplacement")
    trial = motion.a_next.value
    implicit = ufl.replace(R, {u: predictor + (p.beta * dt**2) * trial})
    corrector = problems.nonlinear(
        implicit + ufl.action(M, trial), trial, bcs=fixed, solver_options=options
    )
    if has_petsc:
        corrector._snes_bindings = solvers._SNESBindings()
    return _NonlinearNewmark(
        name="nonlinear_newmark",
        state=motion,
        problem=corrector,
        parameters=p,
        dt=float(dt),
        steps=int(steps),
        displacement_predictor=predictor,
        velocity_predictor=fem.Function(V),
        displacement_alpha_predictor=fem.Function(V),
        velocity_alpha_predictor=fem.Function(V),
        procedure=procedures.newmark(),
        operator_policy="refresh_each_step",
        progress=progress,
    )


__all__ = ["GeneralizedAlphaParameters", "generalized_alpha", "newmark", "nonlinear_newmark"]
