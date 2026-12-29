# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Initial-stress geometric stiffness for conservative solid buckling."""

import ufl
from .core import OperatorForm, from_ufl


def geometric_stiffness(target, stress, *, measure=ufl.dx, name="KG"):
    """Return KG with tension-positive stress (compression destabilizes).

    The stress belongs to a small-displacement reference equilibrium on the
    same mesh. Follower-load tangents and finite-deformation material tangents
    are not included by this initial-stress operator.
    """
    value = getattr(target, "value", target)
    space = value.function_space
    dimension = space.mesh.geometry.dim
    if value.ufl_shape != (dimension,) or space.mesh.topology.dim != dimension:
        raise ValueError(
            "AFM-BUCKLING-001: geometric stiffness requires a 2D/3D solid vector field."
        )
    if dimension not in (2, 3) or tuple(stress.ufl_shape) != (dimension, dimension):
        raise ValueError("AFM-BUCKLING-002: stress must match the solid dimension.")
    du, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    return from_ufl(
        ufl.inner(ufl.grad(v), ufl.dot(ufl.grad(du), stress)) * measure,
        name=name,
        kind="initial_stress_geometric_stiffness",
        family="elasticity",
    )


def _shell_reference_error(stiffness, value, pressure):
    if (not isinstance(stiffness, OperatorForm) or stiffness.kind != "linear_shell"
            or stiffness.operation != "primitive" or "interpolation" not in stiffness.metadata):
        return "Use a single original linear shell stiffness."
    test, trial = stiffness.expression.arguments()
    if value is not None and getattr(value, "function_space", None) != trial.ufl_function_space():
        return "Reference equilibrium must use the stiffness shell space."
    if pressure is not None and (
            not isinstance(pressure, OperatorForm) or pressure.operation != "primitive"
            or pressure.kind not in {"dkt_pressure", "shell_pressure"}
            or pressure.expression.arguments() != (test,) or "pressure" not in pressure.metadata):
        return "Use a uniform shell pressure on the same shell test space."
    return None


def shell_geometric_stiffness(stiffness, reference_displacement, *,
                              follower_pressure=None, name="KG"):
    """Signed shell stability tangent KG - KP about a frozen static field.

    Take the membrane force (tension positive) from the original linear shell
    section, not from smoothed output. Optionally supply the original uniform
    shell_pressure for the symmetric translational area-vector derivative.
    No follower moments, circulatory forces or finite-rotation tangent.
    """
    from ..backends._coefficients import live_scalars
    from ._linear_shell import _oriented_normal, _shell_expressions

    value = getattr(reference_displacement, "value", reference_displacement)
    error = _shell_reference_error(stiffness, value, follower_pressure)
    if error or value is None:
        raise ValueError(error or "Provide a shell reference displacement.")
    test, trial = stiffness.expression.arguments()
    data = stiffness.metadata
    state = value.copy()
    state.x.scatter_forward()
    section, _ = _shell_expressions(
        state, data, warped=data["interpolation"] == "MITC4_PLUS_Q1_Q1")
    u, v = ufl.split(trial)[0], ufl.split(test)[0]
    work = ufl.inner(ufl.grad(v), ufl.grad(u) * section["SF"])
    pressure = follower_pressure
    if pressure is not None:
        normal, _ = _oriented_normal(state.function_space.mesh, pressure.metadata)
        (p,) = live_scalars(state, pressure.metadata["pressure"])

        # Linearization of n da. For open surfaces only the symmetric
        # part belongs in this conservative stability pencil.
        def area_change(w):
            return ufl.tr(ufl.grad(w))*normal - ufl.grad(w).T*normal

        work -= p/2*(ufl.dot(v, area_change(u)) + ufl.dot(u, area_change(v)))
    return OperatorForm(
        name=name, expression=work*ufl.dx(degree=6 if data["interpolation"] == "Q8" else 2), role="matrix",
        kind="shell_geometric", family="elastic_shell",
        metadata={"membrane": "initial_stress",
                  "symmetric_pressure": None if pressure is None else pressure.summary()},
    )
