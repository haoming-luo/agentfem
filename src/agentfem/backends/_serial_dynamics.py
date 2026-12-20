# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose installed linear operators before lifting, never after elimination."""

import ufl
from ufl.constantvalue import ScalarValue, Zero

from ..problems import LinearVariationalProblem
from ._serial_linear import PreparedSerialLinear, UnsupportedForm, _matrix, _terms


class SerialEffectiveProblem(LinearVariationalProblem):
    """Keep the same prepared-solve lifecycle as the variational problem."""

    def prepare(self):
        if self.solver_options is not None:
            raise UnsupportedForm("Explicit solver options require PETSc.")
        return _PreparedEffectiveSystem(
            self.bilinear_form, self.linear_form, self.solution, self.bcs
        )


def _component_matrix(expression, space, signatures):
    # Scalar multiplication of a UFL form scales each integral separately.
    # Factor only an outer numerical weight (e.g. Rayleigh damping). Preserve
    # all tags, material fields and integration metadata on the kernel.
    matrix = None
    for integral in expression.integrals():
        integrand = integral.integrand()
        if isinstance(integrand, Zero):
            continue
        scale = 1.
        if isinstance(integrand, ufl.algebra.Product):
            left, right = integrand.ufl_operands
            if isinstance(left, ScalarValue):
                scale = float(left)
                integral = integral.reconstruct(integrand=right)
        bound = _terms(ufl.Form([integral]), space)
        signatures.extend(key for _, key in bound)
        part = _matrix(bound) * scale
        matrix = part if matrix is None else matrix + part
    if matrix is None:
        raise UnsupportedForm("Expected a nonempty dynamic operator.")
    return matrix


class _PreparedEffectiveSystem(PreparedSerialLinear):
    """Factor once and apply the unrestrained operators to live predictors."""

    def __init__(self, terms, force, solution, bcs):
        self._set_space(solution, bcs)
        space = solution.function_space
        self.rhs = _terms(force, space)
        self.signatures = [key for _, key in self.rhs]
        self.constants = []
        self.actions = []
        effective = None
        for form, weight, multiplier, predictor in terms:
            self.constants.extend((c, c.value.copy()) for c in form.constants())
            matrix = _component_matrix(form, space, self.signatures)
            part = weight * matrix
            effective = part if effective is None else effective + part
            if multiplier:
                self.actions.append((matrix, multiplier, predictor))
        # Positive inertia regularizes rigid motion in a free body.
        self._factorize(effective, require_support=False)

    def _load_vector(self):
        load = super()._load_vector()
        for matrix, weight, predictor in self.actions:
            load -= weight * (matrix @ predictor.x.array)
        return load

    def close(self):
        self.actions.clear()
        super().close()
