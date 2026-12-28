# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose installed linear operators before lifting, never after elimination."""

import numpy as np
import ufl
from ufl.constantvalue import ScalarValue, Zero

from ._serial_linear import (
    PreparedSerialLinear, UnsupportedForm, _direct_package, _jit_forms, _matrix, _terms,
)


def weighted_integrals(expression):
    # Scalar multiplication of a UFL form scales each integral separately.
    # Factor only an outer numerical weight (e.g. Rayleigh damping). Preserve
    # all tags, material fields and integration metadata on the kernel.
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
        yield scale, ufl.Form([integral])


def _component_matrix(expression, space, signatures, *, jit):
    matrix = None
    for scale, form in weighted_integrals(expression):
        bound = _terms(form, space, jit=jit)
        signatures.extend(key for _, key in bound if key is not None)
        part = _matrix(bound) * scale
        matrix = part if matrix is None else matrix + part
    if matrix is None:
        raise UnsupportedForm("Expected a nonempty dynamic operator.")
    return matrix


class PreparedEffectiveSystem(PreparedSerialLinear):
    """Factor once and apply the unrestrained operators to live predictors."""

    def __init__(self, terms, force, solution, bcs, options=None, *, plan=None):
        package = _direct_package(options)
        jit = _jit_forms(package)
        self._set_space(solution, bcs)
        space = solution.function_space
        self.rhs = () if force is None else _terms(force, space, jit=jit)
        self.signatures = [key for _, key in self.rhs if key is not None]
        terms = tuple(terms)
        self._remember_operator(form for form, *_ in terms)
        self.actions = []
        effective = None
        for form, weight, multiplier, predictor in terms:
            matrix = _component_matrix(form, space, self.signatures, jit=jit)
            part = weight * matrix
            effective = part if effective is None else effective + part
            if multiplier:
                self.actions.append((matrix, multiplier, predictor))
        # Positive inertia regularizes rigid motion in a free body.
        self._factorize(effective, require_support=False, package=package, plan=plan)

    def _load_vector(self):
        load = super()._load_vector() if self.rhs else np.zeros_like(self.solution.x.array)
        for matrix, weight, predictor in self.actions:
            load -= weight * (matrix @ predictor.x.array)
        return load

    def close(self):
        self.actions.clear()
        super().close()
