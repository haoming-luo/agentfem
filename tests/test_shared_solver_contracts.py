# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Cross-family contracts for model inspection, load cutbacks and stress recovery."""

from types import SimpleNamespace

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from petsc4py import PETSc

from agentfem import _model_support as support
from agentfem.constitutive.quadrature import (
    ChabocheQuadratureState,
    CreepQuadratureState,
    J2QuadratureState,
)
from agentfem.mechanics._prescribed_loading import scale_prescribed_values
from agentfem.results._field_metadata import element_degree


def test_model_preview_and_persisted_record_keep_distinct_precedence():
    asset = SimpleNamespace(summary=lambda: "short", as_dict=lambda: {"full": True})
    assert support.describe(asset) == "short"
    assert support.describe_record(asset) == {"full": True}
    assert support.describe(None) is None
    assert support.describe_record(None) == "None"

    class Named:
        name = "roller"

        def __repr__(self):
            raise AssertionError(
                "a named asset must not need its runtime representation"
            )

    assert support.describe(Named()) == support.describe_record(Named()) == "roller"


def test_space_resolution_and_mixed_degree():
    space = object()
    nested = SimpleNamespace(function_space=space)
    wrapper = SimpleNamespace(value=nested)
    assert support.target_space(wrapper) is space
    wrapper.function_space = nested
    assert support.target_space(wrapper) is nested
    wrapper.space = space
    assert support.target_space(wrapper) is space
    assert support.target_space(space) is space
    assert element_degree(SimpleNamespace(element=SimpleNamespace(degree=1))) == 1
    mixed = SimpleNamespace(
        element=None, ufl_element=lambda: SimpleNamespace(degree=lambda: (1, 3))
    )
    assert element_degree(mixed) == 3
    field = np.array([1, 2])
    assert support.asset_tuple(field)[0] is field
    assert support.asset_tuple(None) == ()
    assert support.asset_tuple([1, 2]) == (1, 2)


@pytest.mark.parametrize(
    "target", [np.array(8.0), np.array([8.0]), np.array([8.0, -6.0, 0.0])]
)
def test_cutback_uses_original_target_and_preserves_scalar_type(target):
    original = target.copy()
    constant = SimpleNamespace()
    for factor in (1.0, 0.375, 0.0, -0.5, 1.0):
        scale_prescribed_values([(constant, target, object())], factor)
        assert np.isscalar(constant.value) == (target.size == 1)
        assert np.asarray(constant.value).dtype == np.dtype(PETSc.ScalarType)
        np.testing.assert_array_equal(
            np.ravel(constant.value), np.ravel(original * factor)
        )
        np.testing.assert_array_equal(target, original)


def test_cutback_preserves_existing_float32_constant():
    constant = SimpleNamespace(value=np.float32(0))
    target = np.array([8.0])
    scale_prescribed_values([(constant, target, object())], .375)
    assert isinstance(constant.value, np.float32)
    assert constant.value == 3.0


@pytest.mark.parametrize(
    "state_type,kwargs",
    [
        (J2QuadratureState, {}),
        (ChabocheQuadratureState, {"backstress_count": 2}),
        (CreepQuadratureState, {}),
    ],
)
def test_live_strain_and_pointwise_mises_on_owned_and_ghost_cells(state_type, kwargs):
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    state = state_type.create(domain, degree=2, **kwargs)
    assert state.measure.metadata()["quadrature_degree"] == 2
    amplitude = fem.Constant(domain, PETSc.ScalarType(1.0))
    strain = amplitude * ufl.Identity(3)
    evaluator = state.compile_strain(strain)
    for factor in (1.0, -2.0):
        amplitude.value = PETSc.ScalarType(factor)
        values = state.evaluate_strain(evaluator)
        np.testing.assert_array_equal(values, state.evaluate_strain(strain))
        expected = np.broadcast_to(factor * np.eye(3), state.stress.values.shape)
        np.testing.assert_array_equal(values, expected)
    stress = np.zeros_like(values)
    stress[:, 0, 0] = 6.0
    stress[:, 0, 1] = stress[:, 1, 0] = 2.0
    state.stress.assign(stress)
    np.testing.assert_allclose(state.equivalent_stress().values, np.sqrt(48.0))
