# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared Cartesian invariants and contracts for 3D small-strain point laws."""
import numpy as np

from .small_strain_user_material import (
    MaterialParameter, MaterialParameterSchema, SmallStrainMaterialPointOutput,
    _symmetric_voigt, small_strain_tangent_convention,
)

# Tensor shear (xx, yy, zz, xy, yz, xz); double contraction uses W.
ID = np.array([1., 1., 1., 0., 0., 0.])
W = np.array([1., 1., 1., 2., 2., 2.])
VOL = np.outer(ID, ID)
DEV = np.eye(6) - VOL / 3
_MAP = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])


def moduli(young, poisson):
    if young <= 0 or not -1 < poisson < .5:
        raise ValueError("Require young > 0 and -1 < poisson < 0.5.")
    return young / (3*(1-2*poisson)), young / (2*(1+poisson))


class InvariantMaterial:
    """SmallStrainUserMaterial shared input and output, no committed state."""
    rate_independent = stress_free_initial_state = True
    tangent_convention = small_strain_tangent_convention()

    def _define(self, stress, dimensionless, *, extra=()):
        if not isinstance(self.stress_unit, str) or not self.stress_unit.strip():
            raise ValueError("A stress_unit label is required.")
        data = [(key, getattr(self, key), self.stress_unit) for key in stress]
        data.extend((key, getattr(self, key), "1") for key in dimensionless)
        data.extend(extra)
        schema = MaterialParameterSchema(self.state_schema.name, tuple(
            MaterialParameter(key, unit=unit) for key, _, unit in data), version="1")
        values = schema.validate({key: value for key, value, _ in data})
        object.__setattr__(self, "parameter_schema", schema)
        object.__setattr__(self, "_values", tuple(values.items()))

    @property
    def parameters(self):
        return dict(self._values)

    def _strain(self, point, *, thermal=False):
        if (point.state_schema != self.state_schema or point.parameter_schema != self.parameter_schema
                or point.parameters != self.parameters or point.field_variables):
            raise ValueError("Material schema, parameters or fields do not match this law.")
        if not thermal and (point.temperature is not None or point.temperature_increment is not None):
            raise ValueError("This mechanical law does not accept temperature.")
        return _symmetric_voigt(point.strain_new)

    def _response(self, stress, tangent, state):
        return SmallStrainMaterialPointOutput(
            cauchy_stress=stress[_MAP], consistent_tangent=tangent, state_new=state,
            state_schema=self.state_schema, tangent_convention=self.tangent_convention)

    def summary(self):
        return dict(name=self.name, parameters=self.parameters,
                    parameter_schema=self.parameter_schema.summary(),
                    state_schema=self.state_schema.summary())
