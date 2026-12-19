# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower cell assignments to the existing finite-strain point transaction."""
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from .quadrature import QuadratureMaterialMap
from .user_material import (
    MaterialPointBatchInput, MaterialPointBatchOutput, MaterialStateSchema,
    MaterialStateVariable, UserMaterial, validated_material_batch_update,
)


@dataclass(frozen=True)
class _RegionState:
    """Expose only the provider's own slice of a shared history vector."""
    provider: UserMaterial
    state_schema: MaterialStateSchema
    selection: slice

    @property
    def name(self):
        return self.provider.name

    @property
    def tangent_convention(self):
        return self.provider.tangent_convention

    @property
    def stored_energy_component_names(self):
        return getattr(self.provider, "stored_energy_component_names", ())

    def summary(self):
        return {"provider": self.provider.summary(), "schema": self.provider.state_schema.summary(),
                "state_slice": [self.selection.start, self.selection.stop]}

    def update(self, point):
        return self.update_batch(MaterialPointBatchInput((point,))).responses[0]

    def update_batch(self, request):
        local = MaterialPointBatchInput(tuple(
            replace(point, state_old=point.state_old[self.selection],
                    state_schema=self.provider.state_schema) for point in request.points
        ))
        response = validated_material_batch_update(self.provider, local)
        packed = []
        for point, value in zip(request.points, response.responses, strict=True):
            state = point.state_old.copy()
            state[self.selection] = value.state_new
            packed.append(replace(value, state_new=state, state_schema=self.state_schema))
        return MaterialPointBatchOutput(tuple(packed))


class RegionalHistory(QuadratureMaterialMap):
    """Same-layout serial restart must also match the material at every cell."""

    @property
    def state_schema(self):
        return self.require_common_state_schema()

    @property
    def tangent_convention(self):
        return self.require_common_tangent_convention()

    @property
    def stored_energy_component_names(self):
        return self.require_common_stored_energy_component_names()

    def summary(self):
        return {
            "kind": "regional_history",
            "regions": [
                {"id": key, "name": self.region_names[key],
                 "material": provider.summary(), "state_schema": provider.state_schema.summary(),
                 "tangent": provider.tangent_convention.summary()}
                for key, provider in sorted(self.materials.items())
            ],
            "cell_regions_sha256": sha256(self.cell_regions.astype("<i8", copy=False).tobytes()).hexdigest(),
        }

    @classmethod
    def build(cls, domain, assignments):
        mapped = cls.from_assignments(domain, assignments, material_type=UserMaterial)
        mapped.cell_regions.flags.writeable = False
        schemas = {}
        for key, provider in mapped.materials.items():
            summarize = getattr(provider, "summary", None)
            identity = summarize() if callable(summarize) else None
            if not isinstance(identity, dict) or not identity:
                raise ValueError("Every regional history material requires a restart identity.")
            schemas[key] = provider.state_schema
        first = next(iter(schemas.values())).summary()
        if all(schema.summary() == first for schema in schemas.values()):
            return mapped

        # Different layouts use distinct channels. Inactive slots stay at their
        # initial value, including non-zero initialization and tensor histories.
        variables, slices, start = [], {}, 0
        for key, schema in schemas.items():
            for variable in schema.variables:
                variables.append(MaterialStateVariable(
                    f"R{key}_{variable.name}", shape=variable.shape,
                    initial_value=variable.initial_values().reshape(variable.shape), unit=variable.unit,
                    description=f"Only valid in {mapped.region_names[key]}. {variable.description}",
                    output_name=f"R{key}_{variable.output_name or variable.name}",
                ))
            slices[key] = slice(start, start + schema.size)
            start += schema.size
        layout = MaterialStateSchema("regional_history", tuple(variables))
        providers = {k: _RegionState(p, layout, slices[k]) for k, p in mapped.materials.items()}
        return cls(domain, providers, mapped.cell_regions, mapped.region_names)
