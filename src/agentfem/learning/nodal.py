# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-layout bridge for field models. FEM remains a lazy dependency."""

from dataclasses import dataclass, field

import numpy as np

from ..provenance import content_fingerprint
from ..surrogates import FieldEncoding, OutOfDomainError
from .fields import FieldPredictor, _name
from .prediction import _readonly


def nodal_output(target, *, name, unit, coordinate_unit, components=()):
    """Describe one serial, single-valued nodal output for training and reuse.

    The returned adapter exposes a FieldEncoding in ``encoding``. Use
    ``sample()`` to snapshot (component, node) in the current space's order,
    or ``predict(model, request, domain=...)`` to fill a *new* field there.
    Geometry and order are part of the contract. Use fields.nodal_transfer
    explicitly to change meshes. No unit or frame conversion is performed.
    """
    from .. import fields
    from .._nodal_transfer import _distinct_vertices, _layout_id, _validate

    target = fields.unwrap(target)
    if target.function_space.mesh.comm.size != 1:
        raise NotImplementedError(
            "Distributed model output needs an explicit partition contract."
        )
    _name(name, "output name")
    _name(unit, "unit")
    _name(coordinate_unit, "coordinate unit")
    layout = _layout_id([_validate(target)])
    space = target.function_space
    _distinct_vertices(space.mesh)
    bs = int(space.dofmap.index_map_bs)
    if isinstance(components, str):
        raise ValueError("Pass an ordered tuple of components.")
    components = tuple(components)
    if (target.ufl_shape or components) and len(components) != bs:
        raise ValueError("Name each vector component in physical order.")
    for entry in components:
        _name(entry, "component")
    encoding = FieldEncoding(
        name,
        "output",
        unit,
        components,
        shape=(bs, int(space.dofmap.index_map.size_local)),
        metadata={
            "location": "nodal",
            "coordinate_unit": coordinate_unit,
            "nodal_layout": layout,
            "order": "component,block_dof",
        },
    )
    return _NodalOutput(encoding, target, content_fingerprint(encoding.summary()))


@dataclass(frozen=True, eq=False)
class _NodalOutput:
    encoding: FieldEncoding
    _target: object = field(repr=False)
    _identity: str = field(repr=False)

    def _check_layout(self):
        from .._nodal_transfer import _layout_id, _partition_layout

        if (
            content_fingerprint(self.encoding.summary()) != self._identity
            or _layout_id([_partition_layout(self._target.function_space)])
            != self.encoding.metadata["nodal_layout"]
        ):
            raise ValueError("Nodal layout or encoding changed.")

    def sample(self):
        """Snapshot one unbatched field; do not retain a view of a live solution."""
        self._check_layout()
        data = self._target.x.array
        if not np.isfinite(data).all():
            raise ValueError("Cannot sample a non-finite field.")
        return data.reshape(self.encoding.shape[::-1]).T.copy()

    def predict(self, model, request, *, domain):
        """Evaluate one in-domain request. Never start a solver or mutate the target."""
        from .. import fields
        from .submission import _Submission

        self._check_layout()
        if not isinstance(model, FieldPredictor) or not callable(domain):
            raise TypeError("Use a bound field predictor and a domain predicate.")
        if isinstance(model, _Submission):
            raise ValueError("Submitted answers are for evaluation, not live fields.")
        compatible = any(
            content_fingerprint(e.summary()) == self._identity
            for e in model.signature.outputs
        )
        if not compatible:
            raise ValueError("Incompatible nodal field encoding, units or layout.")
        model_id = model.model_id
        data = model._inputs(request, minimum=1)
        if len(next(iter(data.values()))) != 1:
            raise ValueError("Provide exactly one case for a nodal prediction.")
        inside = domain(_readonly(data))
        if not isinstance(inside, (bool, np.bool_)):
            raise TypeError("The domain predicate must return a boolean.")
        if not inside:
            raise OutOfDomainError("Nodal request outside the model domain.")
        if model.model_id != model_id:
            raise ValueError("Model identity changed during screening.")
        self._check_layout()
        values = model(data)[self.encoding.name]
        self._check_layout()
        if np.iscomplexobj(values):
            raise ValueError("Cannot use a complex field as real values.")
        out = fields.empty_like(self._target, name=self.encoding.name)
        out.x.array[:] = values[0].T.reshape(-1)
        if not np.isfinite(out.x.array).all():
            raise ValueError("Non-finite values after conversion to target precision.")
        return out
