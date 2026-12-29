# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Transactional material integration over the composite projected quadrature."""

import numpy as np
from ..constitutive.small_strain_explicit import _ENGINEERING_PAIRS
from ..constitutive.small_strain_user_material import SmallStrainMaterialPointBatchInput


class CompositeMaterialBatch:
    def __init__(
        self, elements, material, *, mean_dilatation=False, dofs_per_cell=None
    ):
        from ..constitutive._device_batch import DeviceBatch

        self._workspace = DeviceBatch()
        self.material = material
        self.dofs_per_cell = (
            (3 * elements[0].gradient_coefficients.shape[1] if elements else 30)
            if dofs_per_cell is None
            else dofs_per_cell
        )
        self.points_per_cell = 48 if mean_dilatation or self.dofs_per_cell == 33 else 4
        quadrature = [
            e.material_quadrature(mean_dilatation=mean_dilatation) for e in elements
        ]
        self.B = np.asarray([q[0] for q in quadrature]).reshape(
            -1, self.points_per_cell, 6, self.dofs_per_cell
        )
        self.weights = np.asarray([q[1] for q in quadrature]).reshape(
            -1, self.points_per_cell
        )
        self.volume = np.array([e.volume for e in elements])
        n = self.points_per_cell * len(elements)
        self.strain = np.zeros((n, 3, 3))
        self.states = np.tile(material.provider.state_schema.initial_state(), (n, 1))
        self.stress = np.zeros((n, 3, 3))
        self.stored = np.zeros(n)
        self.dissipation = np.zeros(n)
        self.time = 0.0
        self.trial = None
        self.pairs = _ENGINEERING_PAIRS

    def evaluate(self, displacement, time):
        self.trial = None
        eng = np.einsum("cqij,cj->cqi", self.B, displacement).reshape(-1, 6)
        eps = np.zeros_like(self.strain)
        for k, (i, j) in enumerate(self.pairs):
            eps[:, i, j] = eps[:, j, i] = eng[:, k] * (1 if i == j else 0.5)
        if time < self.time or not np.isfinite(time):
            raise ValueError("Material trial time must not precede accepted time.")
        if not len(eps):
            self.trial = (
                eps,
                self.states.copy(),
                self.stress.copy(),
                self.stored.copy(),
                self.dissipation.copy(),
                float(time),
            )
            return np.zeros((0, self.dofs_per_cell))
        m = self.material
        request = SmallStrainMaterialPointBatchInput(
            self.strain,
            eps,
            float(time),
            max(time - self.time, 1e-30),
            m.parameters,
            self.states,
            m.provider.state_schema,
            m.provider.parameter_schema,
        )
        sigma, states, stored, increment = m._trial(request, self._workspace)
        if np.any(increment < -1e-12):
            raise ValueError("Material dissipation must be nonnegative.")
        stress = np.stack(
            [sigma[:, i, j] for i, j in self.pairs], axis=-1
        ).reshape(-1, self.points_per_cell, 6)
        force = np.einsum("cq,cqij,cqi->cj", self.weights, self.B, stress)
        dissipation = self.dissipation + np.maximum(increment, 0)
        if not (np.isfinite(force).all() and np.isfinite(dissipation).all()):
            raise ValueError("Nonfinite explicit force or accumulated dissipation.")
        self.trial = (eps, states, sigma, stored, dissipation, float(time))
        return force

    def commit(self):
        if self.trial is None:
            raise RuntimeError("No complete material trial to commit.")
        (
            self.strain,
            self.states,
            self.stress,
            self.stored,
            self.dissipation,
            self.time,
        ) = self.trial
        self.trial = None

    def rollback(self):
        self.trial = None

    def transaction_snapshot(self):
        """In-process rollback uses detached arrays. Only checkpoints need lists."""
        from .._resident_field_records import _freeze

        return {name: _freeze(getattr(self, name)) for name in self._fields} | {"time": self.time}

    _fields = ("strain", "states", "stress", "stored", "dissipation")

    def snapshot(self):
        return {name: getattr(self, name).tolist() for name in self._fields} | {"time": self.time}

    def restore(self, record):
        values = {}
        if set(record) != {*self._fields, "time"}:
            raise ValueError("Material checkpoint fields mismatch.")
        for name in self._fields:
            a = np.asarray(record[name], dtype=float).reshape(getattr(self, name).shape)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite material checkpoint.")
            values[name] = a.copy()
        t = float(record["time"])
        if not np.isfinite(t) or t < 0 or np.any(values["dissipation"] < 0):
            raise ValueError("Invalid material checkpoint time/energy.")
        for name, a in values.items():
            setattr(self, name, a)
        self.time = t
        self.trial = None
