# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Common monotone hardening, plastic work and multiplicative sheet history."""

import numpy as np


class SheetHistory:
    def _init_table(self, young, poisson, plastic_strain, yield_stress, schema_name):
        from .user_material import MaterialStateSchema, MaterialStateVariable

        if (
            not np.isfinite(young)
            or young <= 0
            or not np.isfinite(poisson)
            or not -1 < poisson < 0.5
        ):
            raise ValueError("Expected positive Young's modulus and -1 < Poisson's ratio < 0.5.")
        self.young, self.poisson = young, poisson
        ep, sy = np.asarray(plastic_strain, float), np.asarray(yield_stress, float)
        if (
            ep.ndim != 1
            or len(ep) < 2
            or sy.shape != ep.shape
            or not np.isfinite(ep).all()
            or not np.isfinite(sy).all()
            or ep[0] != 0
            or np.any(np.diff(ep) <= 0)
            or np.any(np.diff(sy) < 0)
            or sy[0] <= 0
        ):
            raise ValueError("Expected ordered hardening data starting at zero plastic strain.")
        self._ep, self._sy = ep.copy(), sy.copy()
        self._work = np.r_[0.0, np.cumsum(0.5 * (sy[1:] + sy[:-1]) * np.diff(ep))]
        self.state_schema = MaterialStateSchema(
            schema_name,
            (
                MaterialStateVariable(
                    "plastic_deformation_gradient",
                    shape=(3, 3),
                    initial_value=tuple(map(tuple, np.eye(3))),
                    output_name="FP",
                ),
                MaterialStateVariable("equivalent_plastic_strain", output_name="PEEQ"),
            ),
        )

    def plastic_work_density(self, equivalent_plastic_strain):
        """Integral of yield strength over accumulated plastic strain; includes the plateau."""
        p = np.asarray(equivalent_plastic_strain, dtype=float)
        if not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError("Expected finite nonnegative equivalent plastic strain.")
        k = np.maximum(np.searchsorted(self._ep, p, side="right") - 1, 0)
        return self._work[k] + 0.5 * (self._sy[k] + np.interp(p, self._ep, self._sy)) * (
            p - self._ep[k]
        )
