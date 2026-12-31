# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Protect observed samples before array conversion erases their masks."""

import numpy as np


def _require_unmasked(value, *, label: str, dense_only: bool = False) -> None:
    """Check before coercion, including when stacking per-frame observations."""
    if np.ma.isMaskedArray(value) and (dense_only or np.ma.is_masked(value)):
        raise ValueError(f"Masked observations in {label} require an explicit common sample selection.")
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        value = value.flat
    elif not isinstance(value, (list, tuple)):
        return
    for item in value:
        if isinstance(item, (np.ndarray, list, tuple)):
            _require_unmasked(item, label=label, dense_only=dense_only)
