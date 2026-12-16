# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Load only the compiled module shipped in the installed AgentFEM package."""
from __future__ import annotations

import ctypes
import importlib

from ..platforms import _q1_native_library


def load_library(*, required=True) -> ctypes.CDLL | None:
    try:
        return _q1_native_library(importlib.import_module('agentfem._q1_native'))
    except (ImportError, OSError) as error:
        if required:
            raise RuntimeError(
                f'Packaged native Q1 geometry is unavailable; use the reference backend. {error}'
            ) from error
        return None
