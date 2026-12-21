# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Backend capability and lowering interfaces.

AgentFEM remains FEniCSx-first.  This module exposes a narrow, honest seam for
compilation and assembly so future backends can be evaluated against explicit
scientific semantics instead of being anticipated through generic wrappers.
"""

from .base import BACKEND_API_VERSION, BackendAdapter, BackendDescriptor
from .fenicsx import FEniCSxBackend
from .registry import (
    available_backends,
    backend_descriptors,
    default_backend_name,
    get_backend,
    register_backend,
    set_default_backend,
)


register_backend("fenicsx", FEniCSxBackend)


def __getattr__(name):
    if name in ("AdditiveTangentMatrix", "create_additive_tangent_matrix"):
        from . import _additive
        return getattr(_additive, name)
    if name in ("FEniCSxTangentAction", "fenicsx_tangent_action"):
        from . import _fenicsx_nonlinear
        return getattr(_fenicsx_nonlinear, name)
    raise AttributeError(name)


__all__ = [
    "BACKEND_API_VERSION",
    "AdditiveTangentMatrix",
    "BackendAdapter",
    "BackendDescriptor",
    "FEniCSxBackend",
    "FEniCSxTangentAction",
    "available_backends",
    "backend_descriptors",
    "default_backend_name",
    "get_backend",
    "fenicsx_tangent_action",
    "register_backend",
    "set_default_backend",
    "create_additive_tangent_matrix",
]
