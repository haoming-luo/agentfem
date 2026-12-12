# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Load only the compiled module shipped in the installed AgentFEM package."""
import ctypes
import importlib


def load_library(*, required=True):
    try:
        module = importlib.import_module('agentfem._q1_native')
        library = ctypes.CDLL(module.__file__)
        # Editable installs can still contain the previous batch ABI after
        # a source update. Resolve it before creating any worker pools.
        if not hasattr(library, 'project_rows'):
            raise ImportError('Rebuild the Q1 extension for this version of AgentFEM')
        return library
    except (ImportError, OSError) as error:
        if required:
            raise RuntimeError('Packaged native Q1 geometry is unavailable; use the reference backend') from error
        return None
