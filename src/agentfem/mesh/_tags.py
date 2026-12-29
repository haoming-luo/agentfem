# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local checks shared by mesh regions, ordinary UFL and installed kernels."""

import numpy as np


def check_marker(marker):
    # DOLFINx uses -1 internally for an unrestricted integral. Check only
    # *selected* IDs, not field values, unselected tags or UFL 'everywhere'.
    if marker == -1:
        raise ValueError("AFM-FORM-REGION: tag -1 is reserved for whole-domain integration.")


def check_indices(indices, topology, dim):
    if not indices.size:
        return
    mapping = topology.index_map(dim)
    if (mapping is None or indices[0] < 0
            or indices[-1] >= mapping.size_local + mapping.num_ghosts):
        raise ValueError("AFM-FORM-REGION: entity index outside the local mesh including ghosts.")
    if np.any(indices[1:] <= indices[:-1]):
        raise ValueError("AFM-FORM-REGION: entity indices must be sorted and unique.")


def check_tags(tags, topology, dim, marker):
    """Check a selected MeshTags table against the C++ integration topology."""
    check_marker(marker)
    if getattr(tags, "topology", None) != topology or getattr(tags, "dim", None) != dim:
        raise ValueError(f"AFM-FORM-REGION: expected matching tags on the solution mesh (dimension {dim}).")
    # Native MeshTags expose immutable indices. Do not rescan a full table
    # for each field component, tag, or nonlinear increment.
    native = tags._cpp_object
    if getattr(tags, "_agentfem_checked_indices", None) is not native:
        indices = tags.indices
        check_indices(indices, topology, dim)
        if not indices.flags.writeable:
            tags._agentfem_checked_indices = native
