# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Field and balance evidence for a conforming planar solve."""

from pathlib import Path
import numpy as np

from .core import SimulationResult
from .output import write_result_fields


def planar_result(*, study, grid, fields, applied, reaction, energy, error, output):
    result = SimulationResult("conforming_planar_elasticity", metadata={
        "study": study.summary(), "solver": "scipy_sparse_direct",
        "cell_blocks": {name: len(ids) for name, (_, ids) in grid.blocks.items()},
    })
    result.add_quantity("free_residual", error)
    result.add_quantity("strain_energy", energy)
    result.add_quantity("applied_force", applied.reshape(-1, 2).sum(axis=0).tolist())
    result.add_quantity("reaction_force", reaction.reshape(-1, 2).sum(axis=0).tolist())
    result.add_quantity("applied_positive", np.maximum(0., applied.reshape(-1, 2)).sum(0).tolist())
    result.add_quantity("applied_negative", np.minimum(0., applied.reshape(-1, 2)).sum(0).tolist())
    n = sum(len(u.value.x.array) for u in fields.values())
    result.add_quantity("shared_dofs", n-len(applied))
    for kind, u in fields.items():
        name = "U_"+kind
        if kind == "polygon":
            result.metadata["cell_blocks"][kind] = sum(map(len, grid.cells.values()))
            result.metadata["polygon_sides"] = {str(n): len(c) for n,c in grid.cells.items()}
            method = "polygon_vertex_values_linear_fan_for_display_only"
        else:
            method = "primary_finite_element_solution"
        result.add_field(name, u.value, processing={"method": method})
        if output is None:
            continue
        path = Path(output)
        if path.suffix.lower() != ".xdmf":
            raise ValueError("Choose an XDMF output stem for conforming blocks.")
        # One XDMF per topology; existing writer recovers Q2 visualization of S2 exactly.
        path = path.with_name(f"{path.stem}_{kind}.xdmf")
        files = write_result_fields(result, path, names=(name,))
        result.add_artifact(kind, files.xdmf)
        if files.hdf5 is not None:
            result.add_artifact(kind+"_hdf5", files.hdf5)
    return result
