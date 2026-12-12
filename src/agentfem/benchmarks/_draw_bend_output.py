# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path


def strip_result(run,advance,*,name,layers,stroke_mm,until_mm,output_layers=None):
    selected = tuple(range(1,layers+1)) if output_layers is None else tuple(output_layers)
    if len(set(selected))!=len(selected) or any(type(i) is not int or not 1<=i<=layers for i in selected):
        raise ValueError('Invalid thickness output layers.')
    from agentfem.results import AcceptedFields, SimulationResult

    result = SimulationResult(name)
    with AcceptedFields.shell_series(result, run.artifact("results.xdmf"), length_unit="mm",
                                     section_fields={"equivalent_plastic_strain": selected}) as frames:
        out = advance(frames)
    result.add_quantity("punch_stroke",stroke_mm if until_mm is None else until_mm,unit="mm")
    result.metadata.update(stage="released" if (out/"released-profile.csv").exists() else "formed",
                           frame_coordinate="accepted load-path coordinate (not seconds)",
                           displacement_unit="mm",plastic_strain_recovery="cell average at each Gauss layer")
    for name in ("comparison.json","released-profile.csv"):
        if (out/name).is_file():
            result.add_artifact(Path(name).stem,out/name)
    return result
