# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path


def strip_result(run,advance,*,name,layers,stroke_mm,until_mm,output_layers=None):
    selected = tuple(range(1,layers+1)) if output_layers is None else tuple(output_layers)
    if len(set(selected))!=len(selected) or any(type(i) is not int or not 1<=i<=layers for i in selected):
        raise ValueError('Invalid thickness output layers.')
    from agentfem.results import SimulationResult, UnifiedXDMFTimeSeries

    path = run.artifact("results.xdmf")
    layer_metadata = {}
    frame_coordinates = []
    with UnifiedXDMFTimeSeries(path,primary_name="U",primary_semantic_name="Displacement") as writer:
        def frame(shell,q):
            layer_metadata.update(shell.write_accepted_fields(writer.write_fields,
                section_fields={"equivalent_plastic_strain": selected}))
            frame_coordinates.append(float(shell.accepted_time))

        out = advance(frame)
    result = SimulationResult(name)
    result.add_quantity("punch_stroke",stroke_mm if until_mm is None else until_mm,unit="mm")
    result.metadata.update(stage="released" if (out/"released-profile.csv").exists() else "formed",
                           frame_coordinate="accepted load-path coordinate (not seconds)",
                           displacement_unit="mm",plastic_strain_recovery="cell average at each Gauss layer")
    result.add_artifact("fields_xdmf",path)
    result.add_artifact("fields_hdf5",path.with_suffix(".h5"))
    result.metadata["visualization"] = {"primary_artifact":"fields_xdmf"}
    result.metadata["field_output"] = {"geometry":"reference","frame_count":len(frame_coordinates),
                                       "frame_times":frame_coordinates}
    result.add_field("U",unit="mm",location="nodes",artifact=path.name,
                     description="Displacement on the reference mesh")
    result.add_field("UR_CELL",unit="rad",location="cells",artifact=path.name,
                     description="Global rotation vector at the cell centre")
    for field, info in layer_metadata.items():
        result.add_field(field,unit="1",location="cells",artifact=path.name,processing=info,
                         description=f"Cell average at thickness Gauss point {info['section_point']} of {layers}")
    for name in ("comparison.json","released-profile.csv"):
        if (out/name).is_file():
            result.add_artifact(Path(name).stem,out/name)
    return result
