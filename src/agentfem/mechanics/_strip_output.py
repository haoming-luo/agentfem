# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path


def strip_result(run,advance,*,name,layers,stroke_mm,until_mm,output_layers=None):
    selected = tuple(range(1,layers+1)) if output_layers is None else tuple(output_layers)
    if len(set(selected))!=len(selected) or any(type(i) is not int or not 1<=i<=layers for i in selected):
        raise ValueError('Invalid thickness output layers.')
    from agentfem import fields
    from agentfem.results import SimulationResult, UnifiedXDMFTimeSeries

    path = run.artifact("results.xdmf")
    displacement = None
    frame_coordinates = []
    with UnifiedXDMFTimeSeries(path,primary_name="U",primary_semantic_name="Displacement") as writer:
        def frame(shell,q):
            nonlocal displacement
            if displacement is None:
                displacement = fields.displacement(q.function_space.mesh,degree=1,dim=3).value
            displacement.interpolate(q.sub(0))
            peeq = [shell.section.accepted_section_field("equivalent_plastic_strain",point=i)[0]
                    for i in selected]
            writer.write_fields(shell.accepted_time,displacement,*peeq)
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
    for i in selected:
        result.add_field(f"equivalent_plastic_strain_SP{i}",unit="1",location="cells",artifact=path.name,
                         description=f"Cell average at thickness Gauss point {i} of {layers}")
    for name in ("comparison.json","released-profile.csv"):
        if (out/name).is_file():
            result.add_artifact(Path(name).stem,out/name)
    return result
