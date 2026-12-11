# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen NUMISHEET '93 half-strip benchmark (N, mm, MPa)."""
import json
from pathlib import Path


def _check_profile(path):
    import numpy as np
    from ._draw_bend_wall import benchmark_gate, measures
    comparison = benchmark_gate(measures(np.genfromtxt(path, delimiter=",", names=True)))
    print("signed released-flange comparison", json.dumps(comparison), flush=True)
    if not comparison["right_flange_in_experimental_envelope"]:
        raise RuntimeError("Full stroke completed; signed flange outside the experimental envelope. Profile retained.")
    return comparison


def run_draw_bend(material_table, output, *, until_mm=None, resume=None,
                  accepted_frame=None, holder_force=175., stroke_mm=70., thickness=.78,
                  layers=5, unload=True):
    """Form and release; an explicit stop saves a forming checkpoint instead."""
    from ..mechanics._strip_draw_bend import run

    table, out = Path(material_table).resolve(strict=True), Path(output)
    checkpoint = None if resume is None else Path(resume).resolve(strict=True)
    if (holder_force,stroke_mm,thickness,layers)!=(175.,70.,.78,5) or not isinstance(unload,bool):
        raise ValueError("Frozen NUMISHEET comparison: 175 N, 70 mm, 0.78 mm and five layers.")
    if until_mm is not None and until_mm not in (i/8 for i in range(1,561)):
        raise ValueError("Stop on a 0.125 mm increment between 0.125 and 70 mm.")
    if checkpoint is not None and not all((checkpoint / f).is_file() for f in ("tools.npz","shell.json")):
        raise ValueError(f"Expected a completed stroke checkpoint: {checkpoint}")
    if checkpoint is not None and until_mm is not None:
        import numpy as np
        with np.load(checkpoint/"tools.npz",allow_pickle=False) as tools:
            if until_mm <= tools["last_down"][1]:
                raise ValueError("The stop must be after the saved stroke.")
    out.mkdir(parents=True, exist_ok=False)
    comparison = run(table, full_stroke=True, reference_pitch=True, coupled_holder=True,
                     slip_stiffness=20., holder_increments=16, audit_steps=True,
                     stop_after=until_mm, restart=checkpoint,
                     accepted_frame=accepted_frame, holder_force=holder_force, stroke_mm=stroke_mm,
                     thickness=thickness, layers=layers, unload=unload, check_profile=_check_profile,
                     checkpoint_dir=out/"states", released_profile=out/"released-profile.csv")
    if comparison is not None:
        (out/"comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False)+"\n")
    return out


def solve_draw_bend(run, *, steel_table, thickness_mm, layers, holder_force_N,
                    stroke_mm, unload, until_mm=None, resume=None):
    """Solve in a managed project run and return its standard scientific result."""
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
                    for i in range(1,layers+1)]
            writer.write_fields(shell.accepted_time,displacement,*peeq)
            frame_coordinates.append(float(shell.accepted_time))

        out = run_draw_bend(steel_table,run.artifact("forming"),until_mm=until_mm,resume=resume,
                            accepted_frame=frame,holder_force=holder_force_N,stroke_mm=stroke_mm,
                            thickness=thickness_mm,layers=layers,unload=unload)
    result = SimulationResult("NUMISHEET 93 draw-bend")
    result.add_quantity("punch_stroke",stroke_mm if until_mm is None else until_mm,unit="mm")
    result.metadata.update(stage="released" if (out/"comparison.json").exists() else "formed",
                           frame_coordinate="accepted load-path coordinate (not seconds)",
                           displacement_unit="mm",plastic_strain_recovery="cell average at each Gauss layer")
    result.add_artifact("fields_xdmf",path)
    result.add_artifact("fields_hdf5",path.with_suffix(".h5"))
    result.metadata["visualization"] = {"primary_artifact":"fields_xdmf"}
    result.metadata["field_output"] = {"geometry":"reference","frame_count":len(frame_coordinates),
                                       "frame_times":frame_coordinates}
    result.add_field("U",unit="mm",location="nodes",artifact=path.name,
                     description="Displacement on the reference mesh")
    for i in range(1,layers+1):
        result.add_field(f"equivalent_plastic_strain_SP{i}",unit="1",location="cells",artifact=path.name,
                         description=f"Cell average at thickness Gauss point {i} of {layers}")
    for name in ("comparison.json","released-profile.csv"):
        if (out/name).is_file():
            result.add_artifact(Path(name).stem,out/name)
    return result
