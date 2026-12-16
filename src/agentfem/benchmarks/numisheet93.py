# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen NUMISHEET '93 half-strip benchmark (N, mm, MPa)."""
import json
from pathlib import Path


def _hardening_input(path):
    """Keep legacy deck checkpoint identity; portable tables have their own identity."""
    import hashlib
    import numpy as np

    raw = path.read_bytes()
    if path.suffix.lower() == ".csv":
        raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != "31ae10af9cd0f0709923487746bfa6b4f9a03b9b4440a23de7f375c116e175d2":
            raise ValueError("Expected the frozen NUMISHEET hardening table (steel.csv).")
        strain, stress_mpa = np.loadtxt(raw.splitlines(), delimiter=",", skiprows=1).T
        return raw, strain, stress_mpa
    if hashlib.sha256(raw).hexdigest() != "ed7d01e3739f8b0269b794c6a96cd02a3ffa5f4c059959c1fa29a683bbec4e64":
        raise ValueError("Expected the frozen full-stroke deck.")
    table = raw.decode().split("*PLASTIC", 1)[1].split("*POTENTIAL", 1)[0]
    stress_pa, strain = np.loadtxt(table.split(), delimiter=",").T
    return raw, strain, stress_pa/1e6


def measure_released_profile(path):
    """Both 5 mm strip edges, using the frozen NUMISHEET material windows (mm).

    Compare signed outer flange angles only. A successful solve does not
    imply agreement. The wall radius is None for a straight wall.
    """
    import numpy as np
    from ._draw_bend_wall import benchmark_gate, measures

    rows = measures(np.genfromtxt(path, delimiter=",", names=True))
    return {"edges": rows, "comparison": benchmark_gate(rows)}


def _check_profile(path):
    comparison = measure_released_profile(path)["comparison"]
    print("signed released-flange comparison", json.dumps(comparison), flush=True)
    if not comparison["right_flange_in_experimental_envelope"]:
        raise RuntimeError("Full stroke completed; signed flange outside the experimental envelope. Profile retained.")
    return comparison


def run_draw_bend(material_table, output, *, until_mm=None, resume=None,
                  accepted_frame=None, holder_force=175., stroke_mm=70., thickness=.78,
                  layers=5, unload=True):
    """Form and release; an explicit stop saves a forming checkpoint instead."""
    from ._draw_bend_replay import run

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
    comparison = run(_hardening_input(table), full_stroke=True, reference_pitch=True, coupled_holder=True,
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
    from ._draw_bend_output import strip_result

    def advance(frame):
        return run_draw_bend(steel_table,run.artifact("forming"),until_mm=until_mm,resume=resume,
                            accepted_frame=frame,holder_force=holder_force_N,stroke_mm=stroke_mm,
                            thickness=thickness_mm,layers=layers,unload=unload)
    return strip_result(run,advance,name='NUMISHEET 93 draw-bend',layers=layers,
                        stroke_mm=stroke_mm,until_mm=until_mm)


def report_released_profile(result, path, *, length, width, stroke):
    """Attach a measured CSV and report the two signed flange and wall angles.

    The comparison uses only the original specimen dimensions and stroke.
    Additional changes to the material or process require independent review.
    It does not certify the model or change result trust.
    """
    result.add_artifact("released-profile", path)
    if (length, width, stroke) != (175., 5., 70.):
        result.metadata["released_profile"] = {"not_evaluated": "Outside reference dimensions or stroke."}
        return
    try:
        measurement = measure_released_profile(path)
    except ValueError as error:
        result.metadata["released_profile"] = {"not_evaluated": str(error)}
        return
    result.metadata["released_profile"] = measurement
    for edge, values in measurement["edges"].items():
        result.add_quantity(f"{edge}_flange_angle", values["outer_flange_deg"], unit="deg")
        result.add_quantity(f"{edge}_wall_angle", values["theta1_deg"], unit="deg")
