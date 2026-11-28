# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Apply the frozen thermal-sphere gates to retained runs without rerunning FEM."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from .thermal_creep_sphere_check import spherical_stress_probes
else:
    from thermal_creep_sphere_check import spherical_stress_probes


def validate_runs(records):
    """Require independent completed refinements, not merely close endpoints."""
    required = {"duration_hour", "quadrature_degree", "radial_cells", "angular_cells",
                "creep_strain_error_tolerance", "history"}
    for name, record in records.items():
        if missing := required - record.keys():
            raise ValueError(f"{name}: missing protocol fields: {sorted(missing)}.")
    fine = records["fine"]
    for name, record in records.items():
        if record["duration_hour"] != 1.e10 or record["quadrature_degree"] != 4:
            raise ValueError(f"{name}: expected full-duration Q2/degree-four protocol.")
        for key in ("radial_cells", "angular_cells", "creep_strain_error_tolerance"):
            if not np.isfinite(record[key]) or record[key] <= 0:
                raise ValueError(f"{name}: invalid {key}.")
        history = record["history"]
        times = np.asarray(history["time_hour"], dtype=float)
        if (times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times))
                or times[0] < 0 or not np.all(np.diff(times) > 0)
                or times[-1] != record["duration_hour"]):
            raise ValueError(f"{name}: incomplete or invalid accepted-time history.")
        for key in ("elastic_energy_N_mm", "creep_dissipation_N_mm"):
            values = np.asarray(history[key], dtype=float)
            if values.shape != times.shape or not np.all(np.isfinite(values)):
                raise ValueError(f"{name}: invalid {key} history.")
        expected_same = {"quadrature_degree", "duration_hour"}
        if name == "coarse":
            if record["radial_cells"] >= fine["radial_cells"]:
                raise ValueError("coarse: radial mesh must be strictly coarser.")
            expected_same |= {"angular_cells", "creep_strain_error_tolerance"}
        elif name == "tight":
            if record["creep_strain_error_tolerance"] >= fine["creep_strain_error_tolerance"]:
                raise ValueError("tight: time tolerance must be strictly tighter.")
            expected_same |= {"radial_cells", "angular_cells"}
        elif name == "angular":
            if record["angular_cells"] <= fine["angular_cells"]:
                raise ValueError("angular: angular mesh must be strictly finer.")
            expected_same |= {"radial_cells", "creep_strain_error_tolerance"}
        elif name == "confirmation":
            expected_same |= {"radial_cells", "angular_cells", "creep_strain_error_tolerance"}
        if any(record[key] != fine[key] for key in expected_same):
            raise ValueError(f"{name}: unrelated protocol settings differ from fine run.")


def observables(path):
    record = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        stress = spherical_stress_probes(data["coordinates"], data["mises"])
    if any(value is None for value in stress.values()):
        raise ValueError(f"{path.name}: stress samples do not bracket every reference radius.")
    values = {
        "inner_displacement_mm": record["radial_displacement_mm"]["200.0"],
        "outer_displacement_mm": record["radial_displacement_mm"]["500.0"],
        **{f"mises_{radius}_MPa": value for radius, value in stress.items()},
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError(f"{path.name}: non-finite reference observables.")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coarse", "fine", "tight", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--angular", type=Path, help="Same radial mesh with finer angular geometry")
    parser.add_argument("--confirmation", type=Path, help="Repeat the fine run after implementation changes")
    args = parser.parse_args()
    validate_runs({name: json.loads(path.read_text())
                   for name in ("coarse", "fine", "tight", "angular", "confirmation")
                   if (path := getattr(args, name)) is not None})
    coarse, fine, tight = (observables(path) for path in (args.coarse, args.fine, args.tight))
    reference = {"inner_displacement_mm": 26.1, "outer_displacement_mm": 4.22,
                 "mises_205.0_MPa": 11.5, "mises_350.0_MPa": 17.6, "mises_495.0_MPa": 21.1}
    errors = {name: abs(tight[name]-value)/abs(value) for name, value in reference.items()}
    spatial = {name: abs(coarse[name]-value)/abs(value) for name, value in fine.items()}
    temporal = {name: abs(fine[name]-value)/abs(value) for name, value in tight.items()}
    fine_history = json.loads(args.fine.read_text())["history"]
    tight_history = json.loads(args.tight.read_text())["history"]
    times = np.asarray(tight_history["time_hour"])
    shared = times >= fine_history["time_hour"][0]
    history_comparison = {}
    for name in ("elastic_energy_N_mm", "creep_dissipation_N_mm"):
        expected = np.asarray(tight_history[name])[shared]
        recovered = np.interp(times[shared], fine_history["time_hour"], fine_history[name])
        history_comparison[name] = float(np.max(abs(recovered-expected))/np.max(abs(expected)))
    passed = max(errors.values()) <= .02 and max(spatial.values()) <= .01 and max(temporal.values()) <= .01
    additional = {}
    paths = [args.coarse, args.fine, args.tight]
    for name in ("angular", "confirmation"):
        path = getattr(args, name)
        if path is None:
            continue
        values = observables(path)
        difference = {key: abs(values[key]-value)/abs(value) for key, value in fine.items()}
        reference_error = {key: abs(values[key]-value)/abs(value) for key, value in reference.items()}
        additional[name] = {"observables": values, "relative_change_from_fine": difference,
                            "relative_reference_error": reference_error}
        passed = passed and max(difference.values()) <= .01 and max(reference_error.values()) <= .02
        paths.append(path)
    report = {"acceptable": passed, "comparison_kind": "published_commercial_reference_and_self_refinement",
              "protocol_validation": "Completed finite histories, independent refinement settings and unchanged unrelated inputs checked before numerical gates.",
              "inputs": [{"name": path.name, "json_sha256": sha256(path.read_bytes()).hexdigest(),
                          "quadrature_sha256": sha256(path.with_suffix(".npz").read_bytes()).hexdigest()}
                         for path in paths],
              "source": "https://doc.comsol.com/6.4/doc/com.comsol.help.models.nsm.thermally_induced_creep/thermally_induced_creep.html",
              "source_column": "NAFEMS reference, as reproduced in the COMSOL tables",
              "reference": reference, "coarse": coarse, "fine": fine, "tight": tight,
              "relative_reference_error": errors, "relative_spatial_change": spatial,
              "relative_temporal_change": temporal,
              "additional_checks": additional,
              "angular_refinement_checked": args.angular is not None,
              "transient_history_normalized_difference": history_comparison,
              "transient_method": "Linear interpolation on shared accepted times; includes interpolation error, not an independent commercial history.",
              "gates": {"reference": .02, "spatial": .01, "temporal": .01},
              "stress_recovery": "Spherical angular mean and bracketed linear radial interpolation; raw quadrature samples retained."}
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
