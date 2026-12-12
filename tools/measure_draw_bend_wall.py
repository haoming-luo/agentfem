"""Command-line entry for the installed draw_bend_wall benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
from agentfem.benchmarks._draw_bend_wall import benchmark_gate, measure_wall, measures

__all__ = ["benchmark_gate","measure_wall","measures"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--check-experiment", action="store_true")
    args = parser.parse_args()
    data = np.genfromtxt(args.profile, delimiter=",", names=True)
    result = measures(data)
    gate = benchmark_gate(result)
    print(json.dumps({"edges": result, "comparison": gate}, indent=2, allow_nan=False))
    if args.check_experiment and not gate["right_flange_in_experimental_envelope"]:
        raise SystemExit(1)
