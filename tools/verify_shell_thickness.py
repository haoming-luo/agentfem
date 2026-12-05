"""Run the global strip thickness sweep, including peak-checkpoint restart.

Use the installed package: mpiexec -n 4 python tools/verify_shell_thickness.py
Each order uses the same mesh, time path and nonlinear tolerances.
"""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_plastic_shell_assembly import _moment_strip  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[5, 7, 11, 19, 31])
    args = parser.parse_args()
    if len(args.layers) < 2 or min(args.layers) < 2 or sorted(set(args.layers)) != args.layers:
        parser.error("supply two or more strictly increasing integration orders >= 2")
    records = []
    with TemporaryDirectory() as temp:
        for layers in args.layers:
            row = {"layers": layers}
            _moment_strip(3, Path(temp), row.__setitem__, layers=layers)
            records.append(row)
            if MPI.COMM_WORLD.rank == 0:
                print(json.dumps(row), flush=True)
    residual = [r["loaded_unloaded_reference_recovery"][1] for r in records]
    change = abs(residual[-2] / residual[-1] - 1)
    if MPI.COMM_WORLD.rank == 0:
        print(json.dumps({"last_pair_relative_change": change, "tolerance": .02}))
    return int(change >= .02)


if __name__ == "__main__":
    sys.exit(main())
