"""Repartition a mixed P2/CR shell state without conflating colocated DOFs."""

import argparse
import json
from pathlib import Path

import numpy as np
from dolfinx import fem
from mpi4py import MPI

from agentfem import checkpointing
from test_linear_shell_foundation import roof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "read"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    _, W, _, _ = roof(5, flat=True, distorted=True, comm=MPI.COMM_WORLD)
    field = fem.Function(W)
    field.sub(0).interpolate(lambda x: np.array([x[0]**2, x[1]+2, x[0]*x[1]-3]))
    field.sub(1).interpolate(lambda x: np.array([4+x[1], 5-x[0], 6+x[0]+x[1]]))
    field.x.scatter_forward()
    expected = field.x.array.copy()
    manifest = args.path.with_suffix(".json")
    if args.mode == "write":
        bundle = checkpointing.save_portable_state_bundle(args.path, state={"shell": field})
        if MPI.COMM_WORLD.rank == 0:
            manifest.write_text(json.dumps(bundle, indent=2))
    else:
        bundle = json.loads(manifest.read_text())
        field.x.array[:] = -999.
        checkpointing.load_portable_state_bundle(args.path, state={"shell": field},
            record=bundle["record"], identities=bundle["identities"])
        np.testing.assert_allclose(field.x.array, expected, rtol=1e-13, atol=1e-13)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Mixed shell {args.mode} passed with {MPI.COMM_WORLD.size} ranks")


if __name__ == "__main__":
    main()
