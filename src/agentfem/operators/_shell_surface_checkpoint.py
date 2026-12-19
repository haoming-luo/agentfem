# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned shell face checkpoints, separate from planar shear history."""

from pathlib import Path

import numpy as np

from .. import checkpointing as cp

_SCHEMA = "agentfem.spatial-shell.v1"


def write_faces(path, generation, states):
    if not states:
        return None
    rows = {}
    for i, (name, (identity, data)) in enumerate(sorted(states.items())):
        dest = path.with_name(f"{path.stem}.{generation}.surface{i}.npz")
        cp.atomic_savez(dest, **data, identity=np.asarray(identity))
        rows[name] = dict(identity=identity, file=cp.checkpoint_file_record(dest))
    return dict(schema=_SCHEMA, pairs=rows)


def read_faces(path, record, comm):
    if record is None:
        return {}
    if comm.size != 1 or record["schema"] != _SCHEMA or not record["pairs"]:
        raise ValueError("Incompatible spatial contact checkpoint or MPI size.")
    states = {}
    for name, row in record["pairs"].items():
        file = cp.validate_checkpoint_record(Path(path).parent, row["file"])
        with np.load(file, allow_pickle=False) as values:
            if str(values["identity"]) != row["identity"]:
                raise ValueError(f"{name}: spatial tool identity mismatch.")
            data = {k: values[k] for k in values.files if k != "identity"}
        count = len(data["x"])
        vectors = ["x", "local", "normal", "traction", "closest"]
        scalars = ["gap", "pressure", "facets", "outside"]
        if "elastic_slip" in data:
            vectors.extend(["elastic_slip", "friction", "slip_increment"])
            scalars.extend(["sliding", "dissipation", "released"])
        if (
            not count
            or any(data[k].shape != (count, 3) for k in vectors)
            or any(data[k].shape != (count,) for k in scalars)
            or any(data[k].shape != (3,) for k in ("position", "force"))
            or data["work"].shape != ()
            or (data["pressure"] < 0).any()
            or not all(np.isfinite(v).all() for v in data.values())
        ):
            raise ValueError(f"{name}: invalid spatial tool record.")
        states[name] = row["identity"], data
    return states
