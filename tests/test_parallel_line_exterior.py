# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import mesh


def _line(comm, **options):
    x = np.linspace(0., 2., 5)
    return mesh.from_arrays(
        cells=np.column_stack((np.arange(4), np.arange(1, 5)))
        if comm.rank == 0 else np.empty((0, 2), np.int64),
        coordinates=np.column_stack((x, 0.*x, 0.*x))
        if comm.rank == 0 else np.empty((0, 3)),
        cell_type="interval", comm=comm, **options)


def test_ghost_mode_is_explicit_and_exclusive():
    with pytest.raises(ValueError, match="either ghost_mode"):
        _line(MPI.COMM_SELF, ghost_mode="shared_facet", partitioner=lambda: None)
    with pytest.raises(ValueError, match="ghost_mode must"):
        _line(MPI.COMM_SELF, ghost_mode="unknown")
    assert _line(MPI.COMM_SELF).topology.index_map(1).num_ghosts == 0


@pytest.mark.skipif(MPI.COMM_WORLD.size != 2, reason="requires two ranks")
def test_line_exterior_excludes_partition_endpoint():
    comm = MPI.COMM_WORLD
    line = _line(comm, ghost_mode="shared_facet")
    x = ufl.SpatialCoordinate(line)[0]
    ds = ufl.ds(domain=line)
    count = fem.assemble_scalar(fem.form(1.*ds))
    force = fem.assemble_scalar(fem.form(x/2.*ds))
    assert comm.allreduce(count) == pytest.approx(2.)
    assert comm.allreduce(force) == pytest.approx(1.)
    with pytest.raises(ValueError, match="differs across"):
        _line(comm, ghost_mode=("shared_facet" if comm.rank else None))
