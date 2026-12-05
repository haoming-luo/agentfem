"""Shared bounded MPI gate cannot admit neighboring unverified compositions."""
import numpy as np
import pytest
from dolfinx import mesh as dm
from mpi4py import MPI

from agentfem import boundary_models as bm
from agentfem import fields, mesh
from agentfem.boundary_models.implicit_admission import fixed_plane_mpi_supported


@pytest.mark.parametrize("variant", ["supported", "moving", "friction", "two", "cg2", "hex", "partition"])
def test_fixed_plane_gate(variant):
    domain = dm.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=(
        dm.CellType.hexahedron if variant == "hex" else dm.CellType.tetrahedron
    ))
    u = fields.displacement(domain, degree=2 if variant == "cg2" else 1)
    right = mesh.boundary(domain, lambda x: np.isclose(x[0], 1), name="right")
    schedule = None
    if variant == "moving":
        schedule = bm.prescribed_rigid_motion_schedule(
            bm.prescribed_rigid_motion(translation=(-.01, 0, 0)), start_time=0., end_time=1.,
        )
    pair = bm.rigid_contact_pair(
        right, bm.rigid_body(bm.rigid_plane(point=(1.01, 0, 0), normal=(-1, 0, 0)),
                             motion_schedule=schedule), penalty=500.,
        friction_coefficient=.2 if variant == "friction" else None,
        tangential_penalty=100. if variant == "friction" else None,
    )
    assert fixed_plane_mpi_supported(
        (pair, pair) if variant == "two" else (pair,), u.space,
        integration="planar_active_partition" if variant == "partition" else "gauss",
    ) == (variant == "supported")
