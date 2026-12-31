# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import mesh, results
from agentfem.backends import _compiled_forms
from agentfem.forms import _shared_domains


def rectangle(comm=MPI.COMM_SELF):
    return mesh.rectangle((0., 0.), (2., 1.), (4, 2), cell_type="quadrilateral", comm=comm)


def test_single_marker_rejects_foreign_topology_wrong_dimension_and_reserved_id():
    domain, other = rectangle(), rectangle()
    space = fem.functionspace(domain, ("Lagrange", 1))
    edge = mesh.boundary(domain, lambda x: np.isclose(x[0], 2.), tag=7)
    with pytest.raises(ValueError, match="AFM-FORM-REGION"):
        mesh.tagged_boundary_region(other, edge.facet_tags, tag=7)

    for tags, tag in ((mesh.mark_cells(other, [0], 7), 7), (edge.facet_tags, 7),
                      (mesh.mark_cells(domain, [0], -1), -1)):
        with pytest.raises(ValueError, match="AFM-FORM-REGION"):
            mesh.cell_region(domain, tags, tag=tag)
        # A raw UFL measure bypasses the named-region constructor.
        form = 1. * ufl.Measure("dx", domain=domain, subdomain_data=tags)(tag)
        with pytest.raises(ValueError, match="AFM-FORM-REGION"):
            _shared_domains(form)
        _, region = _compiled_forms.signature(form)
        with pytest.raises(ValueError, match="AFM-FORM-REGION"):
            _compiled_forms._integration_domains(region, space)

    # The sentinel used internally for an unmarked integral is not a tag
    # selection. A negative integrand and a tag with value 0 remain legal.
    unused = mesh.mark_cells(domain, [0], -1)
    assert results.integral(-1., measure=mesh.cell_measure(domain, unused)) == pytest.approx(-2.)
    zero = mesh.cell_region(domain, mesh.mark_cells(domain, [0], 0), tag=0)
    assert results.region_measure(on=zero) == pytest.approx(.25)
    _, selected = _compiled_forms.signature(1. * zero.measure)
    table = _compiled_forms._integration_domains(selected, space)
    np.testing.assert_array_equal(table[fem.IntegralType.cell][0][1], [0])


def test_repeated_or_out_of_range_entities_do_not_create_a_region():
    domain = rectangle()
    domain.topology.create_entities(1)
    for mark in (mesh.mark_cells, mesh.mark_facets):
        for indices in ([0, 0], [-1], [2**32], [0.5]):
            with pytest.raises(ValueError, match="AFM-FORM-REGION"):
                mark(domain, indices, 1)


def test_distinct_tag_tables_can_reuse_the_same_number():
    domain = rectangle(MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)[0]
    left = mesh.cells(domain, name="left", where=lambda x: x[0] <= 1., tag=7)
    right = mesh.cells(domain, name="right", where=lambda x: x[0] >= 1., tag=7)
    assert results.region_integral(x, on=left) == pytest.approx(.5)
    assert results.region_integral(x, on=right) == pytest.approx(1.5)
    assert results.average(x, measure=left.measure + right.measure) == pytest.approx(1.)


def test_partition_checks_all_labels_in_one_exchange(monkeypatch):
    domain = rectangle(MPI.COMM_WORLD)
    calls = []
    gather = mesh._mpi_collectives.object_allgather

    def count(comm, value):
        calls.append(1)
        return gather(comm, value)

    monkeypatch.setattr(mesh._mpi_collectives, "object_allgather", count)
    selection = dict(left=lambda x: x[0] < 1., right=lambda x: x[0] >= 1.)
    partition = mesh.partition_cells(domain, **selection)
    assert len(calls) == 1
    assert results.region_measure(on=partition.left) == pytest.approx(1.)
    with pytest.raises(ValueError, match="Missing required cell tags"):
        mesh.partition_cells(domain, **selection, absent=lambda x: x[0] < 0.)


def test_only_owners_establish_presence_and_one_bad_partition_rejects_collectively():
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("Needs two ranks")
    domain, other = rectangle(comm), rectangle(comm)
    mapping = domain.topology.index_map(2)
    owned = np.arange(mapping.size_local, dtype=np.int32)
    ghosts = np.arange(mapping.size_local, mapping.size_local + mapping.num_ghosts, dtype=np.int32)
    assert comm.allreduce(len(ghosts)) > 0
    both = mesh.mark_cells(domain, np.concatenate((owned, ghosts)), 1)
    assert results.region_measure(on=mesh.cell_region(domain, both, tag=1)) == pytest.approx(2.)
    single = mesh.mark_cells(domain, owned[mapping.local_to_global(owned) == 0], 1)
    assert results.region_measure(on=mesh.cell_region(domain, single, tag=1)) == pytest.approx(.25)
    with pytest.raises(ValueError, match="Missing required cell tags"):
        mesh.cell_region(domain, mesh.mark_cells(domain, ghosts, 1), tag=1)
    foreign = mesh.mark_cells(other, [], 1)
    with pytest.raises(ValueError, match="AFM-FORM-REGION"):
        mesh.cell_region(domain, foreign if comm.rank == 0 else both, tag=1)
