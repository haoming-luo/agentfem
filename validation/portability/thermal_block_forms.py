# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Linear thermal blocks: solid cells and independent skin cells in 3D."""

import basix
from dolfinx import fem
from mpi4py import MPI
import ufl

from agentfem import fields, mesh, operators


def volume_domain(cell):
    coordinates = basix.cell.geometry(basix.CellType[cell])
    return mesh.from_arrays(coordinates=coordinates, cells=[range(len(coordinates))],
                            cell_type=cell, comm=MPI.COMM_SELF)


def thermal_volume_forms(domain, degree):
    """No facet integrals: prism and pyramid cells have two facet types."""
    temperature = fields.temperature(domain, degree=degree)
    source = fem.Constant(domain, 1.)
    yield operators.conduction_operator(temperature, 1.).expression
    yield operators.heat_source_vector(fem.Function(temperature.space), temperature).expression
    yield operators.heat_source_vector(source, temperature).expression
    region = mesh.cells(domain, name="volume", where=lambda x: x[0] >= 0.)
    yield operators.heat_source_vector(source, temperature, measure=region.measure).expression


def thermal_skin_forms(domain, degree):
    """Flux and convection on an embedded mesh use its cells, not its edges."""
    temperature = fields.temperature(domain, degree=degree)
    film, ambient = fem.Constant(domain, 1.), fem.Constant(domain, 1.)
    yield operators.source_vector(film, temperature).expression
    yield operators.robin_operator(temperature, film, measure=ufl.dx).expression
    yield operators.robin_source_vector(temperature, film, ambient, measure=ufl.dx).expression
