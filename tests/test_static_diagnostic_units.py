"""Static result diagnostics inherit declarations, never guessed units."""
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, studies, units


@pytest.mark.parametrize('unit_system', [None, units.si(), units.n_mm_mpa()])
def test_static_force_and_work_units_follow_the_model(unit_system):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         cell_type='hexahedron', comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3), mesh=domain,
                          units=unit_system)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_elastic(young=1000., poisson=.3, density=1.))
    model.fix(u, on=mesh.face(domain, axis='x', value=0., tag=1))
    model.traction((1., 0., 0.), on=mesh.face(domain, axis='x', value=1., tag=2))
    result = model.step(target=u).solve_result()
    for key in ('external_force_resultant', 'reaction_force_resultant', 'force_balance_residual'):
        assert result.quantities[key].unit == (None if unit_system is None else unit_system.force)
    for key in ('strain_energy', 'natural_load_work', 'external_work', 'energy_balance_error'):
        assert result.quantities[key].unit == (None if unit_system is None else unit_system.energy)
    assert result.quantity('strain_energy') > 0.
